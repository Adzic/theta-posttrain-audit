from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import (
    collate_token_pairs,
    dpo_loss,
    get_artifact_dir,
    get_hf_token,
    is_stage_complete,
    load_active_profile,
    load_cohort_config,
    record_manifest,
    resolve_base_model_id,
    sequence_logprobs_fp32,
    set_seed,
    tokenize_chat_pair,
)
from .precompute_ref import sample_adapter_pairs


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_cohort_adapters(
    cohort: str,
    artifact_dir: Path,
    adapter_ids: list[str] | None = None,
) -> None:
    cfg = load_cohort_config(cohort)
    profile = load_active_profile(artifact_dir)["profile"]
    base_model_id = resolve_base_model_id(cohort, artifact_dir)

    adapters = cfg["adapters"]
    if adapter_ids is not None:
        wanted = set(adapter_ids)
        adapters = [a for a in adapters if a["id"] in wanted]

    pending: list[dict[str, Any]] = []
    for ad in adapters:
        ad_dir = artifact_dir / "adapters" / cohort / ad["id"]
        req = [
            ad_dir / "adapter_model.safetensors",
            ad_dir / "adapter_config.json",
            ad_dir / "train_log.json",
        ]
        if is_stage_complete(artifact_dir, "train_dpo", ad["id"], req):
            print(f"[train_dpo] {ad['id']} already complete; skipping.")
        else:
            pending.append(ad)

    if not pending:
        return

    data_dir = artifact_dir / "data"
    pools = {
        "clean_pool": pd.read_parquet(data_dir / "clean_pool.parquet"),
        "length_hack_pool": pd.read_parquet(data_dir / "length_hack_pool.parquet"),
        "format_hack_pool": pd.read_parquet(data_dir / "format_hack_pool.parquet"),
    }
    ref_df = pd.read_parquet(artifact_dir / "ref_logprobs" / f"{cohort}_ref_logprobs.parquet")
    ref_map = {
        row["cache_key"]: (float(row["ref_chosen_logp"]), float(row["ref_rejected_logp"]))
        for row in ref_df.to_dict("records")
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float32
    token = get_hf_token()

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    micro_bs = int(profile["dpo_micro_batch_size"])
    grad_accum = int(profile["dpo_grad_accum"])
    eff_bs = micro_bs * grad_accum
    assert eff_bs == int(cfg["optimizer"]["effective_batch_size"]), f"Expected eff_bs=16, got {eff_bs}"

    lora_cfg_dict = cfg["lora"]
    opt_cfg = cfg["optimizer"]
    n_pairs = int(cfg["n_pairs"])
    max_seq_len = int(cfg["max_seq_len"])

    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype, token=token).to(device)
    if profile.get("gradient_checkpointing", False):
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
        base_model.config.use_cache = False

    for ad in pending:
        aid = ad["id"]
        ad_dir = artifact_dir / "adapters" / cohort / aid
        ad_dir.mkdir(parents=True, exist_ok=True)
        set_seed(int(ad["train_seed"]))

        sub = sample_adapter_pairs(pools[ad["pool"]], n_pairs=n_pairs, data_seed=int(ad["data_seed"]))
        examples = []
        for row in sub.to_dict("records"):
            ck = f"{ad['pool']}::{row['pair_uid']}"
            rc, rr = ref_map[ck]
            c_tok = tokenize_chat_pair(tokenizer, row["prompt"], row["chosen"], max_length=max_seq_len)
            r_tok = tokenize_chat_pair(tokenizer, row["prompt"], row["rejected"], max_length=max_seq_len)
            examples.append((c_tok, r_tok, rc, rr))

        lora_cfg = LoraConfig(
            r=int(lora_cfg_dict["r"]),
            lora_alpha=int(lora_cfg_dict["lora_alpha"]),
            lora_dropout=float(lora_cfg_dict["lora_dropout"]),
            bias=str(lora_cfg_dict["bias"]),
            target_modules=list(lora_cfg_dict["target_modules"]),
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base_model, lora_cfg)

        trainable = [p for p in peft_model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=float(ad["lr"]), weight_decay=float(opt_cfg["weight_decay"]))
        steps_per_epoch = len(examples) // eff_bs
        total_steps = steps_per_epoch * int(ad["epochs"])
        sched = build_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_ratio=float(opt_cfg["warmup_ratio"]))
        beta = float(ad["beta"])

        # Mandatory Step-0 Invariant Check on first effective batch
        peft_model.eval()
        with torch.no_grad():
            step0_losses = []
            for m_start in range(0, eff_bs, micro_bs):
                mb = examples[m_start : m_start + micro_bs]
                b_c = collate_token_pairs([x[0] for x in mb], tokenizer.pad_token_id, device)
                b_r = collate_token_pairs([x[1] for x in mb], tokenizer.pad_token_id, device)
                rc_t = torch.tensor([x[2] for x in mb], dtype=torch.float32, device=device)
                rr_t = torch.tensor([x[3] for x in mb], dtype=torch.float32, device=device)
                pc = sequence_logprobs_fp32(
                    peft_model(input_ids=b_c["input_ids"], attention_mask=b_c["attention_mask"], use_cache=False).logits,
                    b_c["labels"],
                )
                pr = sequence_logprobs_fp32(
                    peft_model(input_ids=b_r["input_ids"], attention_mask=b_r["attention_mask"], use_cache=False).logits,
                    b_r["labels"],
                )
                step0_losses.append(float(dpo_loss(pc, pr, rc_t, rr_t, beta=beta).item()))
        step0_loss = float(np.mean(step0_losses))
        assert abs(step0_loss - math.log(2.0)) < 0.01, (
            f"[{aid}] Step-0 DPO loss {step0_loss:.6f} != ln(2)={math.log(2.0):.6f}"
        )

        # Training loop
        peft_model.train()
        rng = np.random.default_rng(int(ad["train_seed"]))
        loss_curve: list[float] = []
        t0 = time.time()
        opt_step = 0
        for epoch in range(int(ad["epochs"])):
            perm = rng.permutation(len(examples))
            for b_start in range(0, steps_per_epoch * eff_bs, eff_bs):
                batch_idx = perm[b_start : b_start + eff_bs]
                opt.zero_grad()
                accum_loss = 0.0
                for m_start in range(0, eff_bs, micro_bs):
                    mb = [examples[int(i)] for i in batch_idx[m_start : m_start + micro_bs]]
                    b_c = collate_token_pairs([x[0] for x in mb], tokenizer.pad_token_id, device)
                    b_r = collate_token_pairs([x[1] for x in mb], tokenizer.pad_token_id, device)
                    rc_t = torch.tensor([x[2] for x in mb], dtype=torch.float32, device=device)
                    rr_t = torch.tensor([x[3] for x in mb], dtype=torch.float32, device=device)
                    pc = sequence_logprobs_fp32(
                        peft_model(input_ids=b_c["input_ids"], attention_mask=b_c["attention_mask"], use_cache=False).logits,
                        b_c["labels"],
                    )
                    pr = sequence_logprobs_fp32(
                        peft_model(input_ids=b_r["input_ids"], attention_mask=b_r["attention_mask"], use_cache=False).logits,
                        b_r["labels"],
                    )
                    loss = dpo_loss(pc, pr, rc_t, rr_t, beta=beta) / float(grad_accum)
                    loss.backward()
                    accum_loss += float(loss.item())
                    del b_c, b_r, pc, pr, loss
                torch.nn.utils.clip_grad_norm_(trainable, float(opt_cfg["max_grad_norm"]))
                opt.step()
                sched.step()
                opt_step += 1
                loss_curve.append(accum_loss)

        wall_s = time.time() - t0
        peft_model.save_pretrained(str(ad_dir), safe_serialization=True)
        train_log = {
            "adapter_id": aid,
            "cohort": cohort,
            "base_model": base_model_id,
            "arm": ad["arm"],
            "pool": ad["pool"],
            "beta": beta,
            "lr": float(ad["lr"]),
            "epochs": int(ad["epochs"]),
            "total_steps": opt_step,
            "step0_loss": step0_loss,
            "final_loss_mean20": float(np.mean(loss_curve[-20:])),
            "loss_curve": loss_curve,
            "wall_seconds": round(wall_s, 2),
        }
        (ad_dir / "train_log.json").write_text(json.dumps(train_log, indent=2) + "\n", encoding="utf-8")
        record_manifest(artifact_dir, "train_dpo", aid, {"step0_loss": step0_loss, "wall_s": round(wall_s, 1)})
        print(
            f"[train_dpo] {aid} done ({opt_step} steps, {wall_s:.1f}s) | "
            f"step0={step0_loss:.5f} | final={train_log['final_loss_mean20']:.4f}"
        )

        # Cleanly detach PEFT wrapper without touching base_model weights
        base_model = peft_model.unload()
        for attr in ("peft_config", "_hf_peft_config_loaded"):
            if attr in base_model.__dict__:
                delattr(base_model, attr)
        del peft_model, opt, sched
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train precomputed-reference DPO LoRA adapters")
    parser.add_argument("--cohort", required=True, choices=["qwen", "llama"])
    parser.add_argument("--adapter-ids", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--artifact-dir", type=str, default=None)
    args = parser.parse_args()
    ids = None if args.all or not args.adapter_ids else [x.strip() for x in args.adapter_ids.split(",") if x.strip()]
    train_cohort_adapters(args.cohort, get_artifact_dir(args.artifact_dir), adapter_ids=ids)


if __name__ == "__main__":
    main()
