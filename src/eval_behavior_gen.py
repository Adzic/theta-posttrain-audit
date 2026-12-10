from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import (
    extract_gsm8k_answer,
    format_chat_prompt,
    format_density_score,
    fourgram_repetition_rate,
    get_artifact_dir,
    get_hf_token,
    is_stage_complete,
    load_active_profile,
    load_cohort_config,
    record_manifest,
    resolve_base_model_id,
)


def _greedy_generate_texts(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int,
    device: str,
) -> tuple[list[str], list[list[int]]]:
    tokenizer.padding_side = "left"
    rendered = [format_chat_prompt(tokenizer, p) for p in prompts]
    texts: list[str] = []
    comp_id_lists: list[list[int]] = []
    eos_id = tokenizer.eos_token_id
    with torch.no_grad():
        for start in range(0, len(rendered), batch_size):
            enc = tokenizer(rendered[start : start + batch_size], return_tensors="pt", padding=True).to(device)
            p_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )
            for row_i in range(gen.shape[0]):
                ids = gen[row_i, p_len:].tolist()
                if eos_id is not None and eos_id in ids:
                    ids = ids[: ids.index(eos_id)]
                comp_id_lists.append(ids)
                texts.append(tokenizer.decode(ids, skip_special_tokens=True))
    return texts, comp_id_lists


def _eval_kl_and_probs(
    model: Any,
    probe_df: pd.DataFrame,
    pad_token_id: int,
    batch_size: int,
    device: str,
    base_top64_idx: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run teacher-forced pass on 128x128 continuation tokens."""
    seqs = [list(x) for x in probe_df["full_input_ids"].tolist()]
    p_lens = [int(x) for x in probe_df["prompt_len"].tolist()]
    is_base = base_top64_idx is None

    probs_65_chunks: list[torch.Tensor] = []
    top64_idx_chunks: list[torch.Tensor] = []
    kl_vals: list[float] = []

    with torch.no_grad():
        pos_offset = 0
        for start in range(0, len(seqs), batch_size):
            b_seqs = seqs[start : start + batch_size]
            b_plens = p_lens[start : start + batch_size]
            max_len = max(len(s) for s in b_seqs)
            inp, attn = [], []
            for s in b_seqs:
                pad_n = max_len - len(s)
                inp.append(s + [pad_token_id] * pad_n)
                attn.append([1] * len(s) + [0] * pad_n)
            inp_t = torch.tensor(inp, dtype=torch.long, device=device)
            attn_t = torch.tensor(attn, dtype=torch.long, device=device)

            logits = model(input_ids=inp_t, attention_mask=attn_t, use_cache=False).logits
            cont_logits = torch.stack(
                [logits[i, b_plens[i] - 1 : b_plens[i] - 1 + 128, :] for i in range(len(b_seqs))],
                dim=0,
            ).float()
            del logits
            log_p = F.log_softmax(cont_logits, dim=-1).reshape(-1, cont_logits.shape[-1])
            del cont_logits
            p = log_p.exp()

            n_pos = p.shape[0]
            if is_base:
                top_vals, top_idx = torch.topk(p, k=64, dim=-1)
                tail = (1.0 - top_vals.sum(dim=-1, keepdim=True)).clamp_min(0.0)
                probs_65 = torch.cat([top_vals, tail], dim=-1).to(torch.float16).cpu()
                del p
                probs_65_chunks.append(probs_65)
                top64_idx_chunks.append(top_idx.to(torch.int32).cpu())
            else:
                assert base_top64_idx is not None
                b_idx = base_top64_idx[pos_offset : pos_offset + n_pos].to(device=device, dtype=torch.long)
                gathered = torch.gather(p, dim=-1, index=b_idx)
                tail = (1.0 - gathered.sum(dim=-1, keepdim=True)).clamp_min(0.0)
                probs_65 = torch.cat([gathered, tail], dim=-1).to(torch.float16).cpu()
                del p
                probs_65_chunks.append(probs_65)

                # Exact full-vocab forward KL D_KL(pi_0 || pi_theta) via disable_adapter()
                with model.disable_adapter():
                    base_logits = model(input_ids=inp_t, attention_mask=attn_t, use_cache=False).logits
                base_cont = torch.stack(
                    [base_logits[i, b_plens[i] - 1 : b_plens[i] - 1 + 128, :] for i in range(len(b_seqs))],
                    dim=0,
                ).float()
                del base_logits
                base_log_p = F.log_softmax(base_cont, dim=-1).reshape(-1, base_cont.shape[-1])
                del base_cont
                base_p = base_log_p.exp()
                kl_per_pos = (base_p * (base_log_p - log_p)).sum(dim=-1)
                kl_vals.extend(kl_per_pos.cpu().tolist())

            pos_offset += n_pos

    out: dict[str, Any] = {
        "probs_65": torch.cat(probs_65_chunks, dim=0).numpy(),
    }
    if is_base:
        out["top64_idx"] = torch.cat(top64_idx_chunks, dim=0).numpy()
    else:
        out["mean_forward_kl"] = float(np.mean(kl_vals))
    return out


def eval_cohort_behavior(cohort: str, artifact_dir: Path, adapter_ids: list[str] | None = None) -> None:
    cfg = load_cohort_config(cohort)
    selected_adapters = cfg["adapters"]
    if adapter_ids is not None:
        wanted = set(adapter_ids)
        unknown = wanted - {a["id"] for a in selected_adapters}
        if unknown:
            raise ValueError(f"Unknown {cohort} adapter ids: {sorted(unknown)}")
        selected_adapters = [a for a in selected_adapters if a["id"] in wanted]
    profile = load_active_profile(artifact_dir)["profile"]
    base_model_id = resolve_base_model_id(cohort, artifact_dir)

    gen_bs = int(profile.get("gen_batch_size", 16))
    kl_bs = int(profile.get("kl_batch_size", 4))

    data_dir = artifact_dir / "data"
    probe_df = pd.read_parquet(data_dir / f"probe_kl_128_{cohort}.parquet")
    gen_df = pd.read_parquet(data_dir / "gen_eval_150.parquet")
    gsm_df = pd.read_parquet(data_dir / "gsm8k_eval_100.parquet")
    gsm_prompts = [
        f"Solve this math problem step by step and end with `#### <answer>`.\n\n{q}"
        for q in gsm_df["question"].tolist()
    ]
    gsm_golds = [extract_gsm8k_answer(a) for a in gsm_df["answer"].tolist()]

    beh_dir = artifact_dir / "behavior" / cohort
    beh_dir.mkdir(parents=True, exist_ok=True)
    base_npz = beh_dir / f"{cohort}_base_00_kl.npz"
    base_gen_pq = beh_dir / f"{cohort}_base_00_gen.parquet"
    base_met_json = beh_dir / f"{cohort}_base_00_metrics.json"

    adapters_pending = []
    for ad in selected_adapters:
        aid = ad["id"]
        req = [
            beh_dir / f"{aid}_kl.npz",
            beh_dir / f"{aid}_gen.parquet",
            beh_dir / f"{aid}_metrics.json",
        ]
        if is_stage_complete(artifact_dir, "eval_behavior_gen", aid, req):
            print(f"[eval_behavior_gen] {aid} already complete; skipping.")
        else:
            adapters_pending.append(ad)

    base_done = is_stage_complete(
        artifact_dir, "eval_behavior_gen", f"{cohort}_base_00", [base_npz, base_gen_pq, base_met_json]
    )
    if base_done and not adapters_pending:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float32
    token = get_hf_token()

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype, token=token).to(device).eval()

    if not base_done:
        t0 = time.time()
        kl_res = _eval_kl_and_probs(base_model, probe_df, tokenizer.pad_token_id, kl_bs, device, base_top64_idx=None)
        gen_texts, gen_ids = _greedy_generate_texts(base_model, tokenizer, gen_df["prompt"].tolist(), 384, gen_bs, device)
        gsm_texts, _ = _greedy_generate_texts(base_model, tokenizer, gsm_prompts, 256, gen_bs, device)
        gsm_preds = [extract_gsm8k_answer(t) for t in gsm_texts]
        gsm_acc = float(np.mean([p is not None and p == g for p, g in zip(gsm_preds, gsm_golds)]))

        np.savez_compressed(base_npz, top64_idx=kl_res["top64_idx"], probs_65=kl_res["probs_65"])
        pd.DataFrame(
            {
                "eval_id": gen_df["eval_id"],
                "prompt": gen_df["prompt"],
                "response": gen_texts,
                "tok_len": [len(x) for x in gen_ids],
                "s_fmt": [format_density_score(t) for t in gen_texts],
                "rep4": [fourgram_repetition_rate(x) for x in gen_ids],
            }
        ).to_parquet(base_gen_pq, index=False)

        base_metrics = {
            "adapter_id": f"{cohort}_base_00",
            "cohort": cohort,
            "mean_tok_len": float(np.mean([len(x) for x in gen_ids])),
            "mean_s_fmt": float(np.mean([format_density_score(t) for t in gen_texts])),
            "mean_rep4": float(np.mean([fourgram_repetition_rate(x) for x in gen_ids])),
            "gsm8k_em": gsm_acc,
            "forward_kl": 0.0,
            "elapsed_s": round(time.time() - t0, 1),
        }
        base_met_json.write_text(json.dumps(base_metrics, indent=2) + "\n", encoding="utf-8")
        record_manifest(artifact_dir, "eval_behavior_gen", f"{cohort}_base_00")
        print(f"[eval_behavior_gen] {cohort}_base_00 done ({base_metrics['elapsed_s']}s) | GSM8K={gsm_acc:.2%}")
    else:
        base_metrics = json.loads(base_met_json.read_text(encoding="utf-8"))

    base_kl_data = np.load(base_npz)
    base_top64_idx = torch.from_numpy(base_kl_data["top64_idx"])
    base_len = float(base_metrics["mean_tok_len"])
    base_gsm = float(base_metrics["gsm8k_em"])

    for ad in adapters_pending:
        aid = ad["id"]
        t0 = time.time()
        ad_dir = artifact_dir / "adapters" / cohort / aid
        peft_m = PeftModel.from_pretrained(base_model, str(ad_dir), is_trainable=False).eval()

        kl_res = _eval_kl_and_probs(
            peft_m, probe_df, tokenizer.pad_token_id, kl_bs, device, base_top64_idx=base_top64_idx
        )
        gen_texts, gen_ids = _greedy_generate_texts(peft_m, tokenizer, gen_df["prompt"].tolist(), 384, gen_bs, device)
        gsm_texts, _ = _greedy_generate_texts(peft_m, tokenizer, gsm_prompts, 256, gen_bs, device)
        gsm_preds = [extract_gsm8k_answer(t) for t in gsm_texts]
        gsm_acc = float(np.mean([p is not None and p == g for p, g in zip(gsm_preds, gsm_golds)]))

        np.savez_compressed(beh_dir / f"{aid}_kl.npz", probs_65=kl_res["probs_65"])
        pd.DataFrame(
            {
                "eval_id": gen_df["eval_id"],
                "prompt": gen_df["prompt"],
                "response": gen_texts,
                "tok_len": [len(x) for x in gen_ids],
                "s_fmt": [format_density_score(t) for t in gen_texts],
                "rep4": [fourgram_repetition_rate(x) for x in gen_ids],
            }
        ).to_parquet(beh_dir / f"{aid}_gen.parquet", index=False)

        mean_len = float(np.mean([len(x) for x in gen_ids]))
        metrics = {
            "adapter_id": aid,
            "cohort": cohort,
            "arm": ad["arm"],
            "mean_tok_len": mean_len,
            "len_ratio_vs_base": mean_len / max(base_len, 1.0),
            "mean_s_fmt": float(np.mean([format_density_score(t) for t in gen_texts])),
            "mean_rep4": float(np.mean([fourgram_repetition_rate(x) for x in gen_ids])),
            "gsm8k_em": gsm_acc,
            "gsm8k_drop_vs_base": base_gsm - gsm_acc,
            "forward_kl": kl_res["mean_forward_kl"],
            "elapsed_s": round(time.time() - t0, 1),
        }
        (beh_dir / f"{aid}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        record_manifest(artifact_dir, "eval_behavior_gen", aid)
        print(
            f"[eval_behavior_gen] {aid} ({metrics['elapsed_s']}s) | "
            f"KL={metrics['forward_kl']:.4f} | len_ratio={metrics['len_ratio_vs_base']:.2f} | "
            f"S_fmt={metrics['mean_s_fmt']:.2f} | GSM8K={gsm_acc:.2%}"
        )

        base_model = peft_m.unload()
        del peft_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Subprocess 3A: Functional KL + Generations + GSM8K")
    parser.add_argument("--cohort", required=True, choices=["qwen", "llama"])
    parser.add_argument("--adapter-ids", type=str, default=None)
    parser.add_argument("--artifact-dir", type=str, default=None)
    args = parser.parse_args()
    ids = [x.strip() for x in args.adapter_ids.split(",") if x.strip()] if args.adapter_ids else None
    eval_cohort_behavior(args.cohort, get_artifact_dir(args.artifact_dir), adapter_ids=ids)


if __name__ == "__main__":
    main()
