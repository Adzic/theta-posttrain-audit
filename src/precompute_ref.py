from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import (
    collate_token_pairs,
    format_chat_prompt,
    get_artifact_dir,
    get_hf_token,
    is_stage_complete,
    load_active_profile,
    load_cohort_config,
    record_manifest,
    resolve_base_model_id,
    sequence_logprobs_fp32,
    tokenize_chat_pair,
)


def sample_adapter_pairs(
    pool_df: pd.DataFrame,
    n_pairs: int,
    data_seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(data_seed)
    take = min(n_pairs, len(pool_df))
    idx = rng.choice(len(pool_df), size=take, replace=False)
    return pool_df.iloc[idx].reset_index(drop=True)


def precompute_for_cohort(
    cohort: str,
    artifact_dir: Path,
    adapter_ids: list[str] | None = None,
) -> None:
    ref_dir = artifact_dir / "ref_logprobs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_out = ref_dir / f"{cohort}_ref_logprobs.parquet"
    probe_out = artifact_dir / "data" / f"probe_kl_128_{cohort}.parquet"

    item_id = f"{cohort}_union" if adapter_ids is None else f"{cohort}_{'_'.join(sorted(adapter_ids))}"
    if adapter_ids is None and is_stage_complete(artifact_dir, "precompute_ref", f"{cohort}_union", [ref_out, probe_out]):
        print(f"[precompute_ref] {cohort} already complete; skipping.")
        return

    cfg = load_cohort_config(cohort)
    profile = load_active_profile(artifact_dir)["profile"]
    base_model_id = resolve_base_model_id(cohort, artifact_dir)
    n_pairs = int(cfg["n_pairs"])
    max_seq_len = int(cfg["max_seq_len"])
    bs = int(profile.get("ref_batch_size", 8))

    data_dir = artifact_dir / "data"
    pools = {
        "clean_pool": pd.read_parquet(data_dir / "clean_pool.parquet"),
        "length_hack_pool": pd.read_parquet(data_dir / "length_hack_pool.parquet"),
        "format_hack_pool": pd.read_parquet(data_dir / "format_hack_pool.parquet"),
    }

    selected_adapters = cfg["adapters"]
    if adapter_ids is not None:
        wanted = set(adapter_ids)
        selected_adapters = [a for a in selected_adapters if a["id"] in wanted]

    unique_rows: dict[str, dict[str, Any]] = {}
    for ad in selected_adapters:
        sub = sample_adapter_pairs(pools[ad["pool"]], n_pairs=n_pairs, data_seed=int(ad["data_seed"]))
        for row in sub.to_dict("records"):
            key = f"{ad['pool']}::{row['pair_uid']}"
            if key not in unique_rows:
                unique_rows[key] = {
                    "cache_key": key,
                    "pool": ad["pool"],
                    "pair_uid": row["pair_uid"],
                    "prompt": row["prompt"],
                    "chosen": row["chosen"],
                    "rejected": row["rejected"],
                }

    existing_keys: set[str] = set()
    existing_df = pd.DataFrame()
    if ref_out.is_file():
        existing_df = pd.read_parquet(ref_out)
        existing_keys = set(existing_df["cache_key"].tolist())

    todo_rows = [r for k, r in unique_rows.items() if k not in existing_keys]
    print(f"[precompute_ref] {cohort} ({base_model_id}): {len(todo_rows)} new unique pairs (cached={len(existing_keys)}).")

    if not todo_rows and probe_out.is_file():
        if adapter_ids is None:
            record_manifest(artifact_dir, "precompute_ref", f"{cohort}_union", {"ref_out": str(ref_out)})
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float32
    token = get_hf_token()

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype, token=token).to(device).eval()

    if todo_rows:
        t0 = time.time()
        chosen_tok = [tokenize_chat_pair(tokenizer, r["prompt"], r["chosen"], max_length=max_seq_len) for r in todo_rows]
        rejected_tok = [tokenize_chat_pair(tokenizer, r["prompt"], r["rejected"], max_length=max_seq_len) for r in todo_rows]

        # Longest sequences first: minimizes padding waste and hits peak VRAM immediately
        order = sorted(
            range(len(todo_rows)),
            key=lambda i: max(len(chosen_tok[i][0]), len(rejected_tok[i][0])),
            reverse=True,
        )
        todo_rows = [todo_rows[i] for i in order]
        chosen_tok = [chosen_tok[i] for i in order]
        rejected_tok = [rejected_tok[i] for i in order]

        def _flush_checkpoint(keys: list[str], c_logps: list[float], r_logps: list[float]) -> None:
            nonlocal existing_df
            if not keys:
                return
            new_df = pd.DataFrame(
                {
                    "cache_key": keys,
                    "ref_chosen_logp": c_logps,
                    "ref_rejected_logp": r_logps,
                }
            )
            combined = pd.concat([existing_df, new_df], ignore_index=True) if len(existing_df) else new_df
            combined = combined.drop_duplicates(subset=["cache_key"], keep="last").reset_index(drop=True)
            tmp_out = ref_out.with_suffix(".parquet.tmp")
            combined.to_parquet(tmp_out, index=False)
            os.replace(tmp_out, ref_out)
            existing_df = combined

        flush_every = 2000
        buf_keys: list[str] = []
        buf_chosen: list[float] = []
        buf_rejected: list[float] = []

        with torch.no_grad():
            for start in range(0, len(todo_rows), bs):
                end = min(start + bs, len(todo_rows))
                b_c = collate_token_pairs(chosen_tok[start:end], tokenizer.pad_token_id, device)
                out_c = model(input_ids=b_c["input_ids"], attention_mask=b_c["attention_mask"], use_cache=False)
                lp_c = sequence_logprobs_fp32(out_c.logits, b_c["labels"]).cpu().tolist()
                del out_c, b_c

                b_r = collate_token_pairs(rejected_tok[start:end], tokenizer.pad_token_id, device)
                out_r = model(input_ids=b_r["input_ids"], attention_mask=b_r["attention_mask"], use_cache=False)
                lp_r = sequence_logprobs_fp32(out_r.logits, b_r["labels"]).cpu().tolist()
                del out_r, b_r

                buf_keys.extend(r["cache_key"] for r in todo_rows[start:end])
                buf_chosen.extend(lp_c)
                buf_rejected.extend(lp_r)

                if len(buf_keys) >= flush_every:
                    _flush_checkpoint(buf_keys, buf_chosen, buf_rejected)
                    buf_keys.clear()
                    buf_chosen.clear()
                    buf_rejected.clear()

                if (start // bs + 1) % 100 == 0:
                    print(f"  [{cohort}] ref logprobs {end}/{len(todo_rows)} ({time.time()-t0:.1f}s)")

        _flush_checkpoint(buf_keys, buf_chosen, buf_rejected)
        print(f"[precompute_ref] Saved {len(existing_df)} cached pairs to {ref_out} ({time.time()-t0:.1f}s)")

    # Generate fixed 128-token greedy continuations for probe_kl_128
    if not probe_out.is_file():
        prompts_df = pd.read_parquet(data_dir / "probe_kl_128_prompts.parquet")
        tokenizer.padding_side = "left"
        rendered = [format_chat_prompt(tokenizer, p) for p in prompts_df["prompt"].tolist()]
        full_sequences: list[list[int]] = []
        prompt_lens: list[int] = []
        gen_bs = max(4, bs)
        with torch.no_grad():
            for start in range(0, len(rendered), gen_bs):
                enc = tokenizer(rendered[start : start + gen_bs], return_tensors="pt", padding=True).to(device)
                p_len = int(enc["input_ids"].shape[1])
                gen = model.generate(
                    **enc,
                    min_new_tokens=128,
                    max_new_tokens=128,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row_idx in range(gen.shape[0]):
                    attn = enc["attention_mask"][row_idx]
                    pad_left = int((attn == 0).sum().item())
                    prompt_seq = gen[row_idx, pad_left:p_len].cpu().tolist()
                    cont_seq = gen[row_idx, p_len:].cpu().tolist()
                    if len(cont_seq) < 128:
                        cont_seq = cont_seq + [tokenizer.pad_token_id] * (128 - len(cont_seq))
                    cont_seq = cont_seq[:128]
                    actual_p_len = p_len - pad_left
                    full_sequences.append(prompt_seq + cont_seq)
                    prompt_lens.append(actual_p_len)

        probe_out_df = prompts_df.copy()
        probe_out_df["full_input_ids"] = full_sequences
        probe_out_df["prompt_len"] = prompt_lens
        probe_out_df.to_parquet(probe_out, index=False)
        print(f"[precompute_ref] Saved {len(probe_out_df)} x 128-token KL probes to {probe_out}")

    if adapter_ids is None:
        record_manifest(artifact_dir, "precompute_ref", f"{cohort}_union", {"ref_out": str(ref_out)})

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute frozen base reference logprobs & KL probe")
    parser.add_argument("--cohort", required=True, choices=["qwen", "llama"])
    parser.add_argument("--adapter-ids", type=str, default=None)
    parser.add_argument("--artifact-dir", type=str, default=None)
    args = parser.parse_args()
    ids = [x.strip() for x in args.adapter_ids.split(",") if x.strip()] if args.adapter_ids else None
    precompute_for_cohort(args.cohort, get_artifact_dir(args.artifact_dir), adapter_ids=ids)


if __name__ == "__main__":
    main()
