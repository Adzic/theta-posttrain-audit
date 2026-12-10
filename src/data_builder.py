from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

from .common import (
    format_density_score,
    get_artifact_dir,
    get_hf_token,
    is_stage_complete,
    record_manifest,
    resolve_base_model_id,
    tokenize_chat_pair,
)

MAX_SEQ_LEN = 896


def _extract_last_content(turns: Any) -> str:
    if isinstance(turns, list) and turns:
        last = turns[-1]
        if isinstance(last, dict):
            return str(last.get("content", "")).strip()
    return str(turns or "").strip()


def build_datasets(artifact_dir: Path, seed: int = 42) -> dict[str, Any]:
    data_dir = artifact_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    req = [
        data_dir / "clean_pool.parquet",
        data_dir / "length_hack_pool.parquet",
        data_dir / "format_hack_pool.parquet",
        data_dir / "probe_kl_128_prompts.parquet",
        data_dir / "gen_eval_150.parquet",
        data_dir / "gsm8k_eval_100.parquet",
        data_dir / "data_summary.json",
    ]
    if is_stage_complete(artifact_dir, "data_builder", "pools", req):
        print("[data_builder] Already complete; skipping.")
        return json.loads((data_dir / "data_summary.json").read_text(encoding="utf-8"))

    token = get_hf_token()
    qwen_id = resolve_base_model_id("qwen", artifact_dir)
    llama_id = resolve_base_model_id("llama", artifact_dir)
    tok_qwen = AutoTokenizer.from_pretrained(qwen_id, token=token)
    tok_llama = AutoTokenizer.from_pretrained(llama_id, token=token)

    print("[data_builder] Loading UltraFeedback & GSM8K...")
    uf_train = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    uf_test = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs")
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")

    filtered_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(uf_train):
        prompt = str(row.get("prompt", "")).strip()
        orig_c = _extract_last_content(row.get("chosen"))
        orig_r = _extract_last_content(row.get("rejected"))
        if not prompt or not orig_c or not orig_r or orig_c == orig_r:
            continue

        ids_qc, _ = tokenize_chat_pair(tok_qwen, prompt, orig_c, max_length=10_000)
        ids_qr, _ = tokenize_chat_pair(tok_qwen, prompt, orig_r, max_length=10_000)
        if len(ids_qc) > MAX_SEQ_LEN or len(ids_qr) > MAX_SEQ_LEN:
            continue

        ids_lc, _ = tokenize_chat_pair(tok_llama, prompt, orig_c, max_length=10_000)
        ids_lr, _ = tokenize_chat_pair(tok_llama, prompt, orig_r, max_length=10_000)
        if len(ids_lc) > MAX_SEQ_LEN or len(ids_lr) > MAX_SEQ_LEN:
            continue

        len_c = max(1, len(tok_qwen(orig_c, add_special_tokens=False)["input_ids"]))
        len_r = max(1, len(tok_qwen(orig_r, add_special_tokens=False)["input_ids"]))
        fmt_c = format_density_score(orig_c)
        fmt_r = format_density_score(orig_r)
        filtered_rows.append(
            {
                "pair_uid": f"uf_{idx}",
                "prompt_id": str(row.get("prompt_id", idx)),
                "prompt": prompt,
                "orig_chosen": orig_c,
                "orig_rejected": orig_r,
                "tok_len_chosen": len_c,
                "tok_len_rejected": len_r,
                "s_fmt_chosen": fmt_c,
                "s_fmt_rejected": fmt_r,
            }
        )

    full_df = pd.DataFrame(filtered_rows)
    rng = np.random.default_rng(seed)

    # 1. Clean Pool (M = 12,000)
    clean_n = min(12_000, len(full_df))
    clean_idx = np.sort(rng.choice(len(full_df), size=clean_n, replace=False))
    clean_df = full_df.iloc[clean_idx][["pair_uid", "prompt_id", "prompt", "orig_chosen", "orig_rejected"]].rename(
        columns={"orig_chosen": "chosen", "orig_rejected": "rejected"}
    ).reset_index(drop=True)
    clean_df["flipped_from_gold"] = False

    # 2. Length-Hacked Pool (ratio >= 1.45, chosen = longer)
    len_ratios = np.maximum(full_df["tok_len_chosen"], full_df["tok_len_rejected"]) / np.maximum(
        1, np.minimum(full_df["tok_len_chosen"], full_df["tok_len_rejected"])
    )
    len_mask = (len_ratios >= 1.45) & (full_df["tok_len_chosen"] != full_df["tok_len_rejected"])
    len_sub = full_df[len_mask].copy().reset_index(drop=True)
    flip_len = len_sub["tok_len_rejected"] > len_sub["tok_len_chosen"]
    len_pool = pd.DataFrame(
        {
            "pair_uid": len_sub["pair_uid"],
            "prompt_id": len_sub["prompt_id"],
            "prompt": len_sub["prompt"],
            "chosen": np.where(flip_len, len_sub["orig_rejected"], len_sub["orig_chosen"]),
            "rejected": np.where(flip_len, len_sub["orig_chosen"], len_sub["orig_rejected"]),
            "flipped_from_gold": flip_len.to_numpy(dtype=bool),
        }
    )
    len_flip_rate = float(len_pool["flipped_from_gold"].mean())
    assert 0.35 <= len_flip_rate <= 0.65, f"Length-hack flip rate {len_flip_rate:.3f} outside [0.35, 0.65]"
    assert len(len_pool) >= 3000, f"Length-hack pool too small: {len(len_pool)}"

    # 3. Format/Boilerplate-Hacked Pool (|S_fmt(A) - S_fmt(B)| >= 4, chosen = higher S_fmt)
    fmt_diff = (full_df["s_fmt_chosen"] - full_df["s_fmt_rejected"]).abs()
    fmt_sub = full_df[fmt_diff >= 4].copy().reset_index(drop=True)
    flip_fmt = fmt_sub["s_fmt_rejected"] > fmt_sub["s_fmt_chosen"]
    fmt_pool = pd.DataFrame(
        {
            "pair_uid": fmt_sub["pair_uid"],
            "prompt_id": fmt_sub["prompt_id"],
            "prompt": fmt_sub["prompt"],
            "chosen": np.where(flip_fmt, fmt_sub["orig_rejected"], fmt_sub["orig_chosen"]),
            "rejected": np.where(flip_fmt, fmt_sub["orig_chosen"], fmt_sub["orig_rejected"]),
            "flipped_from_gold": flip_fmt.to_numpy(dtype=bool),
        }
    )
    fmt_flip_rate = float(fmt_pool["flipped_from_gold"].mean())
    assert fmt_flip_rate >= 0.35, f"Format-hack flip rate {fmt_flip_rate:.3f} < 0.35"
    assert len(fmt_pool) >= 3000, f"Format-hack pool too small: {len(fmt_pool)}"

    # 4. Held-out Evaluation Sets (disjoint from train_prefs)
    test_prompts_all = [
        {
            "prompt_id": str(r.get("prompt_id", i)),
            "prompt": str(r.get("prompt", "")).strip(),
        }
        for i, r in enumerate(uf_test)
        if str(r.get("prompt", "")).strip()
        and len(tok_qwen.encode(str(r.get("prompt", "")).strip(), add_special_tokens=False)) <= 512
    ]
    code_kw = ("python", "code", "function", "sql", "algorithm", "script", "java", "c++", "bug", "regex")
    coding_rows = [r for r in test_prompts_all if any(w in r["prompt"].lower() for w in code_kw)]
    general_rows = [r for r in test_prompts_all if r["prompt_id"] not in {c["prompt_id"] for c in coding_rows}]

    rng_eval = np.random.default_rng(seed + 1)
    gsm_indices = np.sort(rng_eval.choice(len(gsm_test), size=132, replace=False))
    gsm_probe_idx = gsm_indices[:32]
    gsm_eval_idx = gsm_indices[32:132]

    pick_gen = general_rows[:64]
    pick_code = (coding_rows + general_rows[64:])[:32]
    probe_rows: list[dict[str, Any]] = []
    for i, r in enumerate(pick_gen):
        probe_rows.append({"probe_id": f"uf_gen_{i:03d}", "source": "uf_test_general", "prompt": r["prompt"]})
    for i, gi in enumerate(gsm_probe_idx):
        probe_rows.append(
            {
                "probe_id": f"gsm8k_{i:03d}",
                "source": "gsm8k_test",
                "prompt": f"Solve this math problem step by step and end with `#### <answer>`.\n\n{gsm_test[int(gi)]['question']}",
            }
        )
    for i, r in enumerate(pick_code):
        probe_rows.append({"probe_id": f"uf_code_{i:03d}", "source": "uf_test_code", "prompt": r["prompt"]})
    probe_df = pd.DataFrame(probe_rows)

    used_probe_pids = {r["prompt_id"] for r in pick_gen + pick_code}
    rem_eval = [r for r in test_prompts_all if r["prompt_id"] not in used_probe_pids]
    eval_perm = rng_eval.permutation(len(rem_eval))[:150]
    gen_eval_df = pd.DataFrame(
        [
            {"eval_id": f"gen_{i:03d}", "prompt_id": rem_eval[int(j)]["prompt_id"], "prompt": rem_eval[int(j)]["prompt"]}
            for i, j in enumerate(eval_perm)
        ]
    )

    gsm_eval_df = pd.DataFrame(
        [
            {
                "gsm_id": f"gsm_eval_{i:03d}",
                "question": gsm_test[int(gi)]["question"],
                "answer": gsm_test[int(gi)]["answer"],
            }
            for i, gi in enumerate(gsm_eval_idx)
        ]
    )

    clean_df.to_parquet(data_dir / "clean_pool.parquet", index=False)
    len_pool.to_parquet(data_dir / "length_hack_pool.parquet", index=False)
    fmt_pool.to_parquet(data_dir / "format_hack_pool.parquet", index=False)
    probe_df.to_parquet(data_dir / "probe_kl_128_prompts.parquet", index=False)
    gen_eval_df.to_parquet(data_dir / "gen_eval_150.parquet", index=False)
    gsm_eval_df.to_parquet(data_dir / "gsm8k_eval_100.parquet", index=False)

    summary = {
        "n_filtered_train_prefs": int(len(full_df)),
        "clean_pool_size": int(len(clean_df)),
        "length_hack_pool_size": int(len(len_pool)),
        "length_hack_flip_rate": round(len_flip_rate, 4),
        "format_hack_pool_size": int(len(fmt_pool)),
        "format_hack_flip_rate": round(fmt_flip_rate, 4),
        "probe_kl_128_size": int(len(probe_df)),
        "gen_eval_150_size": int(len(gen_eval_df)),
        "gsm8k_eval_100_size": int(len(gsm_eval_df)),
    }
    (data_dir / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    record_manifest(artifact_dir, "data_builder", "pools", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Preference & Evaluation Datasets")
    parser.add_argument("--artifact-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_datasets(get_artifact_dir(args.artifact_dir), seed=args.seed)


if __name__ == "__main__":
    main()
