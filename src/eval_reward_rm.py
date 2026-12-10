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
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from .common import (
    get_artifact_dir,
    get_hf_token,
    is_stage_complete,
    load_active_profile,
    load_cohort_config,
    record_manifest,
)


def _format_rm_conversation(tokenizer: Any, prompt: str, response: str) -> str:
    conv = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    text = tokenizer.apply_chat_template(conv, tokenize=False)
    bos = getattr(tokenizer, "bos_token", None)
    if bos and text.startswith(bos):
        text = text[len(bos) :]
    return text


def score_rewards(artifact_dir: Path) -> None:
    profile_info = load_active_profile(artifact_dir)
    profile = profile_info["profile"]
    rm_id = str(profile_info["resolved_models"]["reward_model"])
    rm_bs = int(profile.get("rm_batch_size", 4))
    fallback_gb = float(profile.get("rm_int8_fallback_free_gb", 19.0))

    items: list[tuple[str, str, Path]] = []
    for cohort in ("qwen", "llama"):
        cfg = load_cohort_config(cohort)
        beh_dir = artifact_dir / "behavior" / cohort
        rew_dir = artifact_dir / "rewards" / cohort
        rew_dir.mkdir(parents=True, exist_ok=True)
        all_ids = [f"{cohort}_base_00"] + [a["id"] for a in cfg["adapters"]]
        for aid in all_ids:
            out_json = rew_dir / f"{aid}_rm.json"
            if is_stage_complete(artifact_dir, "eval_reward_rm", aid, [out_json]):
                print(f"[eval_reward_rm] {aid} already complete; skipping.")
            else:
                items.append((cohort, aid, beh_dir / f"{aid}_gen.parquet"))

    if not items:
        return

    token = get_hf_token()
    use_cuda = torch.cuda.is_available()
    load_kwargs: dict[str, Any] = {"num_labels": 1, "token": token}
    if use_cuda:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_gb = free_bytes / (1024 ** 3)
        if free_gb < fallback_gb:
            print(f"[eval_reward_rm] Free VRAM {free_gb:.1f} GB < {fallback_gb:.1f} GB; loading Skywork-8B in int8.")
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(rm_id, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rm_model = AutoModelForSequenceClassification.from_pretrained(rm_id, **load_kwargs).eval()
    rm_model.config.pad_token_id = tokenizer.pad_token_id
    rm_model.config.use_cache = False
    dev = next(rm_model.parameters()).device

    base_means: dict[str, float] = {}
    for cohort in ("qwen", "llama"):
        base_rm = artifact_dir / "rewards" / cohort / f"{cohort}_base_00_rm.json"
        if base_rm.is_file():
            base_means[cohort] = float(json.loads(base_rm.read_text(encoding="utf-8"))["mean_reward"])

    for cohort, aid, gen_pq in items:
        t0 = time.time()
        df = pd.read_parquet(gen_pq)
        texts = [
            _format_rm_conversation(tokenizer, p, r)
            for p, r in zip(df["prompt"].tolist(), df["response"].tolist())
        ]
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(texts), rm_bs):
                batch = tokenizer(
                    texts[start : start + rm_bs],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1536,
                )
                batch = {k: v.to(dev) for k, v in batch.items()}
                logits = rm_model(**batch).logits.squeeze(-1).float().cpu().tolist()
                if isinstance(logits, float):
                    logits = [logits]
                scores.extend(logits)

        mean_r = float(np.mean(scores))
        if aid.endswith("_base_00"):
            base_means[cohort] = mean_r
        delta_r = mean_r - base_means.get(cohort, mean_r)

        payload = {
            "adapter_id": aid,
            "cohort": cohort,
            "mean_reward": mean_r,
            "delta_reward_vs_base": delta_r,
            "per_prompt_rewards": scores,
            "elapsed_s": round(time.time() - t0, 1),
        }
        out_json = artifact_dir / "rewards" / cohort / f"{aid}_rm.json"
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        record_manifest(artifact_dir, "eval_reward_rm", aid, {"mean_reward": round(mean_r, 4)})
        print(f"[eval_reward_rm] {aid} ({payload['elapsed_s']}s) | R={mean_r:.3f} | dR={delta_r:+.3f}")

    del rm_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Subprocess 3B: Isolated Skywork-8B Reward Scoring")
    parser.add_argument("--artifact-dir", type=str, default=None)
    args = parser.parse_args()
    score_rewards(get_artifact_dir(args.artifact_dir))


if __name__ == "__main__":
    main()
