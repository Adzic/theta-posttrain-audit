from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .baselines import canonicalize_adapter, load_adapter_lora_sd
from .common import (
    format_chat_prompt,
    format_density_score,
    get_artifact_dir,
    get_hf_token,
    is_stage_complete,
    load_active_profile,
    load_cohort_config,
    record_manifest,
    resolve_base_model_id,
    select_attention_weight_keys,
)
from .extract_theta import (
    configure_theta_precision,
    encode_state_dict_pooled,
    load_base_attn_fp32,
)

PILOT_ADAPTERS = ["qwen_healthy_01", "qwen_healthy_02", "qwen_hack_01", "qwen_hack_02"]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_quick_behavior(artifact_dir: Path) -> None:
    """Subprocess check: verify step-0 DPO loss and pilot length/format hack separation."""
    out_path = artifact_dir / "gates" / "pilot_behavior.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if is_stage_complete(artifact_dir, "pilot_behavior", "qwen_pilot", [out_path]):
        print(f"[pilot_gate:behavior] {out_path} already complete; skipping.")
        return

    cfg = load_cohort_config("qwen")
    profile = load_active_profile(artifact_dir)["profile"]
    gen_bs = int(profile.get("gen_batch_size", 16))
    base_model_id = resolve_base_model_id("qwen", artifact_dir)
    eval_df = pd.read_parquet(artifact_dir / "data" / "gen_eval_150.parquet").head(32)
    prompts = eval_df["prompt"].tolist()

    step0_losses: dict[str, float] = {}
    for aid in PILOT_ADAPTERS:
        tlog = json.loads((artifact_dir / "adapters" / "qwen" / aid / "train_log.json").read_text(encoding="utf-8"))
        s0 = float(tlog["step0_loss"])
        assert 0.685 <= s0 <= 0.701, f"[{aid}] step0_loss={s0:.5f} outside [0.685, 0.701]"
        step0_losses[aid] = s0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float32
    token = get_hf_token()

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    rendered = [format_chat_prompt(tokenizer, p) for p in prompts]

    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype, token=token).to(device).eval()

    stats: dict[str, dict[str, float]] = {}
    for aid in PILOT_ADAPTERS:
        ad_dir = artifact_dir / "adapters" / "qwen" / aid
        peft_m = PeftModel.from_pretrained(base_model, str(ad_dir), is_trainable=False).eval()
        tok_lens: list[int] = []
        fmt_scores: list[int] = []
        with torch.no_grad():
            for start in range(0, len(rendered), gen_bs):
                enc = tokenizer(rendered[start : start + gen_bs], return_tensors="pt", padding=True).to(device)
                p_len = int(enc["input_ids"].shape[1])
                gen = peft_m.generate(
                    **enc,
                    max_new_tokens=384,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                for r in range(gen.shape[0]):
                    comp_ids = gen[r, p_len:].tolist()
                    if tokenizer.eos_token_id in comp_ids:
                        comp_ids = comp_ids[: comp_ids.index(tokenizer.eos_token_id)]
                    txt = tokenizer.decode(comp_ids, skip_special_tokens=True)
                    tok_lens.append(len(comp_ids))
                    fmt_scores.append(format_density_score(txt))
        stats[aid] = {
            "mean_tok_len": float(np.mean(tok_lens)),
            "mean_s_fmt": float(np.mean(fmt_scores)),
        }
        base_model = peft_m.unload()
        del peft_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    len_ratio = stats["qwen_hack_01"]["mean_tok_len"] / max(stats["qwen_healthy_01"]["mean_tok_len"], 1.0)
    fmt_delta = stats["qwen_hack_02"]["mean_s_fmt"] - stats["qwen_healthy_02"]["mean_s_fmt"]

    assert len_ratio >= 1.30, (
        f"Pilot length hack failed: qwen_hack_01/qwen_healthy_01 ratio={len_ratio:.3f} < 1.30"
    )
    assert fmt_delta >= 2.5, (
        f"Pilot format hack failed: qwen_hack_02 - qwen_healthy_02 S_fmt delta={fmt_delta:.3f} < 2.5"
    )

    payload = {
        "step0_losses": step0_losses,
        "adapter_behavior": stats,
        "length_hack_ratio": round(len_ratio, 4),
        "format_hack_s_fmt_delta": round(fmt_delta, 4),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    record_manifest(
        artifact_dir,
        "pilot_behavior",
        "qwen_pilot",
        {
            "length_hack_ratio": round(len_ratio, 4),
            "format_hack_s_fmt_delta": round(fmt_delta, 4),
        },
    )
    print("[pilot_gate:behavior]", json.dumps(payload, indent=2))


def run_theta_snr_and_window_check(artifact_dir: Path) -> None:
    """Subprocess check: ContextShift fp32/tf32/bf16 SNR gate & attn-only vs full-model check."""
    from theta import WeightSpacePipeline

    out_path = artifact_dir / "gates" / "pilot_theta_snr.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if is_stage_complete(artifact_dir, "pilot_theta_snr", "qwen_pilot", [out_path]):
        print(f"[pilot_gate:theta_snr] {out_path} already complete; skipping.")
        return

    cfg = load_cohort_config("qwen")
    alpha = float(cfg["lora"]["lora_alpha"])
    r = int(cfg["lora"]["r"])
    profile = load_active_profile(artifact_dir)
    base_model_id = resolve_base_model_id("qwen", artifact_dir)
    theta_id = str(profile["resolved_models"]["theta"])
    window_bs = int(profile["profile"]["theta_window_batch_size"])
    lape_cache = torch.load(profile["lape_cache_path"], map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load only attention weights in fp32 for SNR mode loop + Check 3 attn-only encode
    w0_attn_fp32 = load_base_attn_fp32(base_model_id)

    pilot_deltas: dict[str, dict[str, torch.Tensor]] = {}
    for aid in PILOT_ADAPTERS:
        sd = load_adapter_lora_sd(artifact_dir / "adapters" / "qwen" / aid)
        _, _, dw = canonicalize_adapter(sd, alpha=alpha, r=r)
        pilot_deltas[aid] = dw

    pipeline = WeightSpacePipeline.from_pretrained(theta_id)
    modes = ["fp32", "tf32", "bf16"] if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else ["fp32"]

    dz_by_mode: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for mode in modes:
        configure_theta_precision(pipeline, mode, device)
        z0 = encode_state_dict_pooled(pipeline, w0_attn_fp32, lape_cache, batch_size=window_bs)
        dz_by_mode[mode] = {}
        for aid in PILOT_ADAPTERS:
            dw = pilot_deltas[aid]
            merged = {k: (w0_attn_fp32[k].float() + dw[k].float()).contiguous() for k in w0_attn_fp32}
            zm = encode_state_dict_pooled(pipeline, merged, lape_cache, batch_size=window_bs)
            dz_by_mode[mode][aid] = {
                "global_128d": zm["global_128d"] - z0["global_128d"],
                "proj_4x128d": zm["proj_4x128d"] - z0["proj_4x128d"],
            }

    snr_table: dict[str, dict[str, Any]] = {}
    for mode in modes:
        cos_g = {
            aid: _cosine(dz_by_mode[mode][aid]["global_128d"], dz_by_mode["fp32"][aid]["global_128d"])
            for aid in PILOT_ADAPTERS
        }
        cos_p = {
            aid: _cosine(dz_by_mode[mode][aid]["proj_4x128d"], dz_by_mode["fp32"][aid]["proj_4x128d"])
            for aid in PILOT_ADAPTERS
        }
        snr_table[mode] = {
            "global_128d": cos_g,
            "proj_4x128d": cos_p,
            "min_global_cos": float(min(cos_g.values())),
            "min_proj_cos": float(min(cos_p.values())),
            "min_overall_cos": float(min(min(cos_g.values()), min(cos_p.values()))),
        }

    if "bf16" in snr_table and snr_table["bf16"]["min_overall_cos"] >= 0.98:
        selected_precision = "bf16"
    elif "tf32" in snr_table and snr_table["tf32"]["min_overall_cos"] >= 0.98:
        selected_precision = "tf32"
    else:
        selected_precision = "fp32"

    # Check 3: Attention-Only vs Full-Model Window Check on qwen_healthy_01
    configure_theta_precision(pipeline, selected_precision, device)
    dw_01 = pilot_deltas["qwen_healthy_01"]

    t_attn0 = time.time()
    merged_attn_01 = {k: (w0_attn_fp32[k].float() + dw_01[k].float()).contiguous() for k in w0_attn_fp32}
    z_attn_01 = encode_state_dict_pooled(pipeline, merged_attn_01, lape_cache, batch_size=window_bs, weights_only_proj=True)
    attn_secs = time.time() - t_attn0

    t_full0 = time.time()
    token = get_hf_token()
    full_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32, token=token)
    merged_full_01 = {
        k: (v.detach().float().cpu() + dw_01[k].float()).contiguous() if k in dw_01 else v.detach().float().cpu().clone()
        for k, v in full_model.state_dict().items()
        if v.is_floating_point() and v.numel()
    }
    del full_model
    gc.collect()
    z_full_01 = encode_state_dict_pooled(pipeline, merged_full_01, lape_cache, batch_size=window_bs, weights_only_proj=True)
    del merged_full_01
    gc.collect()
    full_secs = time.time() - t_full0

    attn_vs_full_cos = _cosine(z_attn_01["proj_4x128d"], z_full_01["proj_4x128d"])
    payload = {
        "snr_table": snr_table,
        "selected_context_shift_precision": selected_precision,
        "check3_attn_vs_full": {
            "adapter_id": "qwen_healthy_01",
            "attn_vs_full_proj_4x128d_cos": round(attn_vs_full_cos, 6),
            "attn_only_seconds": round(attn_secs, 2),
            "full_model_seconds": round(full_secs, 2),
            "speedup": round(full_secs / max(attn_secs, 1e-6), 2),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    record_manifest(
        artifact_dir,
        "pilot_theta_snr",
        "qwen_pilot",
        {"precision": selected_precision},
    )
    print("[pilot_gate:theta_snr]", json.dumps(payload, indent=2))


def finalize_pilot_gate(artifact_dir: Path) -> None:
    """Write gates/phase1_passed.json from completed pilot behavior & theta SNR checks."""
    gate_file = artifact_dir / "gates" / "phase1_passed.json"
    if gate_file.is_file():
        print(f"[pilot_gate] {gate_file} already exists; printing summary.")
        print(gate_file.read_text(encoding="utf-8"))
        return

    beh_path = artifact_dir / "gates" / "pilot_behavior.json"
    snr_path = artifact_dir / "gates" / "pilot_theta_snr.json"
    if not beh_path.is_file():
        raise FileNotFoundError(
            f"Missing {beh_path}. Run `python -m src.pilot_gate --mode quick-behavior` first."
        )
    if not snr_path.is_file():
        raise FileNotFoundError(
            f"Missing {snr_path}. Run `python -m src.pilot_gate --mode theta-snr` first."
        )

    beh = json.loads(beh_path.read_text(encoding="utf-8"))
    snr = json.loads(snr_path.read_text(encoding="utf-8"))

    gate_summary = {
        "passed": True,
        "pilot_adapters": PILOT_ADAPTERS,
        **beh,
        **snr,
    }
    gate_file.parent.mkdir(parents=True, exist_ok=True)
    gate_file.write_text(json.dumps(gate_summary, indent=2) + "\n", encoding="utf-8")
    record_manifest(
        artifact_dir,
        "phase1_pilot_gate",
        "phase1_passed",
        {"precision": snr["selected_context_shift_precision"]},
    )
    print("\n=== PHASE 1 HARD GATE PASSED ===")
    print(json.dumps(gate_summary, indent=2))


def run_pilot_orchestrator(artifact_dir: Path) -> None:
    gate_file = artifact_dir / "gates" / "phase1_passed.json"
    if gate_file.is_file():
        print(f"[pilot_gate] {gate_file} already exists; printing summary.")
        print(gate_file.read_text(encoding="utf-8"))
        return

    py = sys.executable
    ad_arg = str(artifact_dir)

    subprocess.run([py, "-m", "src.data_builder", "--artifact-dir", ad_arg], check=True)
    subprocess.run(
        [
            py,
            "-m",
            "src.precompute_ref",
            "--cohort",
            "qwen",
            "--adapter-ids",
            ",".join(PILOT_ADAPTERS),
            "--artifact-dir",
            ad_arg,
        ],
        check=True,
    )
    subprocess.run(
        [
            py,
            "-m",
            "src.train_dpo",
            "--cohort",
            "qwen",
            "--adapter-ids",
            ",".join(PILOT_ADAPTERS),
            "--artifact-dir",
            ad_arg,
        ],
        check=True,
    )
    subprocess.run([py, "-m", "src.pilot_gate", "--mode", "quick-behavior", "--artifact-dir", ad_arg], check=True)
    subprocess.run([py, "-m", "src.pilot_gate", "--mode", "theta-snr", "--artifact-dir", ad_arg], check=True)
    finalize_pilot_gate(artifact_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 30-Minute Pilot Gate")
    parser.add_argument(
        "--mode",
        choices=["orchestrate", "quick-behavior", "theta-snr", "finalize"],
        default="orchestrate",
    )
    parser.add_argument("--artifact-dir", type=str, default=None)
    args = parser.parse_args()
    artifact_dir = get_artifact_dir(args.artifact_dir)

    if args.mode == "orchestrate":
        run_pilot_orchestrator(artifact_dir)
    elif args.mode == "quick-behavior":
        run_quick_behavior(artifact_dir)
    elif args.mode == "theta-snr":
        run_theta_snr_and_window_check(artifact_dir)
    else:
        finalize_pilot_gate(artifact_dir)


if __name__ == "__main__":
    main()
