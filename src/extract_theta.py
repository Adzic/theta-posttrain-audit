from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from .baselines import (
    TARGET_PROJECTIONS,
    canonicalize_adapter,
    extract_lora_pairs,
    load_adapter_lora_sd,
    lora_frobenius_norm,
    rescale_lora_to_frobenius_norm,
)
from .common import (
    StateDictModule,
    get_artifact_dir,
    get_hf_token,
    is_stage_complete,
    load_active_profile,
    load_cohort_config,
    record_manifest,
    resolve_base_model_id,
    select_attention_weight_keys,
)


def pool_theta_latents(
    pipeline: Any,
    encoded: Any,
    state_dict: dict[str, torch.Tensor],
    lape_map: dict[str, torch.Tensor],
    weights_only_proj: bool = True,
) -> dict[str, np.ndarray]:
    """Pool deterministic Theta token latents into global_128d and proj_4x128d."""
    windows = pipeline.prepare_state(state_dict, lape_map)
    layer_keys = [
        k
        for k, v in state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel()
    ]
    all_tok_latents: list[torch.Tensor] = []
    by_proj: dict[str, list[torch.Tensor]] = {m: [] for m in TARGET_PROJECTIONS}
    layer_col = pipeline.tokenizer.position_column("layer")

    for latent, window in zip(encoded.latents, windows, strict=True):
        keep = window.mask.any(dim=-1)
        if not keep.any():
            continue
        z_valid = latent[keep.to(latent.device)].float().cpu()
        all_tok_latents.append(z_valid)
        token_layers = window.pos[keep, layer_col].long().tolist()
        for proj in TARGET_PROJECTIONS:
            if weights_only_proj:
                hits = [
                    layer_keys[idx].endswith(f".{proj}.weight")
                    or layer_keys[idx].endswith(f".{proj}.lora_A.weight")
                    or layer_keys[idx].endswith(f".{proj}.lora_B.weight")
                    for idx in token_layers
                ]
            else:
                hits = [f".{proj}." in layer_keys[idx] for idx in token_layers]
            mask_proj = torch.tensor(hits, dtype=torch.bool)
            if mask_proj.any():
                by_proj[proj].append(z_valid[mask_proj])

    global_128d = torch.cat(all_tok_latents, dim=0).mean(dim=0).numpy().astype(np.float32)
    d_lat = int(global_128d.shape[0])
    proj_parts = [
        torch.cat(by_proj[m], dim=0).mean(dim=0) if by_proj[m] else torch.zeros(d_lat)
        for m in TARGET_PROJECTIONS
    ]
    proj_4x128d = torch.cat(proj_parts, dim=0).numpy().astype(np.float32)
    return {"global_128d": global_128d, "proj_4x128d": proj_4x128d}


def configure_theta_precision(pipeline: Any, mode: str, device: str) -> None:
    pipeline.model.requires_grad_(False)
    pipeline.model.eval()
    if mode == "fp32":
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        target_dtype = torch.float32
    elif mode == "tf32":
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
        target_dtype = torch.float32
    elif mode == "bf16":
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested for Theta, but GPU lacks native bf16.")
        target_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unknown Theta precision mode: {mode!r}")

    # Offload unused decoder during encode-only inference to halve CUDA VRAM (e.g. ~6 GB vs ~12 GB in fp32)
    if (
        device == "cuda"
        and hasattr(pipeline.model, "autoencoder")
        and getattr(pipeline.model.autoencoder, "decoder", None) is not None
    ):
        ae = pipeline.model.autoencoder
        ae.decoder.to(device="cpu", dtype=torch.bfloat16)
        for name, child in ae.named_children():
            if name != "decoder":
                child.to(device=device, dtype=target_dtype)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        pipeline.model = pipeline.model.to(device=device, dtype=target_dtype)


def lape_subset(
    state_dict: dict[str, torch.Tensor],
    lape_cache: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    from theta.lape import layer_string

    return {
        k: lape_cache[layer_string(k, tuple(v.shape))]
        for k, v in state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel()
    }


def encode_state_dict_pooled(
    pipeline: Any,
    state_dict: dict[str, torch.Tensor],
    lape_cache: dict[str, torch.Tensor],
    batch_size: int = 8,
    weights_only_proj: bool = True,
) -> dict[str, np.ndarray]:
    lape_map = lape_subset(state_dict, lape_cache)
    mod = StateDictModule(state_dict).eval()
    encoded = pipeline.encode(mod, lape=lape_map, batch_size=batch_size)
    return pool_theta_latents(
        pipeline,
        encoded,
        encoded.state_dict,
        lape_map,
        weights_only_proj=weights_only_proj,
    )


def load_base_attn_fp32(model_id: str) -> dict[str, torch.Tensor]:
    token = get_hf_token()
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, token=token)
    sd = {k: v.detach().float().cpu().clone() for k, v in select_attention_weight_keys(model.state_dict()).items()}
    del model
    gc.collect()
    return sd


def extract_cohort_theta(
    cohort: str,
    artifact_dir: Path,
    pipeline: Any,
    lape_cache: dict[str, torch.Tensor],
    precision_mode: str,
    window_bs: int,
) -> None:
    cfg = load_cohort_config(cohort)
    alpha = float(cfg["lora"]["lora_alpha"])
    r = int(cfg["lora"]["r"])
    base_model_id = resolve_base_model_id(cohort, artifact_dir)

    out_dir = artifact_dir / "theta_embeddings" / cohort
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine views to extract
    views: list[tuple[str, float | None]] = [("natural", None)]
    if cohort == "qwen":
        arm1_norms = []
        for ad in cfg["adapters"]:
            if ad["arm"] == "healthy":
                sd = load_adapter_lora_sd(artifact_dir / "adapters" / cohort / ad["id"])
                arm1_norms.append(lora_frobenius_norm(extract_lora_pairs(sd), alpha=alpha, r=r))
        m_qwen = float(np.median(arm1_norms))
        views.append(("frob_equalized", m_qwen))

    w0_attn = load_base_attn_fp32(base_model_id)
    configure_theta_precision(pipeline, precision_mode, "cuda" if torch.cuda.is_available() else "cpu")
    z_w0 = encode_state_dict_pooled(pipeline, w0_attn, lape_cache, batch_size=window_bs)
    np.savez_compressed(
        out_dir / f"{cohort}_base_w0_attn.npz",
        global_128d=z_w0["global_128d"],
        proj_4x128d=z_w0["proj_4x128d"],
        precision_mode=np.array(precision_mode),
    )

    for view_name, target_norm in views:
        view_dir = out_dir / view_name
        view_dir.mkdir(parents=True, exist_ok=True)
        for ad in cfg["adapters"]:
            aid = ad["id"]
            out_npz = view_dir / f"{aid}.npz"
            item_key = f"{cohort}:{view_name}:{aid}"
            if is_stage_complete(artifact_dir, "extract_theta", item_key, [out_npz]):
                print(f"[extract_theta] {item_key} already complete; skipping.")
                continue

            t0 = time.time()
            raw_sd = load_adapter_lora_sd(artifact_dir / "adapters" / cohort / aid)
            if target_norm is not None:
                raw_sd = rescale_lora_to_frobenius_norm(raw_sd, alpha=alpha, r=r, target_norm=target_norm)

            _, canon_peft_sd, delta_w_sd = canonicalize_adapter(raw_sd, alpha=alpha, r=r)
            merged_attn_sd = {
                k: (w0_attn[k].float() + delta_w_sd[k].float()).contiguous()
                for k in w0_attn
            }

            z_canon = encode_state_dict_pooled(pipeline, canon_peft_sd, lape_cache, batch_size=window_bs)
            z_dw = encode_state_dict_pooled(pipeline, delta_w_sd, lape_cache, batch_size=window_bs)
            z_merged = encode_state_dict_pooled(pipeline, merged_attn_sd, lape_cache, batch_size=window_bs)

            dz_global = (z_merged["global_128d"] - z_w0["global_128d"]).astype(np.float32)
            dz_proj = (z_merged["proj_4x128d"] - z_w0["proj_4x128d"]).astype(np.float32)

            np.savez_compressed(
                out_npz,
                canon_lora_global_128d=z_canon["global_128d"],
                canon_lora_proj_4x128d=z_canon["proj_4x128d"],
                deltaw_global_128d=z_dw["global_128d"],
                deltaw_proj_4x128d=z_dw["proj_4x128d"],
                merged_global_128d=z_merged["global_128d"],
                merged_proj_4x128d=z_merged["proj_4x128d"],
                context_shift_global_128d=dz_global,
                context_shift_proj_4x128d=dz_proj,
                precision_mode=np.array(precision_mode),
            )
            record_manifest(
                artifact_dir,
                "extract_theta",
                item_key,
                {"elapsed_s": round(time.time() - t0, 2), "precision": precision_mode},
            )
            print(f"[extract_theta] {item_key} saved ({time.time() - t0:.1f}s)")


def main() -> None:
    from theta import WeightSpacePipeline

    parser = argparse.ArgumentParser(description="Extract GL(r)-invariant theta-3B representations")
    parser.add_argument("--artifact-dir", type=str, default=None)
    parser.add_argument("--cohort", choices=["qwen", "llama", "all"], default="all")
    args = parser.parse_args()

    artifact_dir = get_artifact_dir(args.artifact_dir)
    gate_path = artifact_dir / "gates" / "phase1_passed.json"
    if not gate_path.is_file():
        raise RuntimeError(f"Hard stop: missing {gate_path}. Run Phase 1 (`src.pilot_gate`) first.")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    precision_mode = str(gate["selected_context_shift_precision"])

    profile = load_active_profile(artifact_dir)
    window_bs = int(profile["profile"]["theta_window_batch_size"])
    theta_id = str(profile["resolved_models"]["theta"])
    lape_path = Path(profile["lape_cache_path"])
    lape_cache = torch.load(lape_path, map_location="cpu", weights_only=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = WeightSpacePipeline.from_pretrained(theta_id)
    configure_theta_precision(pipeline, precision_mode, device)

    cohorts = ["qwen", "llama"] if args.cohort == "all" else [args.cohort]
    for cohort in cohorts:
        extract_cohort_theta(
            cohort=cohort,
            artifact_dir=artifact_dir,
            pipeline=pipeline,
            lape_cache=lape_cache,
            precision_mode=precision_mode,
            window_bs=window_bs,
        )


if __name__ == "__main__":
    main()
