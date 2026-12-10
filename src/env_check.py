from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

from .common import (
    CONFIG_DIR,
    get_artifact_dir,
    get_hf_token,
    is_stage_complete,
    load_cohort_config,
    load_yaml,
    record_manifest,
    select_attention_weight_keys,
)

THETA_REPO_ID = "weightspacelabs/theta-3B"
RM_REPO_ID = "Skywork/Skywork-Reward-Llama-3.1-8B-v0.2"
LAPE_PRODUCER_ID = "Qwen/Qwen3-Embedding-8B"


def select_hardware_profile(vram_gb: float) -> tuple[str, dict[str, Any]]:
    profiles = load_yaml(CONFIG_DIR / "hardware_profiles.yaml")["profiles"]
    for name in ("T4-16GB", "L4-24GB", "A100-40GB"):
        if name in profiles and vram_gb < float(profiles[name]["max_vram_gb_exclusive"]):
            return name, profiles[name]
    return "A100-40GB", profiles["A100-40GB"]


def check_theta_determinism() -> dict[str, Any]:
    from theta import ThetaConfig, ThetaModel, WeightSpacePipeline
    from theta.model.autoencoder import ThetaAutoEncoder
    from theta.model.sampler import NormalGaussianSampler

    sig_encode = str(inspect.signature(WeightSpacePipeline.encode))
    sig_bencode = str(inspect.signature(ThetaAutoEncoder.batch_encode))
    sampler_src = inspect.getsource(NormalGaussianSampler.forward)

    cfg = ThetaConfig(d_model=128, num_layers=2)
    pipe = WeightSpacePipeline(
        model=ThetaModel(cfg).eval(),
        tokenizer_config={
            "tokenizer_class": "mixed",
            "tokensize": 256,
            "device": "cpu",
            "mode": "full_model",
            "padding": "zero",
            "concat_weight_bias": False,
            "weight_bias_names_only": False,
            "dtype": "float32",
            "positions": "row-col",
        },
        window_config={"window_size": 8, "pad_windows": True},
        signal_dims={"description": 512, "lape": 512},
        use_amp=False,
    )
    pipe.model.requires_grad_(False)
    pipe.model.eval()
    toy = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
    torch.manual_seed(0)
    lape = {k: torch.randn(512) for k, v in toy.state_dict().items() if v.is_floating_point()}
    z1 = torch.cat(pipe.encode(toy, lape=lape).latents, dim=0)
    z2 = torch.cat(pipe.encode(toy, lape=lape).latents, dim=0)
    max_abs_diff = float((z1 - z2).abs().max().item())
    assert max_abs_diff == 0.0, f"Theta encode not deterministic: max_abs_diff={max_abs_diff}"
    return {
        "encode_signature": sig_encode,
        "batch_encode_signature": sig_bencode,
        "sampler_deterministic_mean": "self.fc_mean" in sampler_src,
        "max_abs_diff_repeated_encode": max_abs_diff,
    }


def resolve_hf_models() -> dict[str, Any]:
    token = get_hf_token()
    api = HfApi(token=token)
    qwen_cfg = load_cohort_config("qwen")
    llama_cfg = load_cohort_config("llama")

    info_theta = api.model_info(THETA_REPO_ID)
    info_qwen = api.model_info(qwen_cfg["base_model"])
    info_rm = api.model_info(RM_REPO_ID)

    llama_primary = llama_cfg["base_model"]
    llama_fallback = llama_cfg["fallback_base_model"]
    llama_gated_fallback_used = False
    try:
        api.model_info(llama_primary, token=token)
        # Also verify actual config file download access for gated repo
        AutoConfig.from_pretrained(llama_primary, token=token)
        resolved_llama = llama_primary
    except Exception as exc:
        print(
            f"[env_check] Gated/inaccessible {llama_primary} ({type(exc).__name__}); "
            f"falling back to {llama_fallback}."
        )
        api.model_info(llama_fallback, token=token)
        resolved_llama = llama_fallback
        llama_gated_fallback_used = True

    return {
        "theta": info_theta.id,
        "qwen": info_qwen.id,
        "llama": resolved_llama,
        "llama_primary": llama_primary,
        "llama_fallback_used": llama_gated_fallback_used,
        "reward_model": info_rm.id,
    }


def _enumerate_required_lape_strings(
    qwen_id: str,
    llama_id: str,
    lora_r: int = 16,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> dict[str, tuple[int, ...]]:
    """Use meta-device model construction (0 bytes) to collect every exact tensor string+shape."""
    from theta.lape import layer_string

    token = get_hf_token()
    needed: dict[str, tuple[int, ...]] = {}

    for idx, model_id in enumerate([qwen_id, llama_id]):
        cfg = AutoConfig.from_pretrained(model_id, token=token)
        with torch.device("meta"):
            meta_model = AutoModelForCausalLM.from_config(cfg)
        sd = meta_model.state_dict()
        # Full-model keys needed for Qwen Check 3 in Phase 1
        if idx == 0:
            for k, v in sd.items():
                if v.is_floating_point() and v.numel():
                    needed[layer_string(k, tuple(v.shape))] = tuple(v.shape)
        # Attention-only + Canon-LoRA keys for both architectures
        attn_sd = select_attention_weight_keys(sd, target_modules=target_modules)
        for k, v in attn_sd.items():
            shape = tuple(v.shape)
            needed[layer_string(k, shape)] = shape
            d_out, d_in = shape
            prefix = k[: -len(".weight")]
            key_a = f"{prefix}.lora_A.weight"
            key_b = f"{prefix}.lora_B.weight"
            needed[layer_string(key_a, (lora_r, d_in))] = (lora_r, d_in)
            needed[layer_string(key_b, (d_out, lora_r))] = (d_out, lora_r)
        del meta_model
    return needed


def prewarm_lape_cache(
    artifact_dir: Path,
    qwen_id: str,
    llama_id: str,
    lora_r: int = 16,
) -> Path:
    cache_dir = artifact_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lape_path = cache_dir / "lape_vectors.pt"
    needed = _enumerate_required_lape_strings(qwen_id, llama_id, lora_r=lora_r)

    existing: dict[str, torch.Tensor] = {}
    if lape_path.is_file():
        existing = torch.load(lape_path, map_location="cpu", weights_only=False)

    missing = sorted(s for s in needed if s not in existing)
    if not missing:
        print(f"[env_check] LAPE cache already complete ({len(existing)} strings).")
        return lape_path

    # Check bundled Theta-3B LAPE store first before running Qwen3-Embedding-8B
    try:
        from huggingface_hub import hf_hub_download
        from theta.lape import LAPEStore

        idx_file = hf_hub_download(THETA_REPO_ID, "preprocessing/lape_index.json")
        hf_hub_download(THETA_REPO_ID, "preprocessing/lape.safetensors")
        store = LAPEStore(Path(idx_file).parent)
        found = store.lookup(missing)
        for s, vec in found.items():
            existing[s] = vec.float().cpu()
        missing = sorted(s for s in needed if s not in existing)
        print(f"[env_check] Resolved {len(found)} LAPE vectors from bundled store; {len(missing)} remaining.")
    except Exception as exc:
        print(f"[env_check] Bundled LAPE store skipped ({type(exc).__name__}: {exc}).")

    if missing:
        from theta.lape import LAYER_PROMPT

        print(f"[env_check] Computing {len(missing)} LAPE embeddings locally via {LAPE_PRODUCER_ID}...")
        use_cuda = torch.cuda.is_available()
        bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else torch.float32)
        tok = AutoTokenizer.from_pretrained(LAPE_PRODUCER_ID, padding_side="left")
        emb_model = AutoModel.from_pretrained(
            LAPE_PRODUCER_ID,
            torch_dtype=dtype,
            device_map="auto" if use_cuda else None,
        ).eval()
        dev = next(emb_model.parameters()).device
        vecs = []
        bs = 16 if use_cuda else 4
        with torch.no_grad():
            for start in range(0, len(missing), bs):
                texts = [LAYER_PROMPT + s for s in missing[start : start + bs]]
                batch = tok(texts, padding=True, truncation=True, return_tensors="pt")
                batch = {k: v.to(dev) for k, v in batch.items()}
                hidden = emb_model(**batch).last_hidden_state
                vecs.append(hidden[:, -1, :].float().cpu())
        all_vecs = torch.cat(vecs, dim=0)
        for i, s in enumerate(missing):
            existing[s] = all_vecs[i]
        del emb_model, tok, all_vecs, vecs
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    torch.save(existing, lape_path)
    print(f"[env_check] Saved {len(existing)} LAPE vectors to {lape_path}")
    return lape_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 environment & determinism check")
    parser.add_argument("--artifact-dir", type=str, default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--skip-lape", action="store_true")
    args = parser.parse_args()

    artifact_dir = get_artifact_dir(args.artifact_dir)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        bf16_ok = torch.cuda.is_bf16_supported()
    else:
        if not args.allow_cpu:
            raise RuntimeError("CUDA GPU required for Phase 0 (pass --allow-cpu for dry run).")
        gpu_name = "CPU"
        vram_gb = 0.0
        bf16_ok = False

    profile_name, profile_cfg = select_hardware_profile(vram_gb)
    theta_check = check_theta_determinism()
    models = resolve_hf_models()

    lape_path = None
    if not args.skip_lape:
        lape_path = str(prewarm_lape_cache(artifact_dir, models["qwen"], models["llama"]))

    payload = {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "bf16_supported": bf16_ok,
        "profile_name": profile_name,
        "profile": profile_cfg,
        "theta_check": theta_check,
        "resolved_models": {
            "theta": models["theta"],
            "qwen": models["qwen"],
            "llama": models["llama"],
            "llama_primary": models["llama_primary"],
            "llama_fallback_used": models["llama_fallback_used"],
            "reward_model": models["reward_model"],
        },
        "lape_cache_path": lape_path,
    }
    out_path = artifact_dir / "active_profile.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    record_manifest(artifact_dir, "phase0_env_check", "active_profile", {"profile": profile_name})
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
