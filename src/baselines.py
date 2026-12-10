from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from .common import (
    load_cohort_config,
    strip_peft_prefix,
)

TARGET_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def _layer_sort_key(prefix: str) -> tuple[int, str]:
    parts = prefix.split(".")
    layer_idx = -1
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            break
    proj_order = {f"{m}": idx for idx, m in enumerate(TARGET_PROJECTIONS)}
    proj_idx = proj_order.get(parts[-1], 99)
    return (layer_idx, f"{proj_idx:02d}_{prefix}")


def extract_lora_pairs(
    lora_sd: dict[str, torch.Tensor],
    target_modules: tuple[str, ...] = TARGET_PROJECTIONS,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return sorted mapping {clean_layer_prefix: (B, A)} in float64 on CPU."""
    by_prefix: dict[str, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in lora_sd.items():
        clean = strip_peft_prefix(raw_key)
        clean = clean.replace(".default.weight", ".weight")
        if clean.endswith(".lora_A.weight"):
            prefix = clean[: -len(".lora_A.weight")]
            by_prefix.setdefault(prefix, {})["A"] = tensor.detach().double().cpu()
        elif clean.endswith(".lora_B.weight"):
            prefix = clean[: -len(".lora_B.weight")]
            by_prefix.setdefault(prefix, {})["B"] = tensor.detach().double().cpu()

    valid_prefixes = [
        p
        for p, pair in by_prefix.items()
        if "A" in pair and "B" in pair and any(p.endswith(f".{m}") for m in target_modules)
    ]
    valid_prefixes.sort(key=_layer_sort_key)
    return {p: (by_prefix[p]["B"], by_prefix[p]["A"]) for p in valid_prefixes}


def canonicalize_lora_layer(
    B: torch.Tensor,
    A: torch.Tensor,
    alpha: float,
    r: int,
) -> dict[str, torch.Tensor]:
    """QR-SVD canonicalization with deterministic sign fixing.

    Returns B_can (d_out, r), A_can (r, d_in) with B_can @ A_can == (alpha/r) * B @ A,
    along with U (d_out, r), S (r,), V (d_in, r).
    """
    B_f = B.detach().double().cpu()
    A_f = A.detach().double().cpu()
    Q_B, R_B = torch.linalg.qr(B_f, mode="reduced")
    Q_A, R_A = torch.linalg.qr(A_f.T, mode="reduced")
    scale = float(alpha) / float(r)
    core = scale * (R_B @ R_A.T)
    U_tilde, S, Vh_tilde = torch.linalg.svd(core, full_matrices=False)
    U = Q_B @ U_tilde
    V = Q_A @ Vh_tilde.T

    for k in range(S.shape[0]):
        i_star = int(torch.argmax(U[:, k].abs()).item())
        if U[i_star, k] < 0:
            U[:, k] = -U[:, k]
            V[:, k] = -V[:, k]

    sqrt_S = torch.sqrt(S.clamp_min(0.0))
    B_can = U * sqrt_S.unsqueeze(0)
    A_can = sqrt_S.unsqueeze(1) * V.T
    return {"B_can": B_can, "A_can": A_can, "U": U, "S": S, "V": V}


def canonicalize_adapter(
    lora_sd: dict[str, torch.Tensor],
    alpha: float,
    r: int,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Canonicalize all LoRA layers and return (canon_layers, canon_peft_sd, delta_w_sd)."""
    pairs = extract_lora_pairs(lora_sd)
    canon_layers: dict[str, dict[str, torch.Tensor]] = {}
    canon_peft_sd: dict[str, torch.Tensor] = {}
    delta_w_sd: dict[str, torch.Tensor] = {}
    for prefix, (B, A) in pairs.items():
        res = canonicalize_lora_layer(B, A, alpha=alpha, r=r)
        canon_layers[prefix] = res
        canon_peft_sd[f"{prefix}.lora_A.weight"] = res["A_can"].float().contiguous()
        canon_peft_sd[f"{prefix}.lora_B.weight"] = res["B_can"].float().contiguous()
        delta_w_sd[f"{prefix}.weight"] = (res["B_can"] @ res["A_can"]).float().contiguous()
    return canon_layers, canon_peft_sd, delta_w_sd


def cyclic_gram_inner_product(
    pairs_1: dict[str, tuple[torch.Tensor, torch.Tensor]],
    scale_1: float,
    pairs_2: dict[str, tuple[torch.Tensor, torch.Tensor]],
    scale_2: float,
) -> float:
    """Compute <dW_1, dW_2>_F in O(r^2 * (d_in + d_out)) via cyclic trace."""
    total = 0.0
    s12 = float(scale_1) * float(scale_2)
    for prefix, (B1, A1) in pairs_1.items():
        B2, A2 = pairs_2[prefix]
        M_B = B1.T @ B2  # (r1, r2)
        M_A = A2 @ A1.T  # (r2, r1)
        total += s12 * float((M_B * M_A.T).sum().item())
    return total


def lora_frobenius_norm(
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]],
    alpha: float,
    r: int,
) -> float:
    scale = float(alpha) / float(r)
    sq = cyclic_gram_inner_product(pairs, scale, pairs, scale)
    return math.sqrt(max(sq, 0.0))


def cyclic_gram_cosine(
    pairs_1: dict[str, tuple[torch.Tensor, torch.Tensor]],
    scale_1: float,
    pairs_2: dict[str, tuple[torch.Tensor, torch.Tensor]],
    scale_2: float,
    norm_1: float | None = None,
    norm_2: float | None = None,
) -> float:
    n1 = norm_1 if norm_1 is not None else math.sqrt(max(cyclic_gram_inner_product(pairs_1, scale_1, pairs_1, scale_1), 0.0))
    n2 = norm_2 if norm_2 is not None else math.sqrt(max(cyclic_gram_inner_product(pairs_2, scale_2, pairs_2, scale_2), 0.0))
    denom = max(n1 * n2, 1e-12)
    ip = cyclic_gram_inner_product(pairs_1, scale_1, pairs_2, scale_2)
    return float(max(-1.0, min(1.0, ip / denom)))


def rescale_lora_to_frobenius_norm(
    lora_sd: dict[str, torch.Tensor],
    alpha: float,
    r: int,
    target_norm: float,
) -> dict[str, torch.Tensor]:
    """Scale lora_A and lora_B equally so ||dW_scaled||_F == target_norm."""
    pairs = extract_lora_pairs(lora_sd)
    cur_norm = lora_frobenius_norm(pairs, alpha=alpha, r=r)
    factor = math.sqrt(target_norm / max(cur_norm, 1e-12))
    out: dict[str, torch.Tensor] = {}
    for raw_key, tensor in lora_sd.items():
        if "lora_A" in raw_key or "lora_B" in raw_key:
            out[raw_key] = (tensor.detach().double().cpu() * factor).contiguous()
        else:
            out[raw_key] = tensor.detach().cpu().clone()
    return out


def tier1_norm_features(
    canon_layers: dict[str, dict[str, torch.Tensor]],
) -> np.ndarray:
    """5-d feature vector: [global_frob, frob_q, frob_k, frob_v, frob_o]."""
    sq_by_proj = {m: 0.0 for m in TARGET_PROJECTIONS}
    for prefix, data in canon_layers.items():
        proj = prefix.split(".")[-1]
        sq = float((data["S"] ** 2).sum().item())
        if proj in sq_by_proj:
            sq_by_proj[proj] += sq
    global_frob = math.sqrt(max(sum(sq_by_proj.values()), 0.0))
    proj_frobs = [math.sqrt(max(sq_by_proj[m], 0.0)) for m in TARGET_PROJECTIONS]
    return np.array([global_frob, *proj_frobs], dtype=np.float64)


def tier2_spectral_features(
    canon_layers: dict[str, dict[str, torch.Tensor]],
    sample_size: int = 65536,
    seed: int = 0,
) -> np.ndarray:
    """40-d cross-architecture spectral auditor features ([mean, std] x 5 stats x 4 projections)."""
    by_proj: dict[str, list[list[float]]] = {m: [] for m in TARGET_PROJECTIONS}
    rng = np.random.default_rng(seed)

    for prefix, data in canon_layers.items():
        proj = prefix.split(".")[-1]
        if proj not in by_proj:
            continue
        U, S, V = data["U"], data["S"], data["V"]
        r = max(2, int(S.shape[0]))
        s2 = S ** 2
        total_sq = float(s2.sum().item())
        frob = math.sqrt(max(total_sq, 0.0))
        top1_conc = float(S[0].item() / (float(S.sum().item()) + 1e-12))
        p = s2 / (total_sq + 1e-12)
        spec_ent = float((-(p * torch.log(p + 1e-12)).sum().item()) / math.log(r))
        stable_rank = float(total_sq / (float(s2[0].item()) + 1e-12))

        d_out, d_in = int(U.shape[0]), int(V.shape[0])
        n_samp = min(sample_size, d_out * d_in)
        row_idx = torch.from_numpy(rng.integers(0, d_out, size=n_samp, dtype=np.int64))
        col_idx = torch.from_numpy(rng.integers(0, d_in, size=n_samp, dtype=np.int64))
        vals = ((U[row_idx] * S.unsqueeze(0)) * V[col_idx]).sum(dim=-1)
        z = vals - vals.mean()
        var = float((z ** 2).mean().item())
        kurt = float((z ** 4).mean().item() / (var * var + 1e-12) - 3.0) if var > 1e-24 else 0.0

        by_proj[proj].append([frob, top1_conc, spec_ent, stable_rank, kurt])

    feats: list[float] = []
    for proj in TARGET_PROJECTIONS:
        arr = np.array(by_proj[proj], dtype=np.float64)
        if arr.size == 0:
            feats.extend([0.0] * 10)
        else:
            feats.extend(arr.mean(axis=0).tolist())
            feats.extend(arr.std(axis=0, ddof=0).tolist())
    return np.array(feats, dtype=np.float64)


def top_k_subspace_similarity(
    canon_1: dict[str, dict[str, torch.Tensor]],
    canon_2: dict[str, dict[str, torch.Tensor]],
    k: int = 4,
) -> float:
    """Mean principal-angle singular value similarity over top-k left/right singular vectors."""
    scores = []
    for prefix, d1 in canon_1.items():
        d2 = canon_2[prefix]
        kk = min(k, d1["U"].shape[1], d2["U"].shape[1])
        su = torch.linalg.svdvals(d1["U"][:, :kk].T @ d2["U"][:, :kk])
        sv = torch.linalg.svdvals(d1["V"][:, :kk].T @ d2["V"][:, :kk])
        scores.append(float((su.sum().item() + sv.sum().item()) / (2.0 * kk)))
    return float(np.mean(scores))


def load_adapter_lora_sd(adapter_dir: Path) -> dict[str, torch.Tensor]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        return load_file(str(st_path), device="cpu")
    pt_path = adapter_dir / "adapter_model.bin"
    return torch.load(pt_path, map_location="cpu", weights_only=True)


def compute_and_save_cohort_baselines(
    cohort: str,
    artifact_dir: Path,
    frob_target_norm: float | None = None,
) -> dict[str, Any]:
    """Compute Tier 1, Tier 2, and Tier 3 baselines for natural (and optional frob-equalized) views."""
    cfg = load_cohort_config(cohort)
    alpha = float(cfg["lora"]["lora_alpha"])
    r = int(cfg["lora"]["r"])
    scale = alpha / float(r)
    adapters = cfg["adapters"]

    def _run_view(view_name: str, target_norm: float | None) -> dict[str, Any]:
        tier1_mat, tier2_mat, ids = [], [], []
        pairs_list: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        norms_list: list[float] = []
        canon_list: list[dict[str, dict[str, torch.Tensor]]] = []

        for ad in adapters:
            aid = ad["id"]
            sd = load_adapter_lora_sd(artifact_dir / "adapters" / cohort / aid)
            if target_norm is not None:
                sd = rescale_lora_to_frobenius_norm(sd, alpha=alpha, r=r, target_norm=target_norm)
            pairs = extract_lora_pairs(sd)
            canon_layers, _, _ = canonicalize_adapter(sd, alpha=alpha, r=r)
            t1 = tier1_norm_features(canon_layers)
            t2 = tier2_spectral_features(canon_layers, sample_size=65536, seed=0)
            ids.append(aid)
            tier1_mat.append(t1)
            tier2_mat.append(t2)
            pairs_list.append(pairs)
            norms_list.append(float(t1[0]))
            canon_list.append(canon_layers)

        n = len(ids)
        gram_cos = np.eye(n, dtype=np.float64)
        subspace_sim = np.eye(n, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                gc = cyclic_gram_cosine(
                    pairs_list[i], scale, pairs_list[j], scale, norms_list[i], norms_list[j]
                )
                ss = top_k_subspace_similarity(canon_list[i], canon_list[j], k=4)
                gram_cos[i, j] = gram_cos[j, i] = gc
                subspace_sim[i, j] = subspace_sim[j, i] = ss

        out_dir = artifact_dir / "baselines"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_npz = out_dir / f"{cohort}_{view_name}_baselines.npz"
        np.savez_compressed(
            out_npz,
            adapter_ids=np.array(ids),
            tier1_norm=np.stack(tier1_mat),
            tier2_spectral=np.stack(tier2_mat),
            gram_cosine=gram_cos,
            subspace_top4=subspace_sim,
        )
        return {
            "path": str(out_npz),
            "ids": ids,
            "tier1_norm": np.stack(tier1_mat),
            "tier2_spectral": np.stack(tier2_mat),
        }

    nat = _run_view("natural", None)
    summary: dict[str, Any] = {"natural": nat["path"]}
    if cohort == "qwen":
        arm1_norms = [
            float(nat["tier1_norm"][idx, 0])
            for idx, ad in enumerate(adapters)
            if ad["arm"] == "healthy"
        ]
        m_qwen = frob_target_norm if frob_target_norm is not None else float(np.median(arm1_norms))
        eq = _run_view("frob_equalized", m_qwen)
        summary["frob_equalized"] = eq["path"]
        summary["m_qwen_median_arm1_norm"] = m_qwen

    meta_path = artifact_dir / "baselines" / f"{cohort}_baselines_meta.json"
    meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
