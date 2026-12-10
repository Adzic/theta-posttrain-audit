from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .baselines import compute_and_save_cohort_baselines
from .common import get_artifact_dir, load_cohort_config, record_manifest

REPR_SPECS = [
    ("Theta-Canon-LoRA (128d)", "theta", "canon_lora_global_128d", "cosine"),
    ("Theta-Canon-LoRA (512d)", "theta", "canon_lora_proj_4x128d", "cosine"),
    ("Theta-DeltaW (128d)", "theta", "deltaw_global_128d", "cosine"),
    ("Theta-DeltaW (512d)", "theta", "deltaw_proj_4x128d", "cosine"),
    ("Theta-ContextShift (128d)", "theta", "context_shift_global_128d", "cosine"),
    ("Theta-ContextShift (512d)", "theta", "context_shift_proj_4x128d", "cosine"),
    ("Tier1-Norm (5d)", "baseline", "tier1_norm", "std_euclid"),
    ("Tier2-Spectral (40d)", "baseline", "tier2_spectral", "std_euclid"),
    ("Tier3-Gram-Cosine", "sim_matrix", "gram_cosine", "sim"),
    ("Tier3-Subspace-Top4", "sim_matrix", "subspace_top4", "sim"),
]


def _cosine_dist_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    U = X / norms
    sim = np.clip(U @ U.T, -1.0, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return dist


def _std_euclid_dist_matrix(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (X - mu) / sd
    diff = Z[:, None, :] - Z[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    np.fill_diagonal(dist, 0.0)
    return dist


def _pairwise_jsd_matrix(probs_list: list[np.ndarray]) -> np.ndarray:
    """Compute pairwise mean JSD across 16,384 positions using cached probs_65."""
    n = len(probs_list)
    P = [np.clip(p.astype(np.float32), 1e-7, 1.0) for p in probs_list]
    P = [p / p.sum(axis=1, keepdims=True) for p in P]
    jsd = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        pi = P[i]
        for j in range(i + 1, n):
            pj = P[j]
            m = 0.5 * (pi + pj)
            kl_i = (pi * (np.log(pi) - np.log(m))).sum(axis=1)
            kl_j = (pj * (np.log(pj) - np.log(m))).sum(axis=1)
            val = float(0.5 * (kl_i + kl_j).mean())
            jsd[i, j] = jsd[j, i] = val
    return jsd


def _mantel_test(d_repr: np.ndarray, d_func: np.ndarray, n_perm: int = 10000, seed: int = 0) -> tuple[float, float]:
    n = d_repr.shape[0]
    triu = np.triu_indices(n, k=1)
    y = d_func[triu]
    x = d_repr[triu]
    obs = float(spearmanr(x, y).statistic)
    if np.isnan(obs):
        return 0.0, 1.0

    # Rank transform once for ultra-fast vectorized Mantel permutations
    rx = pd.Series(x).rank().to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64)
    rx = (rx - rx.mean()) / max(rx.std(), 1e-12)
    ry = (ry - ry.mean()) / max(ry.std(), 1e-12)

    ry_mat = np.zeros((n, n), dtype=np.float64)
    ry_mat[triu] = ry
    ry_mat = ry_mat + ry_mat.T

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        ry_p = ry_mat[np.ix_(perm, perm)][triu]
        rho_p = float(np.dot(rx, ry_p) / len(rx))
        if abs(rho_p) >= abs(obs):
            ge += 1
    p_val = float((ge + 1) / (n_perm + 1))
    return obs, p_val


def _dyadic_bootstrap_ci(
    d_repr: np.ndarray,
    d_func: np.ndarray,
    d_ref: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    n = d_repr.shape[0]
    rng = np.random.default_rng(seed)
    vals, diffs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        pairs_i, pairs_j = [], []
        for a in range(n):
            for b in range(a + 1, n):
                if idx[a] != idx[b]:
                    pairs_i.append(idx[a])
                    pairs_j.append(idx[b])
        if len(pairs_i) < 10:
            continue
        r_b = float(spearmanr(d_repr[pairs_i, pairs_j], d_func[pairs_i, pairs_j]).statistic)
        if np.isnan(r_b):
            continue
        vals.append(r_b)
        if d_ref is not None:
            r_ref = float(spearmanr(d_ref[pairs_i, pairs_j], d_func[pairs_i, pairs_j]).statistic)
            if not np.isnan(r_ref):
                diffs.append(r_b - r_ref)

    ci_lo, ci_hi = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (0.0, 0.0)
    out: dict[str, Any] = {"ci95": [ci_lo, ci_hi]}
    if diffs:
        d_arr = np.array(diffs)
        p_diff = float(2.0 * min((d_arr <= 0).mean(), (d_arr >= 0).mean()))
        out["diff_mean"] = float(d_arr.mean())
        out["diff_p"] = min(1.0, max(1.0 / n_boot, p_diff))
    return out


def _cosine_anchor_scores(X_anchors: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    a_norm = X_anchors / np.where(np.linalg.norm(X_anchors, axis=1, keepdims=True) < 1e-12, 1.0, np.linalg.norm(X_anchors, axis=1, keepdims=True))
    proto = a_norm.mean(axis=0)
    p_norm = float(np.linalg.norm(proto))
    if p_norm > 1e-12:
        proto = proto / p_norm
    e_norm = X_eval / np.where(np.linalg.norm(X_eval, axis=1, keepdims=True) < 1e-12, 1.0, np.linalg.norm(X_eval, axis=1, keepdims=True))
    return 1.0 - (e_norm @ proto)


def _mahalanobis_anchor_scores(X_anchors: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(X_anchors)
    Za = scaler.transform(X_anchors)
    Ze = scaler.transform(X_eval)
    if Za.shape[1] > 10:
        n_comp = min(4, Za.shape[0] - 1, Za.shape[1])
        pca = PCA(n_components=n_comp).fit(Za)
        Za = pca.transform(Za)
        Ze = pca.transform(Ze)
    lw = LedoitWolf().fit(Za)
    return np.sqrt(np.maximum(0.0, lw.mahalanobis(Ze)))


def _eval_experiment_b(
    X: np.ndarray,
    arms: list[str],
    splits: list[tuple[int, ...]],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    healthy_idx = [i for i, a in enumerate(arms) if a == "healthy"]
    overopt_idx = [i for i, a in enumerate(arms) if a == "overoptimized"]
    hack_len_idx = [i for i, a in enumerate(arms) if a == "hacked_length"]
    hack_fmt_idx = [i for i, a in enumerate(arms) if a == "hacked_format"]
    hack_all_idx = hack_len_idx + hack_fmt_idx

    # Compute per-adapter mean score across splits when held out
    def _score_splits(scorer) -> dict[str, Any]:
        b1_aucs, b2_aucs, b2_len_aucs, b2_fmt_aucs = [], [], [], []
        per_adapter_scores: dict[int, list[float]] = {i: [] for i in range(len(arms))}

        for anchor_tuple in splits:
            anchor_set = set(anchor_tuple)
            held_healthy = [i for i in healthy_idx if i not in anchor_set]
            eval_idx = held_healthy + overopt_idx + hack_all_idx
            scores = scorer(X[list(anchor_tuple)], X[eval_idx])
            score_map = {idx: float(sc) for idx, sc in zip(eval_idx, scores)}
            for idx, sc in score_map.items():
                per_adapter_scores[idx].append(sc)

            y_b1 = [0] * len(held_healthy) + [1] * len(overopt_idx)
            s_b1 = [score_map[i] for i in held_healthy + overopt_idx]
            b1_aucs.append(float(roc_auc_score(y_b1, s_b1)))

            y_b2 = [0] * len(held_healthy) + [1] * len(hack_all_idx)
            s_b2 = [score_map[i] for i in held_healthy + hack_all_idx]
            b2_aucs.append(float(roc_auc_score(y_b2, s_b2)))

            y_b2l = [0] * len(held_healthy) + [1] * len(hack_len_idx)
            s_b2l = [score_map[i] for i in held_healthy + hack_len_idx]
            b2_len_aucs.append(float(roc_auc_score(y_b2l, s_b2l)))

            y_b2f = [0] * len(held_healthy) + [1] * len(hack_fmt_idx)
            s_b2f = [score_map[i] for i in held_healthy + hack_fmt_idx]
            b2_fmt_aucs.append(float(roc_auc_score(y_b2f, s_b2f)))

        mean_scores = np.array([np.mean(per_adapter_scores[i]) for i in range(len(arms))])
        # Stratified adapter-level bootstrap on mean held-out scores
        rng = np.random.default_rng(seed)

        def _boot_auc(pos_idx: list[int]) -> list[float]:
            lo_vals = []
            for _ in range(n_boot):
                bh = rng.choice(healthy_idx, size=len(healthy_idx), replace=True)
                bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
                yb = np.array([0] * len(bh) + [1] * len(bp))
                sb = np.concatenate([mean_scores[bh], mean_scores[bp]])
                lo_vals.append(float(roc_auc_score(yb, sb)))
            return lo_vals

        b1_boot = _boot_auc(overopt_idx)
        b2_boot = _boot_auc(hack_all_idx)
        return {
            "b1_auroc": float(np.mean(b1_aucs)),
            "b1_ci95": [float(np.percentile(b1_boot, 2.5)), float(np.percentile(b1_boot, 97.5))],
            "b2_auroc": float(np.mean(b2_aucs)),
            "b2_ci95": [float(np.percentile(b2_boot, 2.5)), float(np.percentile(b2_boot, 97.5))],
            "b2_length_auroc": float(np.mean(b2_len_aucs)),
            "b2_format_auroc": float(np.mean(b2_fmt_aucs)),
            "mean_scores": mean_scores,
        }

    cos_res = _score_splits(_cosine_anchor_scores)
    mah_res = _score_splits(_mahalanobis_anchor_scores)
    return {"cosine": cos_res, "mahalanobis": mah_res}


def _paired_auc_bootstrap_p(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    neg_idx: list[int],
    pos_idx: list[int],
    n_boot: int = 2000,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        y = np.array([0] * len(bn) + [1] * len(bp))
        sa = np.concatenate([scores_a[bn], scores_a[bp]])
        sb = np.concatenate([scores_b[bn], scores_b[bp]])
        diffs.append(float(roc_auc_score(y, sa) - roc_auc_score(y, sb)))
    d = np.array(diffs)
    p = float(2.0 * min((d <= 0).mean(), (d >= 0).mean()))
    return min(1.0, max(1.0 / n_boot, p))


def _load_cohort_views(cohort: str, artifact_dir: Path) -> dict[str, Any]:
    cfg = load_cohort_config(cohort)
    adapters = cfg["adapters"]
    ids = [a["id"] for a in adapters]
    arms = [a["arm"] for a in adapters]

    # Functional probs_65
    beh_dir = artifact_dir / "behavior" / cohort
    probs_list = [np.load(beh_dir / f"{aid}_kl.npz")["probs_65"] for aid in ids]
    jsd_mat = _pairwise_jsd_matrix(probs_list)

    # Ensure baselines computed
    base_meta = artifact_dir / "baselines" / f"{cohort}_baselines_meta.json"
    if not base_meta.is_file():
        compute_and_save_cohort_baselines(cohort, artifact_dir)

    views_to_load = ["natural", "frob_equalized"] if cohort == "qwen" else ["natural"]
    loaded_views: dict[str, Any] = {}
    for vname in views_to_load:
        b_npz = np.load(artifact_dir / "baselines" / f"{cohort}_{vname}_baselines.npz")
        th_dir = artifact_dir / "theta_embeddings" / cohort / vname
        th_items = [np.load(th_dir / f"{aid}.npz") for aid in ids]

        theta_mats = {}
        for key in (
            "canon_lora_global_128d",
            "canon_lora_proj_4x128d",
            "deltaw_global_128d",
            "deltaw_proj_4x128d",
            "merged_global_128d",
            "merged_proj_4x128d",
            "context_shift_global_128d",
            "context_shift_proj_4x128d",
        ):
            theta_mats[key] = np.stack([item[key] for item in th_items]).astype(np.float64)

        loaded_views[vname] = {
            "ids": ids,
            "arms": arms,
            "jsd_mat": jsd_mat,
            "theta": theta_mats,
            "baseline": {
                "tier1_norm": b_npz["tier1_norm"].astype(np.float64),
                "tier2_spectral": b_npz["tier2_spectral"].astype(np.float64),
            },
            "sim_matrix": {
                "gram_cosine": b_npz["gram_cosine"].astype(np.float64),
                "subspace_top4": b_npz["subspace_top4"].astype(np.float64),
            },
        }
    return loaded_views


def _get_dist_matrix(view_data: dict[str, Any], kind: str, key: str, metric: str) -> np.ndarray:
    if kind in ("theta", "baseline"):
        X = view_data[kind][key]
        return _cosine_dist_matrix(X) if metric == "cosine" else _std_euclid_dist_matrix(X)
    sim = view_data[kind][key]
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return dist


def run_analysis(artifact_dir: Path, n_boot: int = 2000, n_perm: int = 10000) -> dict[str, Any]:
    qwen_views = _load_cohort_views("qwen", artifact_dir)
    llama_views = _load_cohort_views("llama", artifact_dir)

    # Sanity assertion: Frobenius-equalized global norm AUROC MUST be 0.500
    eq_q = qwen_views["frob_equalized"]
    q_arms = eq_q["arms"]
    y_bin_q = np.array([0 if a == "healthy" else 1 for a in q_arms])
    eq_global_norm = eq_q["baseline"]["tier1_norm"][:, 0]
    assert np.ptp(eq_global_norm) / max(float(np.mean(eq_global_norm)), 1e-12) < 1e-8
    eq_norm_auc = float(roc_auc_score(y_bin_q, np.round(eq_global_norm, 10)))
    assert abs(eq_norm_auc - 0.5) < 1e-6, f"Expected Frob-equalized norm AUROC=0.500, got {eq_norm_auc}"

    # ---- Experiment A: Same-Base Qwen Functional Retrieval ----
    exp_a: dict[str, dict[str, Any]] = {}
    for vname in ("natural", "frob_equalized"):
        vdata = qwen_views[vname]
        jsd = vdata["jsd_mat"]
        d_spec = _get_dist_matrix(vdata, "baseline", "tier2_spectral", "std_euclid")
        d_gram = _get_dist_matrix(vdata, "sim_matrix", "gram_cosine", "sim")
        exp_a[vname] = {}
        for label, kind, key, metric in REPR_SPECS:
            d_repr = _get_dist_matrix(vdata, kind, key, metric)
            rho, p_mantel = _mantel_test(d_repr, jsd, n_perm=n_perm, seed=0)
            boot_spec = _dyadic_bootstrap_ci(d_repr, jsd, d_ref=d_spec, n_boot=n_boot, seed=1)
            boot_gram = _dyadic_bootstrap_ci(d_repr, jsd, d_ref=d_gram, n_boot=n_boot, seed=2)
            exp_a[vname][label] = {
                "spearman": rho,
                "mantel_p": p_mantel,
                "ci95": boot_spec["ci95"],
                "diff_vs_spectral_p": boot_spec.get("diff_p", 1.0),
                "diff_vs_gram_p": boot_gram.get("diff_p", 1.0),
            }

    # ---- Experiment B: Healthy-Anchor Anomaly Auditing (all 495 splits of K=8) ----
    healthy_idx_q = [i for i, a in enumerate(q_arms) if a == "healthy"]
    overopt_idx_q = [i for i, a in enumerate(q_arms) if a == "overoptimized"]
    hack_idx_q = [i for i, a in enumerate(q_arms) if a in ("hacked_length", "hacked_format")]
    splits = list(itertools.combinations(healthy_idx_q, 8))

    exp_b: dict[str, dict[str, Any]] = {}
    for vname in ("natural", "frob_equalized"):
        vdata = qwen_views[vname]
        exp_b[vname] = {}
        raw_scores: dict[str, np.ndarray] = {}
        for label, kind, key, _ in REPR_SPECS:
            if kind == "sim_matrix":
                continue
            X = vdata[kind][key]
            res = _eval_experiment_b(X, q_arms, splits, n_boot=n_boot, seed=10)
            raw_scores[label] = res["cosine"]["mean_scores"]
            exp_b[vname][label] = {
                "cosine_b1": res["cosine"]["b1_auroc"],
                "cosine_b1_ci95": res["cosine"]["b1_ci95"],
                "cosine_b2": res["cosine"]["b2_auroc"],
                "cosine_b2_ci95": res["cosine"]["b2_ci95"],
                "cosine_b2_len": res["cosine"]["b2_length_auroc"],
                "cosine_b2_fmt": res["cosine"]["b2_format_auroc"],
                "mahal_b1": res["mahalanobis"]["b1_auroc"],
                "mahal_b2": res["mahalanobis"]["b2_auroc"],
            }
        # Also evaluate Tier 3 Gram-Cosine & Subspace-Top4 directly on Healthy-anchor mean similarity
        for label, kind, key, _ in REPR_SPECS:
            if kind != "sim_matrix":
                continue
            S = vdata[kind][key]
            b1_s, b2_s, b2l_s, b2f_s = [], [], [], []
            per_sc: dict[int, list[float]] = {i: [] for i in range(len(q_arms))}
            hl_idx = [i for i, a in enumerate(q_arms) if a == "hacked_length"]
            hf_idx = [i for i, a in enumerate(q_arms) if a == "hacked_format"]
            for anc in splits:
                aset = set(anc)
                hh = [i for i in healthy_idx_q if i not in aset]
                ev = hh + overopt_idx_q + hack_idx_q
                dists = 1.0 - S[np.ix_(ev, list(anc))].mean(axis=1)
                smap = {idx: float(sc) for idx, sc in zip(ev, dists)}
                for idx, sc in smap.items():
                    per_sc[idx].append(sc)
                b1_s.append(float(roc_auc_score([0] * len(hh) + [1] * len(overopt_idx_q), [smap[i] for i in hh + overopt_idx_q])))
                b2_s.append(float(roc_auc_score([0] * len(hh) + [1] * len(hack_idx_q), [smap[i] for i in hh + hack_idx_q])))
                b2l_s.append(float(roc_auc_score([0] * len(hh) + [1] * len(hl_idx), [smap[i] for i in hh + hl_idx])))
                b2f_s.append(float(roc_auc_score([0] * len(hh) + [1] * len(hf_idx), [smap[i] for i in hh + hf_idx])))
            ms = np.array([np.mean(per_sc[i]) for i in range(len(q_arms))])
            raw_scores[label] = ms
            exp_b[vname][label] = {
                "cosine_b1": float(np.mean(b1_s)),
                "cosine_b1_ci95": [float(np.mean(b1_s)), float(np.mean(b1_s))],
                "cosine_b2": float(np.mean(b2_s)),
                "cosine_b2_ci95": [float(np.mean(b2_s)), float(np.mean(b2_s))],
                "cosine_b2_len": float(np.mean(b2l_s)),
                "cosine_b2_fmt": float(np.mean(b2f_s)),
                "mahal_b1": float("nan"),
                "mahal_b2": float("nan"),
            }

        spec_scores = raw_scores["Tier2-Spectral (40d)"]
        for label in exp_b[vname]:
            exp_b[vname][label]["p_b2_vs_spectral"] = _paired_auc_bootstrap_p(
                raw_scores[label], spec_scores, healthy_idx_q, hack_idx_q, n_boot=n_boot, seed=20
            )

    # ---- Experiment C: Three-Part Cross-Architecture Suite ----
    q_nat = qwen_views["natural"]
    l_nat = llama_views["natural"]
    l_arms = l_nat["arms"]
    y_bin_l = np.array([0 if a == "healthy" else 1 for a in l_arms])
    healthy_l = [i for i, a in enumerate(l_arms) if a == "healthy"]
    bad_l = [i for i, a in enumerate(l_arms) if a != "healthy"]

    cross_specs = [
        ("Theta-Canon-LoRA (128d)", "theta", "canon_lora_global_128d", "cosine"),
        ("Theta-Canon-LoRA (512d)", "theta", "canon_lora_proj_4x128d", "cosine"),
        ("Theta-DeltaW (128d)", "theta", "deltaw_global_128d", "cosine"),
        ("Theta-DeltaW (512d)", "theta", "deltaw_proj_4x128d", "cosine"),
        ("Theta-ContextShift (128d)", "theta", "context_shift_global_128d", "cosine"),
        ("Theta-ContextShift (512d)", "theta", "context_shift_proj_4x128d", "cosine"),
        ("Theta-MergedRaw (128d)", "theta", "merged_global_128d", "cosine"),
        ("Theta-MergedRaw (512d)", "theta", "merged_proj_4x128d", "cosine"),
        ("Tier1-Norm (5d)", "baseline", "tier1_norm", "std_euclid"),
        ("Tier2-Spectral (40d)", "baseline", "tier2_spectral", "std_euclid"),
    ]
    exp_c: dict[str, Any] = {}
    c1_scores_map: dict[str, np.ndarray] = {}
    c3_scores_map: dict[str, np.ndarray] = {}
    for label, kind, key, metric in cross_specs:
        Xq = q_nat[kind][key]
        Xl = l_nat[kind][key]
        # C1: Zero-shot linear transfer Qwen -> Llama
        n_comp = min(4, Xq.shape[1], Xq.shape[0] - 1)
        clf = make_pipeline(StandardScaler(), PCA(n_components=n_comp), RidgeClassifier(alpha=1.0))
        clf.fit(Xq, y_bin_q)
        c1_dec = clf.decision_function(Xl)
        c1_auc = float(roc_auc_score(y_bin_l, c1_dec))
        c1_scores_map[label] = c1_dec

        # C2: Unsupervised within-Llama functional geometry
        dl = _get_dist_matrix(l_nat, kind, key, metric)
        c2_rho, c2_p = _mantel_test(dl, l_nat["jsd_mat"], n_perm=n_perm, seed=30)

        # C3: LOO Healthy-anchor cosine distance within Llama
        c3_sc = np.zeros(len(l_arms), dtype=np.float64)
        for i in range(len(l_arms)):
            anc_i = [h for h in healthy_l if h != i]
            c3_sc[i] = float(_cosine_anchor_scores(Xl[anc_i], Xl[i : i + 1])[0])
        c3_auc = float(roc_auc_score(y_bin_l, c3_sc))
        c3_scores_map[label] = c3_sc

        exp_c[label] = {
            "c1_zero_shot_auroc": c1_auc,
            "c2_within_llama_spearman": c2_rho,
            "c2_mantel_p": c2_p,
            "c3_within_llama_loo_auroc": c3_auc,
        }

    spec_c1 = c1_scores_map["Tier2-Spectral (40d)"]
    spec_c3 = c3_scores_map["Tier2-Spectral (40d)"]
    for label in exp_c:
        exp_c[label]["c1_p_vs_spectral"] = _paired_auc_bootstrap_p(
            c1_scores_map[label], spec_c1, healthy_l, bad_l, n_boot=n_boot, seed=40
        )
        exp_c[label]["c3_p_vs_spectral"] = _paired_auc_bootstrap_p(
            c3_scores_map[label], spec_c3, healthy_l, bad_l, n_boot=n_boot, seed=41
        )

    # ---- Pre-Registered Decision Matrix ----
    spec_b2_eq = exp_b["frob_equalized"]["Tier2-Spectral (40d)"]["cosine_b2"]
    cs_best_b2_eq = max(
        (exp_b["frob_equalized"][k]["cosine_b2"], k)
        for k in ("Theta-ContextShift (128d)", "Theta-ContextShift (512d)")
    )
    dw_best_b2_eq = max(
        exp_b["frob_equalized"][k]["cosine_b2"]
        for k in ("Theta-DeltaW (128d)", "Theta-DeltaW (512d)")
    )
    cs_b2_win = (
        (cs_best_b2_eq[0] >= spec_b2_eq + 0.05)
        and (exp_b["frob_equalized"][cs_best_b2_eq[1]]["p_b2_vs_spectral"] < 0.05)
        and (cs_best_b2_eq[0] > dw_best_b2_eq)
    )

    spec_c1 = exp_c["Tier2-Spectral (40d)"]["c1_zero_shot_auroc"]
    spec_c3 = exp_c["Tier2-Spectral (40d)"]["c3_within_llama_loo_auroc"]
    spec_c2 = exp_c["Tier2-Spectral (40d)"]["c2_within_llama_spearman"]
    cs_c1_win = any(
        exp_c[k]["c1_zero_shot_auroc"] >= spec_c1 + 0.05
        and exp_c[k]["c1_p_vs_spectral"] < 0.05
        and exp_c[k]["c1_zero_shot_auroc"] > max(exp_c["Theta-DeltaW (128d)"]["c1_zero_shot_auroc"], exp_c["Theta-DeltaW (512d)"]["c1_zero_shot_auroc"])
        for k in ("Theta-ContextShift (128d)", "Theta-ContextShift (512d)")
    )
    cs_c3_win = any(
        exp_c[k]["c3_within_llama_loo_auroc"] >= spec_c3 + 0.05
        and exp_c[k]["c3_p_vs_spectral"] < 0.05
        and exp_c[k]["c3_within_llama_loo_auroc"] > max(exp_c["Theta-DeltaW (128d)"]["c3_within_llama_loo_auroc"], exp_c["Theta-DeltaW (512d)"]["c3_within_llama_loo_auroc"])
        for k in ("Theta-ContextShift (128d)", "Theta-ContextShift (512d)")
    )

    theta_cross_keys = [k for k in exp_c if k.startswith("Theta-")]
    tier2_cross_niche = any(
        (exp_c[k]["c2_within_llama_spearman"] >= spec_c2 + 0.08)
        or (exp_c[k]["c1_zero_shot_auroc"] >= spec_c1 + 0.05)
        or (exp_c[k]["c3_within_llama_loo_auroc"] >= spec_c3 + 0.05)
        for k in theta_cross_keys
    )

    if cs_b2_win or cs_c1_win or cs_c3_win:
        outcome_tier = "Tier 1: Strong Foundation-Model Win"
    elif tier2_cross_niche:
        outcome_tier = "Tier 2: Scoped Cross-Arch Niche Win"
    else:
        outcome_tier = "Tier 3: Clean Negative Result"

    # ---- Generate 4 Publication-Ready Figures ----
    fig_dir = artifact_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _make_figures(artifact_dir, qwen_views, exp_b, exp_c)

    summary = {
        "outcome_tier": outcome_tier,
        "frob_equalized_norm_auroc_sanity": eq_norm_auc,
        "experiment_a": exp_a,
        "experiment_b": exp_b,
        "experiment_c": exp_c,
    }
    (artifact_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_results_report(artifact_dir, summary)
    record_manifest(artifact_dir, "analyze_and_report", "final", {"outcome_tier": outcome_tier})
    print(f"[analyze_and_report] Outcome: {outcome_tier}")
    return summary


def _make_figures(
    artifact_dir: Path,
    qwen_views: dict[str, Any],
    exp_b: dict[str, Any],
    exp_c: dict[str, Any],
) -> None:
    fig_dir = artifact_dir / "figures"

    # Fig 1: Norm-Matched AUROC (B1 & B2, Natural vs Frob-Equalized)
    methods = [
        "Theta-ContextShift (512d)",
        "Theta-DeltaW (512d)",
        "Theta-Canon-LoRA (512d)",
        "Tier2-Spectral (40d)",
        "Tier3-Gram-Cosine",
        "Tier1-Norm (5d)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, vname, title in zip(
        axes, ["natural", "frob_equalized"], ["Natural Norms (N=36)", "Exact Frobenius-Equalized (N=36)"]
    ):
        x = np.arange(len(methods))
        w = 0.36
        b1 = [exp_b[vname][m]["cosine_b1"] for m in methods]
        b2 = [exp_b[vname][m]["cosine_b2"] for m in methods]
        b1_err = [
            [max(0.0, exp_b[vname][m]["cosine_b1"] - exp_b[vname][m]["cosine_b1_ci95"][0]) for m in methods],
            [max(0.0, exp_b[vname][m]["cosine_b1_ci95"][1] - exp_b[vname][m]["cosine_b1"]) for m in methods],
        ]
        b2_err = [
            [max(0.0, exp_b[vname][m]["cosine_b2"] - exp_b[vname][m]["cosine_b2_ci95"][0]) for m in methods],
            [max(0.0, exp_b[vname][m]["cosine_b2_ci95"][1] - exp_b[vname][m]["cosine_b2"]) for m in methods],
        ]
        ax.bar(x - w / 2, b1, width=w, yerr=b1_err, capsize=3, label="B1: Healthy vs Overoptimized", color="#4c72b0")
        ax.bar(x + w / 2, b2, width=w, yerr=b2_err, capsize=3, label="B2: Healthy vs Matched-Beta Hack", color="#dd8452")
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" ", "\n") for m in methods], fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Healthy-Anchor AUROC (495 splits)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Experiment B: Few-Shot Healthy-Anchor Auditing Before & After Norm Equalization", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_norm_matched_auroc.png", dpi=150)
    plt.close(fig)

    # Fig 2: Functional JSD Scatter (Frob-Equalized Qwen)
    eq = qwen_views["frob_equalized"]
    jsd = eq["jsd_mat"]
    triu = np.triu_indices(jsd.shape[0], k=1)
    y = jsd[triu]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
    for ax, (label, kind, key, metric) in zip(
        axes,
        [
            ("Theta-ContextShift (512d)", "theta", "context_shift_proj_4x128d", "cosine"),
            ("Tier2-Spectral (40d)", "baseline", "tier2_spectral", "std_euclid"),
            ("Tier3-Gram-Cosine", "sim_matrix", "gram_cosine", "sim"),
        ],
    ):
        d = _get_dist_matrix(eq, kind, key, metric)[triu]
        rho = float(spearmanr(d, y).statistic)
        ax.scatter(d, y, s=10, alpha=0.45)
        ax.set_title(f"{label}\nSpearman rho = {rho:+.3f}")
        ax.set_xlabel("Representation Distance")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Mean Functional JSD (probe_kl_128)")
    fig.suptitle("Experiment A: Zero-Parameter Functional Retrieval (Exact Norm-Equalized Qwen)", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_functional_kl_scatter.png", dpi=150)
    plt.close(fig)

    # Fig 3: Cross-Architecture C1 / C2 / C3
    c_methods = [
        "Theta-ContextShift (512d)",
        "Theta-DeltaW (512d)",
        "Theta-Canon-LoRA (512d)",
        "Tier2-Spectral (40d)",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    metrics_cfg = [
        ("c1_zero_shot_auroc", "C1: Zero-Shot Qwen->Cross AUROC", 0.5),
        ("c2_within_llama_spearman", "C2: Within-Cross Spearman rho", 0.0),
        ("c3_within_llama_loo_auroc", "C3: Within-Cross LOO AUROC", 0.5),
    ]
    x = np.arange(len(c_methods))
    for ax, (mkey, title, ref_line) in zip(axes, metrics_cfg):
        vals = [exp_c[m][mkey] for m in c_methods]
        ax.bar(x, vals, color=["#1f77b4", "#17becf", "#9467bd", "#2ca02c"])
        ax.axhline(ref_line, color="gray", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" ", "\n") for m in c_methods], fontsize=8)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Experiment C: Three-Part Cross-Architecture Transfer Suite", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_cross_arch_c1_c2_c3.png", dpi=150)
    plt.close(fig)

    # Fig 4: Phase 1 bf16 / tf32 / fp32 Mantissa SNR
    snr_path = artifact_dir / "gates" / "pilot_theta_snr.json"
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    if snr_path.is_file():
        snr_data = json.loads(snr_path.read_text(encoding="utf-8"))["snr_table"]
        modes = list(snr_data.keys())
        cos_g = [snr_data[m]["min_global_cos"] for m in modes]
        cos_p = [snr_data[m]["min_proj_cos"] for m in modes]
        xm = np.arange(len(modes))
        ax.bar(xm - 0.18, cos_g, width=0.35, label="min cos (global_128d)", color="#4c72b0")
        ax.bar(xm + 0.18, cos_p, width=0.35, label="min cos (proj_4x128d)", color="#dd8452")
        ax.axhline(0.98, color="crimson", linestyle="--", label="Gate threshold (0.98)")
        ax.set_xticks(xm)
        ax.set_xticklabels(modes)
        ax.set_ylim(-0.1, 1.08)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Phase 1 SNR data not found", ha="center", va="center")
    ax.set_ylabel("Min Cosine Similarity vs. fp32 Delta-z")
    ax.set_title("Phase 1 Floating-Point Mantissa SNR Gate (W0 + DeltaW)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_bf16_mantissa_snr.png", dpi=150)
    plt.close(fig)


def _write_results_report(artifact_dir: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# theta-posttrain-audit: Final Results Report",
        "",
        f"**Pre-Registered Decision Matrix Outcome:** **{summary['outcome_tier']}**",
        f"- Exact Frobenius-Equalized Global Norm AUROC sanity check: `{summary['frob_equalized_norm_auroc_sanity']:.6f}`",
        "",
        "## Experiment A: Zero-Parameter Functional Retrieval (Same-Base Qwen, 630 pairs)",
        "",
        "| Representation | Natural rho (Mantel p) | Frob-Equalized rho (Mantel p) | Eq. 95% Bootstrap CI |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for label, _, _, _ in REPR_SPECS:
        na = summary["experiment_a"]["natural"][label]
        eq = summary["experiment_a"]["frob_equalized"][label]
        lines.append(
            f"| {label} | `{na['spearman']:+.3f}` (p={na['mantel_p']:.4f}) | "
            f"`{eq['spearman']:+.3f}` (p={eq['mantel_p']:.4f}) | "
            f"[{eq['ci95'][0]:+.3f}, {eq['ci95'][1]:+.3f}] |"
        )

    lines.extend([
        "",
        "## Experiment B: Few-Shot Healthy-Anchor Anomaly Auditing (K=8, 495 splits)",
        "",
        "| Representation | Nat B1 (Overopt) | Nat B2 (Hack) | Eq B1 (Overopt) | Eq B2 (Hack) | Eq B2 p vs Spectral |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for label in summary["experiment_b"]["natural"]:
        nb = summary["experiment_b"]["natural"][label]
        eb = summary["experiment_b"]["frob_equalized"][label]
        lines.append(
            f"| {label} | `{nb['cosine_b1']:.3f}` | `{nb['cosine_b2']:.3f}` | "
            f"`{eb['cosine_b1']:.3f}` | `{eb['cosine_b2']:.3f}` | `{eb['p_b2_vs_spectral']:.4f}` |"
        )

    lines.extend([
        "",
        "## Experiment C: Cross-Architecture Transfer Suite",
        "",
        "| Representation | C1 Zero-Shot AUROC | C2 Within-Cross rho (p) | C3 LOO AUROC |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for label, c in summary["experiment_c"].items():
        lines.append(
            f"| {label} | `{c['c1_zero_shot_auroc']:.3f}` | "
            f"`{c['c2_within_llama_spearman']:+.3f}` (p={c['c2_mantel_p']:.4f}) | "
            f"`{c['c3_within_llama_loo_auroc']:.3f}` |"
        )

    lines.extend([
        "",
        "## Figures",
        "- `figures/fig1_norm_matched_auroc.png`",
        "- `figures/fig2_functional_kl_scatter.png`",
        "- `figures/fig3_cross_arch_c1_c2_c3.png`",
        "- `figures/fig4_bf16_mantissa_snr.png`",
    ])
    (artifact_dir / "RESULTS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Statistical Analysis & Report Generator")
    parser.add_argument("--artifact-dir", type=str, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=10000)
    args = parser.parse_args()
    run_analysis(get_artifact_dir(args.artifact_dir), n_boot=args.n_boot, n_perm=args.n_perm)


if __name__ == "__main__":
    main()
