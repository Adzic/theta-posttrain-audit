# Autonomous Agent Project Specification & Execution Runbook
**Project Codename:** `theta-posttrain-audit`  
**Study Title:** *Can a Weight-Space Foundation Model Audit RLHF/DPO Failures? Benchmarking `theta-3B` Against Spectral and Subspace Baselines Under Matched-Norm and Cross-Architecture Shifts*  
**Target Environments:** Google Colab `A100-40GB` (~4.0 hrs total) or `L4-24GB` (~10.5 hrs total)

## Operating Directives
1. **Idempotency & Colab Disconnect Resilience:** Persist all checkpoints, precomputed logprobs, behavioral scores, and extracted embeddings to `ARTIFACT_DIR` (`/content/drive/MyDrive/theta_posttrain_audit` if Drive is mounted, else `./artifacts`). Every stage checks `manifest.jsonl` + output files and skips completed items.
2. **Strict Subprocess VRAM Isolation:** Never load `vLLM`, `Skywork-Reward-Llama-3.1-8B-v0.2`, and `weightspacelabs/theta-3B` in the same Python process. Every GPU stage runs as `python -m src.<stage>`.
3. **Hard Stop Gates:** Do not launch Phase 2 (48-adapter training) until Phase 0 (`src/env_check.py`) and Phase 1 (`src/pilot_gate.py`) pass all assertions and write `gates/phase1_passed.json`.
4. **No Silent Approximations:** All unit tests in `tests/test_math_invariants.py` must pass via `pytest` before GPU execution.

## Core Controls
- **Norm & Hyperparameter Confounder:** Matched-$\beta$ length-hacked (`Arm 3a`) and format-hacked (`Arm 3b`) adapters alongside low-$\beta$ overoptimization (`Arm 2`) and healthy DPO (`Arm 1`), plus an exact Frobenius-equalized view ($\|\widetilde{\Delta W}_i\|_F \equiv M_{\text{Qwen}}$).
- **$GL(r)$ Gauge Symmetry:** QR-SVD canonicalized factors (`Theta-Canon-LoRA`), effective update (`Theta-DeltaW`), and base-contextualized shift (`Theta-ContextShift`, summed in `fp32` and SNR-gated across `fp32`/`tf32`/`bf16`).
- **Baselines:** Tier 1 (`Norm-5d`), Tier 2 (`Spectral-40d`), Tier 3 (`Cyclic Gram-Cosine` & `Top-4 Subspace`).
- **Evaluation:** Experiment A (same-base functional JSD retrieval + Mantel $p$), Experiment B (few-shot $K=8$ Healthy-anchor AUROC on `B1`/`B2` Natural & Frobenius-Equalized), Experiment C (`C1` zero-shot Qwen→Cross-Arch transfer, `C2` within-Cross-Arch functional geometry, `C3` within-Cross-Arch LOO Healthy-anchor AUROC).
