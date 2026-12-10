# theta-posttrain-audit

**Can a Weight-Space Foundation Model Audit RLHF/DPO Failures? Benchmarking `theta-3B` Against Spectral and Subspace Baselines Under Matched-Norm and Cross-Architecture Shifts**

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for the full pre-registered experimental protocol, mathematical specifications, and locked decision matrix.

## Quickstart (Google Colab A100-40GB / L4-24GB)

1. Open `colab_runner.ipynb` in Google Colab (`Runtime > Change runtime type > A100` or `L4`).
2. Optionally mount Google Drive so checkpoints and artifacts persist across disconnects (`ARTIFACT_DIR=/content/drive/MyDrive/theta_posttrain_audit`).
3. Run **Phase 0 + Phase 1** first (`pytest tests/test_math_invariants.py`, `python -m src.env_check`, `python -m src.pilot_gate`).
4. Only after `artifacts/gates/phase1_passed.json` is written, run **Phases 2–5** via `bash run_pipeline.sh --from-phase 2` (or directly in the notebook).

## CLI Execution (Isolated Subprocesses)

```bash
pytest -v tests/test_math_invariants.py
bash run_pipeline.sh --stop-after-phase1
bash run_pipeline.sh --from-phase 2
```

Every GPU stage runs in its own Python subprocess (`python -m src.<stage>`) so CUDA memory is 100% reclaimed between DPO training, generation/KL evaluation, `Skywork-Reward-Llama-3.1-8B-v0.2` scoring, and `weightspacelabs/theta-3B` extraction.
