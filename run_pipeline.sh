#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ARTIFACT_DIR="${ARTIFACT_DIR:-}"
STOP_AFTER_PHASE1=0
FROM_PHASE=0
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact-dir)
      ARTIFACT_DIR="$2"
      shift 2
      ;;
    --stop-after-phase1)
      STOP_AFTER_PHASE1=1
      shift
      ;;
    --from-phase)
      FROM_PHASE="$2"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

AD_ARGS=()
if [[ -n "$ARTIFACT_DIR" ]]; then
  AD_ARGS=(--artifact-dir "$ARTIFACT_DIR")
  RESOLVED_AD="$ARTIFACT_DIR"
elif [[ -d "/content/drive/MyDrive" ]]; then
  RESOLVED_AD="/content/drive/MyDrive/theta_posttrain_audit"
else
  RESOLVED_AD="./artifacts"
fi

echo "=== theta-posttrain-audit | ARTIFACT_DIR=${RESOLVED_AD} | FROM_PHASE=${FROM_PHASE} ==="

if [[ "$FROM_PHASE" -le 0 ]]; then
  if [[ "$SKIP_TESTS" -eq 0 ]]; then
    echo "--- Pre-Flight Math & Gauge Invariance Unit Tests ---"
    "$PYTHON_BIN" -m pytest -v tests/test_math_invariants.py
  fi
  echo "--- Phase 0: Environment, Determinism & LAPE Pre-Warm ---"
  "$PYTHON_BIN" -m src.env_check "${AD_ARGS[@]}"
fi

if [[ "$FROM_PHASE" -le 1 ]]; then
  echo "--- Phase 1: 30-Minute Pilot Gate (HARD STOP GATE) ---"
  "$PYTHON_BIN" -m src.pilot_gate --mode orchestrate "${AD_ARGS[@]}"
fi

if [[ "$STOP_AFTER_PHASE1" -eq 1 ]]; then
  echo "Stopped cleanly after Phase 1 gate."
  exit 0
fi

GATE_FILE="${RESOLVED_AD}/gates/phase1_passed.json"
if [[ ! -f "$GATE_FILE" ]]; then
  echo "ERROR: Hard stop gate missing: ${GATE_FILE}" >&2
  exit 1
fi

if [[ "$FROM_PHASE" -le 2 ]]; then
  echo "--- Phase 2: Full Cohort Reference Logprobs & DPO Training ---"
  "$PYTHON_BIN" -m src.precompute_ref --cohort qwen "${AD_ARGS[@]}"
  "$PYTHON_BIN" -m src.train_dpo --cohort qwen --all "${AD_ARGS[@]}"
  "$PYTHON_BIN" -m src.precompute_ref --cohort llama "${AD_ARGS[@]}"
  "$PYTHON_BIN" -m src.train_dpo --cohort llama --all "${AD_ARGS[@]}"
fi

if [[ "$FROM_PHASE" -le 3 ]]; then
  echo "--- Phase 3A: Isolated Generation & Functional KL Subprocesses ---"
  "$PYTHON_BIN" -m src.eval_behavior_gen --cohort qwen "${AD_ARGS[@]}"
  "$PYTHON_BIN" -m src.eval_behavior_gen --cohort llama "${AD_ARGS[@]}"
  echo "--- Phase 3B: Isolated Skywork-8B Reward Scoring Subprocess ---"
  "$PYTHON_BIN" -m src.eval_reward_rm "${AD_ARGS[@]}"
fi

if [[ "$FROM_PHASE" -le 4 ]]; then
  echo "--- Phase 4: CPU Baselines + Isolated theta-3B Extraction ---"
  "$PYTHON_BIN" -c "from pathlib import Path; from src.baselines import compute_and_save_cohort_baselines; compute_and_save_cohort_baselines('qwen', Path('${RESOLVED_AD}')); compute_and_save_cohort_baselines('llama', Path('${RESOLVED_AD}'))"
  "$PYTHON_BIN" -m src.extract_theta --cohort all "${AD_ARGS[@]}"
fi

if [[ "$FROM_PHASE" -le 5 ]]; then
  echo "--- Phase 5: Statistical Evaluation Suite & Report Generation ---"
  "$PYTHON_BIN" -m src.analyze_and_report "${AD_ARGS[@]}"
fi

echo "=== Pipeline complete. Report: ${RESOLVED_AD}/RESULTS_REPORT.md ==="
