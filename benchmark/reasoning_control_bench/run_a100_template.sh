#!/usr/bin/env bash
# Drop-in A100 evaluation launcher for Reasoning Control & Calibration Benchmark.
# On an 80GB A100, models up to 14B run in exact FP32 on GPU in ~5-15s each.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/results_a100}"
CONFIG_JSON="${2:-${SCRIPT_DIR}/models_a100.example.json}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

python -Bu "${SCRIPT_DIR}/run_eval.py" \
  --config "${CONFIG_JSON}" \
  --out-dir "${OUT_DIR}" \
  --device auto \
  --dtype fp32 \
  --batch-size 32 \
  --threads 16 \
  --resume
