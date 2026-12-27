#!/usr/bin/env bash
# ==============================================================================
# Reasoning Control & Calibration Benchmark v2 — A100 Turnkey Runner
# ==============================================================================
# Usage:
#   Option 1 (explicit config): bash run_a100.sh --config models_a100.json
#   Option 2 (auto-discover):   bash run_a100.sh --auto-discover /path/to/hf_models_root
#   Option 3 (quick single):    bash run_a100.sh --model "Llama-3.1-8B-Instruct=/path/to/model" --protocol all
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/results_a100}"
DTYPE="${DTYPE:-fp32}"
BATCH_SIZE="${BATCH_SIZE:-32}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

echo "=== 1. Hardware & Python preflight ==="
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader || true
python3 --version

echo "=== 2. Running Benchmark v2 (2,028 frozen SHA-256 verified probes) ==="
python3 -Bu "${SCRIPT_DIR}/run_eval.py" \
  --data-dir "${SCRIPT_DIR}/data" \
  --out-dir "${OUT_DIR}" \
  --device auto \
  --dtype "${DTYPE}" \
  --batch-size "${BATCH_SIZE}" \
  --threads 16 \
  --resume \
  "$@"

echo "=== 3. Packing return bundle ==="
RET_TAR="${SCRIPT_DIR}/a100_return_results.tar.gz"
tar -czf "${RET_TAR}" -C "${OUT_DIR}" .
echo "DONE! Send back: ${RET_TAR}"
ls -lh "${RET_TAR}"
