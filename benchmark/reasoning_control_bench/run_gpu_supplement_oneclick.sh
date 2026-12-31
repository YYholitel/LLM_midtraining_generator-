#!/usr/bin/env bash
set -euo pipefail

# VeriDrift One-Click GPU Supplement Runner (3090 / A100)
# Usage:
#   bash run_oneclick.sh /path/to/models_dir [out_dir] [dtype]
# Or with an existing models_a100.json manifest:
#   MODELS_JSON=/path/to/models_a100.json bash run_oneclick.sh "" [out_dir] [dtype]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${1:-}"
OUT_DIR="${2:-$SCRIPT_DIR/results_gpu_supplement}"
DTYPE="${3:-bfloat16}"
BATCH_SIZE="${BATCH_SIZE:-4}"

echo "============================================================"
echo " VeriDrift One-Click GPU Supplement (External MATH-500 +"
echo " Leak-Free LOTO/LODO/LOSO + Zero-Shot Readout Replacement)"
echo "============================================================"
nvidia-smi || true

echo "[1/3] Running offline self-test & SHA-256 data sanity check..."
python3 "$SCRIPT_DIR/run_gpu_supplement.py" --self-test --data-dir "$SCRIPT_DIR/data"

echo "[2/3] Running GPU supplement evaluation (dtype=$DTYPE, batch_size=$BATCH_SIZE)..."
if [[ -n "${MODELS_JSON:-}" ]]; then
  python3 "$SCRIPT_DIR/run_gpu_supplement.py" \
    --models-json "$MODELS_JSON" \
    --data-dir "$SCRIPT_DIR/data" \
    --out-dir "$OUT_DIR" \
    --dtype "$DTYPE" \
    --batch-size "$BATCH_SIZE" \
    --resume
elif [[ -n "$MODELS_DIR" ]]; then
  python3 "$SCRIPT_DIR/run_gpu_supplement.py" \
    --models-dir "$MODELS_DIR" \
    --data-dir "$SCRIPT_DIR/data" \
    --out-dir "$OUT_DIR" \
    --dtype "$DTYPE" \
    --batch-size "$BATCH_SIZE" \
    --resume
else
  echo "ERROR: Please pass /path/to/models_dir as \$1 or set MODELS_JSON=/path/to/models_a100.json"
  exit 1
fi

echo "[3/3] Packing return archive..."
RETURN_TAR="$SCRIPT_DIR/gpu_supplement_return.tar.gz"
tar -czf "$RETURN_TAR" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "============================================================"
echo " DONE! Please send back: $RETURN_TAR"
echo " Summary Markdown:       $OUT_DIR/summary_gpu_supplement.md"
echo "============================================================"
