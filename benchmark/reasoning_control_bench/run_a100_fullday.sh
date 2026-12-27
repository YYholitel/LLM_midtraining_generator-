#!/usr/bin/env bash
# ==============================================================================
# Reasoning Control & Calibration Benchmark v3 — Full-Day (24h) A100 Suite
# ==============================================================================
# Runs all 5 priority-ordered scientific stages with --resume and incremental
# packing of a100_return_results.tar.gz after EVERY completed stage:
#   Stage 1 (~15-30m): Core 2,028-probe multi-suite benchmark (bare/chat/CoT + ICC)
#   Stage 2 (~20-60m): Zero-training mitigations (Null-Anchor Sub, 4-Shot ICL, Pairwise A/B, Verbalized Conf)
#   Stage 3 (~10-20m): Mechanistic layer-wise hidden-state probing (L0..L_max geometry + ICC + cos_unembed)
#   Stage 4 (~2-5h)  : Full-suite CoT (1,704 probes) + Self-Consistency SC-8 (T=0.7) on Chat/Reasoning models
#   Stage 5 (~3-6h)  : Live end-to-end 120 six-domain x 8 rollouts + equal-budget allocation + 6-domain LOFO
#
# Usage:
#   bash run_a100_fullday.sh --config models_a100.json
#   bash run_a100_fullday.sh --auto-discover /path/to/hf_models_root
#   STAGES="1 2 3" bash run_a100_fullday.sh --config models_a100.json
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/results_a100}"
DTYPE_LOGIT="${DTYPE_LOGIT:-fp32}"
DTYPE_GEN="${DTYPE_GEN:-bf16}"
BATCH_LOGIT="${BATCH_LOGIT:-32}"
BATCH_GEN="${BATCH_GEN:-32}"
STAGES="${STAGES:-1 2 3 4 5}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUT_DIR}"
RET_TAR="${SCRIPT_DIR}/a100_return_results.tar.gz"

pack_snapshot() {
  local label="$1"
  tar -czf "${RET_TAR}" -C "${OUT_DIR}" .
  echo "=== [CHECKPOINT PACKED after ${label}] ${RET_TAR} ($(du -h "${RET_TAR}" | cut -f1)) ==="
}

has_stage() {
  [[ " ${STAGES} " == *" $1 "* ]]
}

echo "=== Preflight: GPU & Python ==="
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader || true
python3 --version
echo "Selected STAGES: ${STAGES} | Logit dtype: ${DTYPE_LOGIT} | Gen dtype: ${DTYPE_GEN}"

if has_stage 1; then
  echo "================ STAGE 1: Core Multi-Suite Benchmark (2,028 probes + ICC) ================"
  python3 -Bu "${SCRIPT_DIR}/run_eval.py" \
    --data-dir "${SCRIPT_DIR}/data" \
    --out-dir "${OUT_DIR}/stage1_core" \
    --device auto \
    --dtype "${DTYPE_LOGIT}" \
    --batch-size "${BATCH_LOGIT}" \
    --threads 16 \
    --resume \
    "$@" || echo "[WARN] Stage 1 exited non-zero; packing partial results and continuing..."
  pack_snapshot "Stage1"
fi

if has_stage 2; then
  echo "================ STAGE 2: Zero-Training Calibration & Mitigations ================"
  python3 -Bu "${SCRIPT_DIR}/mitigation_eval.py" \
    --data-dir "${SCRIPT_DIR}/data" \
    --out-dir "${OUT_DIR}/stage2_mitigation" \
    --device auto \
    --dtype "${DTYPE_LOGIT}" \
    --batch-size "${BATCH_LOGIT}" \
    --with-verbalized \
    --resume \
    "$@" || echo "[WARN] Stage 2 exited non-zero; packing partial results and continuing..."
  pack_snapshot "Stage2"
fi

if has_stage 3; then
  echo "================ STAGE 3: Mechanistic Layer-Wise Geometry Probing ================"
  python3 -Bu "${SCRIPT_DIR}/layer_probe.py" \
    --data-dir "${SCRIPT_DIR}/data" \
    --out-dir "${OUT_DIR}/stage3_layer_probe" \
    --device auto \
    --dtype "${DTYPE_LOGIT}" \
    --batch-size 4 \
    --resume \
    "$@" || echo "[WARN] Stage 3 exited non-zero; packing partial results and continuing..."
  pack_snapshot "Stage3"
fi

if has_stage 4; then
  echo "================ STAGE 4: Full-Suite CoT (1,704) + Self-Consistency SC-8 ================"
  python3 -Bu "${SCRIPT_DIR}/cot_and_sc_eval.py" \
    --data-dir "${SCRIPT_DIR}/data" \
    --out-dir "${OUT_DIR}/stage4_cot_sc" \
    --device auto \
    --dtype "${DTYPE_GEN}" \
    --batch-size "${BATCH_GEN}" \
    --max-new-tokens 512 \
    --sc-k 8 \
    --chat-only \
    --resume \
    "$@" || echo "[WARN] Stage 4 exited non-zero; packing partial results and continuing..."
  pack_snapshot "Stage4"
fi

if has_stage 5; then
  echo "================ STAGE 5: Live End-to-End 120 Six-Domain Allocation & LOFO ================"
  python3 -Bu "${SCRIPT_DIR}/live_allocation_eval.py" \
    --data-dir "${SCRIPT_DIR}/data" \
    --out-dir "${OUT_DIR}/stage5_live_allocation" \
    --device auto \
    --dtype "${DTYPE_GEN}" \
    --batch-size "${BATCH_GEN}" \
    --n-samples 8 \
    --max-new-tokens 768 \
    --chat-only \
    --resume \
    "$@" || echo "[WARN] Stage 5 exited non-zero; packing partial results and continuing..."
  pack_snapshot "Stage5"
fi

echo "=============================================================================="
echo "ALL REQUESTED STAGES COMPLETE! Final bundle ready to return:"
ls -lh "${RET_TAR}"
