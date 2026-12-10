#!/usr/bin/env bash
# Run the cue stages on one currently idle GPU on lihy.
set -euo pipefail
root=/data/lihy/tmp/menv_v2_run1/skip_exp
python=/data/lihy/miniconda3/envs/ecg_r1/bin/python
stage=$1
cd "$root/code"
exec 9>"$root/gpu_run.lock"
flock -n 9
IFS=, read -r gpu uuid < <(
  nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$3+0 <= 64 && $4+0 == 0 && !seen++ {gsub(/ /, "", $2); print $1 "," $2}'
)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu"
export SKIP_EXP_GPU_UUID="$uuid"
export SKIP_EXP_GPU_INDEX="$gpu"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf 'stage=%s physical_gpu=%s gpu_uuid=%s\n' "$stage" "$gpu" "$uuid"
model="$root/checkpoints/Qwen3-1.7B-Base"
case "$stage" in
  calibration)
    exec "$python" -m eval_pipeline.select_cue_labelfree --model-path "$model" \
      --prompt-path "$root/inputs/l2_prompts_only.jsonl" --output-dir "$root"
    ;;
  paired)
    exec "$python" -m eval_pipeline.run_cue_paired_eval --model-path "$model" \
      --dataset-path "$root/inputs/l2_traps_seed2026.jsonl" --output-dir "$root"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
