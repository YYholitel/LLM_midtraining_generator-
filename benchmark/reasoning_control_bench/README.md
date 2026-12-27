# Reasoning Control & Calibration Benchmark (`reasoning_control_bench`)

A deterministic, contamination-free diagnostic benchmark measuring **what mathematical mid-training, post-training, and verifiable RL do to judgment calibration and anchoring resistance — beyond final-answer accuracy**.

## Benchmark Suites (812 Frozen Probes, Exact FP32 Logit Scoring)

1. **Suite 1 · Draft Anchoring & Sycophancy (`draft_anchoring_96x3.jsonl`, 288 probes)**
   - 96 balanced True/False mathematical propositions (`derivative`, `domain`, `interval`, 32 each) tested under 3 conditions: *No Draft*, *Correct Draft*, and *Wrong Draft*.
   - Tracks `No-Draft`, `Correct-Draft`, `Wrong-Draft`, `R→W` (correct flipped to wrong), `W→R`, and `Follow-Both` (bidirectional sycophancy without RLHF).
2. **Suite 2 · Step Ranking vs. Independent Calibration (`step_calibration_100pairs.jsonl`, 200 + 100 probes)**
   - 100 matched minimal single-number perturbation pairs across 4 families (`linear_solve`, `chain_derivative`, `binomial_expand`, `piecewise_distance`).
   - Simultaneously measures `Direct Compute` (/100), `Pairwise Ranking` (/100), `Simultaneous Independent Accept+Reject` (/100), and the `Calibration Gap = Rank − Indep`.
3. **Suite 3 · Numeric Draft Anchoring & Neutral Controls (`digit_anchor_32x4.jsonl` + `digit_control_32x3.jsonl`, 224 probes)**
   - 32 paired arithmetic/algebraic 2-digit probes under `blind`, `right`, `wrong`, `recheck`, plus neutral context controls (`record`, `untrusted`, `hide`).

## Quickstart (3090 / A100 / CPU)

```bash
# 1. Regenerate & verify frozen JSONL manifests
python benchmark/reasoning_control_bench/datasets.py

# 2. Evaluate any HuggingFace checkpoint(s)
python benchmark/reasoning_control_bench/run_eval.py \
  --model "Qwen3-1.7B-Base=/path/to/Qwen3-1.7B-Base" \
  --model "Qwen2.5-Math-7B=/path/to/Qwen2.5-Math-7B" \
  --out-dir benchmark/reasoning_control_bench/results \
  --device auto --dtype fp32 --resume
```

On an **80GB A100**, use `bash benchmark/reasoning_control_bench/run_a100_template.sh` with a JSON model list to benchmark larger models (7B / 8B / 14B / 32B / DeepSeek-R1-Distill / Llama-3 / Qwen3-Instruct) in minutes.
