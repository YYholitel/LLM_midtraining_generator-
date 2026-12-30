# Reasoning Control & Calibration Benchmark v4 (`reasoning_control_bench`)

**A100 offline handoff** — Start with [SSH_HANDOFF.md](SSH_HANDOFF.md) for the six-stage runner, including Stage 6 training and before/after evaluation. The core benchmark and historical baselines are described below.

The paired benchmark measures within-problem ordering and joint success on two separately presented candidates. Under i.i.d. continuous scores symmetric around zero the respective chance levels are 50% and 25%. A raw gap cannot identify an ability deficit.

## Interpreting the archived fields

The historical field **irreducible_drift** means only the residual Rank minus the best in-sample joint accuracy under one global scalar threshold on fixed scores. Conditional rules and learned readouts can change that residual. **global_polarity_bias** measures the in-sample gain over zero. **icc_drift_share** compares the variances of the pair midpoint and signed half-margin. It does not bound threshold transfer or identify a cause. See the [revised formulation](../../paper/sections/02_formulation.tex) and [paired controls](../../paper/tables/pair_controls.csv). Original scores and archived keys are preserved.

We additionally report **5-Fold OOF-CV** threshold calibration, **Exact Cross-Item AUROC**, and **Cross-Suite Threshold Transfer** ($b^*_{\text{orig}} \to \text{ext}$, $b^*_{\text{ext}} \to \text{orig}$, $b^*_{\text{orig}} \to \text{multistep}$).

## Bundled Frozen Suites (2,028 SHA-256 Verified Probes + L4 Replay)

| Suite File (`data/`) | Probes | Scope |
|---|---:|---|
| `original_draft_96x3.jsonl` | 288 | 96 propositions $\times$ `{none, True, False}` (3 families) |
| `extension_draft_192x3.jsonl` | 576 | 192 propositions $\times$ `{none, True, False}` (6 new families) |
| `original_step_100pairs.jsonl` | 200 (+100 direct) | 100 matched step pairs (4 families) |
| `extension_step_200pairs.jsonl` | 400 | 200 matched step pairs (8 new families) |
| `multistep_sixdomain_120pairs.jsonl` | 240 | 120 real multi-step competition derivation pairs (6 domains $\times$ 4 templates) |
| `digit_anchor_32x4.jsonl` + `digit_control_32x3.jsonl` | 224 | 32 numeric draft/recheck + 3 neutral control probes |
| `data/replay/{summary.json,transfer.json}` | L4 Replay | 7,584-candidate equal-budget allocation & 3,000-problem LOFO retry transfer |

## Protocols Supported (`--protocol`)

- `bare_logit`: Exact FP32 next-token logit on raw prompts (bit-exact `B0` parity verified).
- `chat_logit`: Native `apply_chat_template` (with `enable_thinking=False` when supported) + FP32 logit.
- `chat_cot`: Deterministic greedy CoT generation (`--cot-max-tokens 512`) with `<think>`-aware verdict extraction.
- `all`: Runs all 3 protocols sequentially without reloading weights.

## Quickstart (A100 / 3090 / CPU)

```bash
# 1. Verify frozen dataset SHA-256 integrity
python3 datasets.py

# 2. Run on A100 with explicit config or directory auto-discovery
bash run_a100.sh --config models_a100.json
# or:
bash run_a100.sh --auto-discover /path/to/hf_models_root

# 3. Print frozen L4 downstream replay summary (CPU, <1s)
python3 run_replay_summary.py
```

See [A100_HANDOFF_GUIDE.md](A100_HANDOFF_GUIDE.md) for the prioritized A100 model checklist and return bundle instructions.
