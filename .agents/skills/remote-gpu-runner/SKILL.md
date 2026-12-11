---
name: remote-gpu-runner
description: End-to-end runbook for external GPU runners executing base completion, high-quality backflow generation, 200M Mid-training (fixed & adaptive multi-stage rollback), downstream DAPO, 7-benchmark evaluation, and standardized handover for YYholitel/LLM_midtraining_generator-.
---

# Remote GPU Runner & Adaptive Multi-Stage Mid-Training Skill

## 1. Environment Bootstrap & Integrity Gate
1. Clone `https://github.com/YYholitel/LLM_midtraining_generator-` (`main`, commit `88894cf` or later) and record `git rev-parse HEAD`, `nvidia-smi`, `torch`, `transformers`, `vllm` versions.
2. Unpack the offline handoff bundle (`checkpoints/` + `data/`) provided separately by the project owner and verify integrity via `sha256sum -c SHA256SUMS.txt`.
3. Download `Qwen3-1.7B-Base` via `python scripts/download_models.py --models qwen3-1.7b-base` and verify with `python scripts/verify_models.py` (SHA-256 `6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841`).
4. Run pure-CPU preflight before GPU allocation:
   - `python tests/test_framework_upgrades.py`
   - `python -m unittest baseline_pipeline.test_baseline -v`
   - `python -m train_pipeline.run_midtrain --smoke_1step --arm Ours --budget dryrun`
   - `python -m rl_pipeline.run_dapo --smoke_1step`

## 2. Hard Invariants
- **Zero Contamination**: `reusable_repaired_eval_set.jsonl` (241 math), `rc_eval_holdout_500.jsonl` (500 cross-domain), `dev_states.json` (16 states), and quarantined items in `corpus_v1/outputs/backflow_audit_v1/quarantined_eval_items.json` are strictly read-only. Never ingest `numina:math` or `numina:synthetic_math` into external backflow.
- **Single-Variable Registry**: Register every run in `configs/experiment_registry.yaml` and `docs/experiment_ledger.md` with exact Git SHA, seed, dataset hash, and checkpoint hash.
- **Mask & Epoch Fidelity**: Enforce `intra_doc_attention_mask=true`, `mask_doc_start_tokens=true`, `mask_env_obs_spans=true`, `max_per_template <= 4`, and `effective_epochs` (`synthetic <= 2.0`, `replay <= 1.0`).
- **DAPO Sync Safety**: Never pass `--vllm_api_base` without `--vllm_weight_sync_mode=http_reload_ckpt`. Account for ALL generated tokens including filtered zero-variance groups.
- **Honest Rollback Accounting**: In adaptive multi-stage mid-training, log all discarded tokens/GPU-hours from rolled-back stages explicitly in `multistage_controller_log.jsonl` and `ledger.jsonl`.

## 3. Execution Playbooks

### Task 1: Base Completion (`B0 + DAPO` + 7-Benchmark Reference Eval)
```bash
torchrun --nproc_per_node=8 -m rl_pipeline.run_dapo \
  --arm B0 \
  --ckpt_path models/Qwen3-1.7B-Base \
  --rl_prompts_path "$HANDOFF_DIR/data/ordered_rl_prompts.jsonl" \
  --output_dir "$RUN_ROOT/dapo_B0" \
  --steps 300 \
  --rollout_token_budget 50000000 \
  --rollout_prompt_batch_size 4 \
  --eval_every 25 \
  --save_every 50 \
  --seed 42
```

### Task 2 & 3: High-Quality Backflow Generation & 200M Mid-Training
Follow `corpus_v1/configs/mix_backflow_v2.yaml` (20% reasoning backflow + 10% clean external backflow + 40% fresh verifiable synthesis + 30% general replay).
```bash
torchrun --nproc_per_node=8 -m train_pipeline.run_midtrain \
  --arm Ours \
  --budget 200M \
  --data_root "$MIDTRAIN_DATA_ROOT" \
  --model_path models/Qwen3-1.7B-Base \
  --output_ckpt_dir "$RUN_ROOT/midtrain_Ours_v2_200M" \
  --checkpoint_interval_tokens 50000000 \
  --seed 42
```

### Task 4: Adaptive Multi-Stage Rollback Mid-Training (`Ours-Adaptive-MultiStage`, 200M)
- Start Stage 1 (0 -> 50M) at `80% reasoning/backflow + 20% Replay`, peak `LR=2e-5`.
- At every 50M token checkpoint, automatically evaluate:
  1. Math probe (`math_holdout_241` + `MATH-500` clean subset)
  2. Cross-domain retention (`rc_eval_holdout_500`, especially `finite_automaton_execution`)
  3. General retention (`MMLU-Pro` + `TriviaQA` fast subset -> `Delta_gen` vs `B0/B1`)
- Trigger rollback if ANY holds:
  - `Delta_gen < -1.0%`
  - Automaton drop `>= 3.0 pp` vs previous passing checkpoint
  - Math probe drop `>= 2.0 pp` vs previous passing checkpoint
- On trigger: roll back weights to previous passing 50M checkpoint, increase Replay share (`20% -> 35% -> 50%`), halve stage peak LR (`2e-5 -> 1e-5 -> 5e-6`), and resume on fresh `--ordered_shards` without reusing consumed shards.

### Closed-Book 7-Benchmark Evaluation Protocol
Follow `configs/external_references.yaml` strictly:
- Prompt (Arm A): `Problem:\n{problem}\n\nSolution:\n`
- Stop strings: `["\n\nProblem:", "\nProblem:"]`
- Budget: `max_new_tokens=2048` (`Pass@1` greedy `T=0.0`; `Pass@16` `T=0.6, top_p=0.95`)
- Benchmarks: `MATH-500` (report both full 500 and `clean_scoring_eval_sets.json`), `GSM8K`, `AIME24`, `math_holdout_241`, `rc_eval_holdout_500`, `MMLU-Pro`, `TriviaQA`, plus 16 dev states (`--eval_dev_states_only`).

## 4. Deliverables Packaging
Write `$RUN_ROOT/deliverables/` with: `SUMMARY.md`, `multistage_controller_log.jsonl`, `curves/`, `eval_raw/`, `checkpoints/` + `SHA256SUMS`, and `ledger.jsonl`.
