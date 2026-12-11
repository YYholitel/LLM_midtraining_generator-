# LLM Mid-training Generator (`LLM_midtraining_generator-`)

Automated, cost-controlled, contamination-proof **Mid-training data generation + DAPO (RLVR)** pipeline for mathematical and symbolic reasoning (`Qwen3-1.7B-Base` / `Qwen3-4B-Base` / `Qwen3-8B-Base`).

## Repository Architecture

```text
LLM_midtraining_generator-/
├── configs/
│   ├── models.yaml               # Primary student base model registry (Qwen3-1.7B/4B-Base)
│   ├── external_references.yaml  # External reference models & B4 open math corpora candidates
│   ├── experiment_registry.yaml  # Immutable exp_id registry & strict single-variable control rules
│   └── exp_config_v1.yaml        # Frozen verifier & experiment settings
├── menv_v2/                      # Parameterized math generators & frozen SymPy verifier_v1.0
├── sources/                      # Cross-domain Reasoning Core adapters (Graph / Automaton, 500 holdout)
├── pruning_pipeline/             # Layered pruner_v1.0 (256-tok math linear head + CPU symbolic breaker)
├── corpus_v1/                    # 5-stage ingestion, dual-lock decon, O(N) packing & RL backflow/rewrite
│   ├── generate_h20_pools.py     # Concurrent 2-stage pruning generator & per-problem diversity cap
│   ├── rl_backflow.py            # RL trajectory backflow (Track A polish + Track B SymPy-verified rewrite)
│   ├── audit_backflow.py         # 4-stratum blind human audit packet exporter & 95% release gate scorer
│   ├── backflow_metrics.py       # Quantitative difficulty, Vendi/Gini/K-Means diversity & reasoning density engine
│   ├── strict_decon_audit.py     # 5-level benchmark decontamination + eval quarantine & clean scoring export
│   ├── run_backflow_curation_audit.py # End-to-end 20% Reasoning + 10% External backflow audit & 5-stage dedup
│   ├── generate_backflow_plots_and_human_audit.py # GPU NLL/entropy merge, 4 trajectory plots & 60-item human audit
│   ├── configs/mix_backflow_v2.yaml # Annotated 20% Reasoning + 10% External backflow + Replay mix specification
│   ├── outputs/backflow_audit_v1/ # Audited metrics JSON, eval quarantine manifests, 4 PNG plots & human_audit_v1.md
│   ├── decontaminate.py          # Rare-anchor inverted index + template_hash + 13-gram decontamination
│   └── pack_shards.py            # O(N) bucketed Best-Fit packing + cu_seqlens + effective_epochs gate
├── train_pipeline/               # PyTorch FSDP mid-training (Lazy Parquet LRU, 4D mask / FA2 varlen)
├── rl_pipeline/                  # Downstream DAPO (Dynamic Sampling, Clip-Higher, Cosine LR, EMA, resume)
├── baseline_pipeline/            # Strict baseline alignment, OSA panel & strict50 ledger audits
├── docs/                         # Protocols, backflow curation report, handoff & external reference registry
├── scripts/                      # Model download, GPU NLL/entropy scorer (`score_backflow_nll_entropy.py`) & `git_sync.py`
└── tests/                        # Automated CPU unit & integration test suites
```

## Quick Start

### 1. Models & Environment Verification

```bash
python scripts/download_models.py
python scripts/verify_models.py
```

### 2. Run Automated Test Suites (Pure CPU)

```bash
python -m unittest discover -s tests -v
python -m unittest baseline_pipeline/test_baseline.py -v
```

### 3. RL Backflow + Dual-Track Rewriting & Human Audit Gate

See [docs/rl_backflow_protocol.md](docs/rl_backflow_protocol.md) and [PROJECT_STATE.md](PROJECT_STATE.md) for the full pipeline, contamination defenses, baseline matrix, and external reference configuration ([docs/external_references.md](docs/external_references.md)).

### 4. 20% Reasoning Backflow + 10% External Backflow Audit (`backflow_audit_v1`)

- **Report & Repo Annotation**: [docs/backflow_curation_report.md](docs/backflow_curation_report.md)
- **Mix & Gate Config**: [corpus_v1/configs/mix_backflow_v2.yaml](corpus_v1/configs/mix_backflow_v2.yaml)
- **Strict 5-Level Decontamination & Eval Quarantine**: [quarantined_eval_items.json](corpus_v1/outputs/backflow_audit_v1/quarantined_eval_items.json) · [clean_scoring_eval_sets.json](corpus_v1/outputs/backflow_audit_v1/clean_scoring_eval_sets.json)
- **Quantitative Metrics, GPU NLL/Entropy & Trajectory Plots**: [backflow_metrics_summary.json](corpus_v1/outputs/backflow_audit_v1/backflow_metrics_summary.json) · [plots/](corpus_v1/outputs/backflow_audit_v1/plots/)
- **Stratified 60-Item Human Audit Packet**: [human_audit_v1.md](corpus_v1/outputs/backflow_audit_v1/human_audit_v1.md)
