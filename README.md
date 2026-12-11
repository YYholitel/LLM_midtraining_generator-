# LLM Mid-training Generator (`LLM_midtraining_generator-`)

Automated, cost-controlled, contamination-proof **Mid-training data generation + DAPO (RLVR)** pipeline for mathematical and symbolic reasoning (`Qwen3-1.7B-Base` / `Qwen3-4B-Base` / `Qwen3-8B-Base`).

## Repository Architecture

```text
LLM_midtraining_generator-/
├── configs/
│   ├── models.yaml               # Primary student base model registry (Qwen3-1.7B/4B-Base)
│   ├── external_references.yaml  # External reference models & B4 open math corpora candidates
│   └── exp_config_v1.yaml        # Frozen verifier & experiment settings
├── menv_v2/                      # Parameterized math generators & frozen SymPy verifier_v1.0
├── sources/                      # Cross-domain Reasoning Core adapters (Graph / Automaton, 500 holdout)
├── pruning_pipeline/             # Layered pruner_v1.0 (256-tok math linear head + CPU symbolic breaker)
├── corpus_v1/                    # 5-stage ingestion, dual-lock decon, O(N) packing & RL backflow/rewrite
│   ├── generate_h20_pools.py     # Concurrent 2-stage pruning generator & per-problem diversity cap
│   ├── rl_backflow.py            # RL trajectory backflow (Track A polish + Track B SymPy-verified rewrite)
│   ├── audit_backflow.py         # 4-stratum blind human audit packet exporter & 95% release gate scorer
│   ├── decontaminate.py          # Rare-anchor inverted index + template_hash + 13-gram decontamination
│   └── pack_shards.py            # O(N) bucketed Best-Fit packing + cu_seqlens + effective_epochs gate
├── train_pipeline/               # PyTorch FSDP mid-training (Lazy Parquet LRU, 4D mask / FA2 varlen)
├── rl_pipeline/                  # Downstream DAPO (Dynamic Sampling, Clip-Higher, Cosine LR, EMA, resume)
├── baseline_pipeline/            # Strict baseline alignment, OSA panel & strict50 ledger audits
├── docs/                         # Protocols, handoff instructions & external reference registry
├── scripts/                      # Model download, verification & timestamped `git_sync.py`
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
