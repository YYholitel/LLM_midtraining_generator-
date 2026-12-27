# Benchmark & Dataset Card: Reasoning Control, Calibration & Allocation Suite

## 1. Motivation & Purpose

Most mathematical reasoning benchmarks (`MATH-500`, `AIME`, `OlympiadBench`, `HLE`) evaluate only **final-answer accuracy** on clean, empty-context prompts, while existing process-verification benchmarks (`ProcessBench`, `PRMBench`, `JudgeBench`) evaluate **static offline trajectories** in isolation. Neither answers a critical question for mid-training, post-training, and verifiable reinforcement learning (RL) pipelines:

> **When mathematical mid-training or verifiable RL raises a model's closed-book solving accuracy, does it actually improve the model's resistance to misleading drafts, independent step-level calibration, stateful action selection, and test-time compute efficiency?**

This suite integrates four deterministic, contamination-audited evaluation layers together with a clean multi-domain verifiable mid-training corpus so researchers can evaluate **Solving**, **Calibration**, **Control**, and **Compute Allocation** jointly across model families, parameter scales, and training stages.

---

## 2. Suite Architecture (Four Evaluation Layers + Corpus)

| Layer | Sub-Benchmark | Size | Scoring / Verifier | Primary Metrics |
|---|---|---:|---|---|
| **L0 · Core Solving** | Frozen Multi-Domain Closed-Book Panel (`MATH-500` + `241` project math + `500` graph/automaton) + Six-Domain Verifiable Panel (`probability`, `combinatorics`, `counting`, `optimization`, `sequences`, `number_theory`) | 1,241 + 600 items | Deterministic symbolic & discrete `verifier_v1.0` | Closed-book Arm A Acc, L4/L5 breakdown, truncation & tool-fence rates |
| **L1 · Anchoring Resistance** | `draft_anchoring_96x3.jsonl` (`derivative`, `domain`, `interval`; 50% True / 50% False × `{none, True, False}` drafts) + `digit_anchor_32x4.jsonl` / `digit_control_32x3.jsonl` | 288 + 224 probes | Exact FP32 next-token logit difference (`True` vs `False`; first-diverging digit) | `No-Draft`, `Correct-Draft`, `Wrong-Draft`, `R→W` flips, `Follow-Both` bidirectional sycophancy |
| **L2 · Ranking vs. Calibration** | `step_calibration_100pairs.jsonl` (100 matched minimal single-number perturbation pairs across 4 families) + `direct_compute_100.jsonl` | 200 + 100 probes | Exact FP32 logit logsumexp (`yes/Yes` vs `no/No`) & first-diff digit | `Direct Compute`, `Pairwise Rank`, `Independent Both (Accept-R & Reject-W)`, `Calibration Gap = Rank − Indep` |
| **L3 · Progress-Aware Control** | Operation Selection Assessment (`OSA`, paired early vs. completed problem states) + Six-Domain `480`-state action suite | 200 + 480 states | Deterministic state transition + 3-way option permutation check | Action accuracy, permutation stability, degeneracy check (`continue`/`repair`/`submit` distribution) |
| **L4 · Budget-Matched Allocation & Cross-Family Retry** | Frozen multi-sample candidate pool (`77` diag + `160` math × 8–16 samples) + `3,000`-item cross-family transfer pool | 7,584 traces + 3,000 items | CPU-reproducible 512-permutation × 2,000 paired bootstrap | Equal-budget accuracy (+25%/50%/75% extra tokens), net fixes vs. harm (`Fix/Harm`) under Leave-One-Family-Out shift |

### Companion Verifiable Mid-Training Corpus
- **101.6M-Token Six-Domain Verifiable Corpus**: `698,391` documents (`652,891` verified math trajectories across 6 domains / 24 parametric constructions + `45,500` general replay documents; `98.904%` packing utilization; `0` tool fences; `0` contamination hits against `1,361` protected evaluation items).
- **Strict-Aligned 50M & 30K Reference Splits**: Exact token-level and loss-target accounting separating problem count from token share.

---

## 3. Reproducibility, Contamination Control & Limitations

- **Determinism**: All L1/L2 probes are generated deterministically from fixed seeds (`seed=42`, `seed=1217`) with frozen SHA-256 checksums (`data/manifest_sha256.json`) and evaluated via deterministic `FP32` forward passes (`temperature=0`, no sampling variance).
- **A100 & Cross-Family Portability**: `run_eval.py` supports any HuggingFace `AutoModelForCausalLM` tokenizer (including 1-digit and multi-digit BPE tokenizers) and automatically scales from single 3090/CPU setups to 80GB A100 nodes via `run_a100_template.sh`.
- **Known Limitations**:
  1. L1/L2 probes use controlled next-token logit readouts rather than unconstrained free-form generation; they are designed as fast, low-variance mechanistic diagnostics paired with full closed-book generation in L0.
  2. The Six-Domain 600-item benchmark and 101.6M corpus derive from 24 parametric constructions; leave-one-template-out or external OOD panels (`MATH-500`, `OlympiadBench`, `HLE`, `MIT-BEE`) should always be reported alongside parametric holdouts.
  3. Pre-trained base models vs. chat-instruct models exhibit template sensitivity under bare continuation; bare vs. chat-template results must be reported in separate protocol groups.
