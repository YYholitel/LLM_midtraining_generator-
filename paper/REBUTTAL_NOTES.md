# VeriDrift — ICML 2027 Rebuttal & Post-Submission Notes

Updated: 2026-12-31

## 1. Already Bulletproofed for Submission (`9685095`)
- **Same-baseline matched vs. cross-problem control**: $R_{\text{same}} = 64.75\%$ vs. $R_{\text{cross}} = 53.49\%$ ($-11.26$ pp, 5,000-resample paired bootstrap 95% CI $[+7.36, +14.89]$ pp, 17/17 positive, 13/17 CIs excluding 0).
- **Surface/domain/format confounders ruled out (Appendix A)**:
  - Positive drop across all 6 domains ($+5.23$ to $+24.13$ pp) and both integer ($+12.07$ pp, 17/17) and reduced-fraction ($+7.97$ pp, 13/17) answers.
  - 5-fold midpoint $\mu_i$ variance decomposition: prompt length explains only `6.6%` OOF $R^2$ (`+0.15 pp` on $R_{\text{cross}}$); domain `25.3%` (`+0.57 pp`); template `76.2%` (`+3.96 pp`), leaving a `7.26 pp` within-template residual gap.
- **Confound-free Null-Anchor intervention on $R_{\text{cross}}$ (Appendix B)**: $R_{\text{same}}$ is algebraically invariant; $r(\mu_i, a_i) \in [0.056, 0.291]$ and $R_{\text{cross}}$ changes by only $-0.07$ to $+0.24$ pp, proving midpoint drift comes primarily from the $(x_i, y)$ interaction rather than the problem stem alone.
- **Stage 3 Linear Probe transparency (Section 5.1 & Table 4)**:
  - Explicitly notes pair-grouped 5-fold CV has **zero sample/preprocessing leakage**, and fixed final-layer ($L$) Ridge matches Peak Layer on 8/10 models (eliminating post-selection layer optimism).
  - Explicitly discloses **template sharing across random pair-grouped folds** and highlights `Final-L Ridge (20.0–55.8%)` vs. `Final-L Diff-Dir u_L (5.0–10.8%)`, framing high Ridge accuracy as suppression of the seen-template midpoint nuisance subspace rather than an OOD causal readout claim.

---

## 2. Ready-to-Run Rebuttal Experiments (When GPU / API Access Is Available)

### Rebuttal Item A — Strict Zero-Template-Overlap Linear Probes & Causal Readout Transfer (15 min/model on 3090/A100)
- **Reviewer critique anticipated**: *"Your Stage 3 linear probe splits pairs randomly across 5 folds, so train and test share the 24 templates. Does a linear readout actually generalize to unseen templates/domains or causally fix cross-problem ordering?"*
- **Pre-built & unit-tested script**: `benchmark/reasoning_control_bench/run_gpu_supplement.py`
- **What it runs in one pass**:
  1. **24-fold LOTO** (Leave-One-Template-Out) & **6-fold LODO** (Leave-One-Domain-Out) on `MultiStep-120` (zero template overlap);
  2. **7-fold LOSO** (Leave-One-Subject-Out) on frozen `MATH-500-100`;
  3. Compares **Mass-Mean ($u$)** vs. **Dual-Ridge ($w$)** vs. **Midpoint-Whitened LDA** $w_{\text{mid}} = (\Sigma_{\text{mid}} + \lambda I)^{-1} u$ (exact Woodbury solver, unit-tested `max_err = 1.54e-12`);
  4. **Cross-suite zero-shot readout replacement**: fit strictly on `Original-100`, replace $W_{\text{yes}} - W_{\text{no}}$ zero-shot on `Extension-200`, `MultiStep-120`, and `MATH-500-100`;
  5. **Exact Direct Logit Attribution (DLA) + Live Forward-Hook Causal Ablation (zero backward!)**: decomposes exact log-odds $s_i = s_0 + \sum_\ell (c^{\text{attn}}_{\ell,i} + c^{\text{mlp}}_{\ell,i})$ into every layer's Attention/MLP margin contribution $\mathbb{E}[\delta_k]$ and additive midpoint variance share $\mathrm{Cov}(\mu_k, \mu)/\mathrm{Var}(\mu)$, followed by both out-of-fold linear ablation and live forward-pass hook clamping of Top-3 drift components.
- **Command**:
  ```bash
  python benchmark/reasoning_control_bench/run_gpu_supplement.py \
    --model /path/to/Qwen3-14B-Instruct \
    --dtype bfloat16 \
    --out outputs/rebuttal_gpu_supp/qwen3_14b.json
  ```

### Rebuttal Item B — External Public Real-Problem Cross-Check (`MATH-500-100`, Already Frozen!)
- **Reviewer critique anticipated**: *"MultiStep-120 comes from 24 parameterized templates; does the cross-problem ordering drop hold on real human-written math derivations?"*
- **Pre-built frozen dataset**: `benchmark/reasoning_control_bench/data/math500_external_100pairs.jsonl` (100 pairs / 200 probes across all 7 MATH subjects & Levels 1–4, SHA-256 `d1dd975d0a05d017...`).
- **Automatically scored** by `run_gpu_supplement.py` above (native logit $R_{\text{same}}$ vs. $R_{\text{cross}}$, $J(0)$, $C^*$, plus 7-fold LOSO probes).
- **Optional extension**: If requested during rebuttal, also add 100 pairs from `ProcessBench` and vanilla `Llama-3.1-8B-Instruct` (non-distilled) to broaden family coverage.

### Rebuttal Item C — Frontier Proprietary API Models (Zero GPU, Runs Locally)
- **Reviewer critique anticipated**: *"Evaluations only cover open-weight models up to 14B; do frontier models exhibit the same short-step vs. multi-step CoT / confidence gap?"*
- **Pre-built zero-dependency harness**: `benchmark/reasoning_control_bench/eval_frontier_api.py`
- **Command** (run locally on `MultiStep-120` and `MATH-500-100` with any OpenAI-compatible API key):
  ```bash
  python benchmark/reasoning_control_bench/eval_frontier_api.py \
    --base-url <API_BASE> --api-key <KEY> --model <MODEL_NAME>
  ```
