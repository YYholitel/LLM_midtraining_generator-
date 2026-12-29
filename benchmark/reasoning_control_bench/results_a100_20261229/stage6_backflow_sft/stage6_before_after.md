# Stage 6: Controlled Backflow-v3-Clean Training — Before vs. After

- **Qwen3-8B-Base__BackflowV3**: mode=`lora`, steps=`403`, loss `0.4549 → 0.2561`, supervised_tokens=`8,126,813`, time=`2949.7s`
- **Qwen3-4B-Base__BackflowV3**: mode=`full`, steps=`403`, loss `0.4727 → 0.2732`, supervised_tokens=`8,126,813`, time=`2267.0s`

## Core Benchmark (Stage 1)

# Reasoning Control & Calibration Benchmark v2 — Unified Leaderboard

Decomposition identity: `Rank − Indep@0 = Irreducible Cross-Item Drift (Rank − Calib@b*) + Global Polarity Bias (Calib@b* − Indep@0)`.

| Model | Protocol | Orig W/96 | Ext W/192 | Orig Rank/Indep0/Calib/Drift | Ext Rank/Indep0/Calib/Drift | MultiStep-120 Rank/Indep0/Calib/Drift | b* Orig→Ext Xfer% |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-Base (Before) | `bare_logit` | 96 | 129 | 93/0/45 (48.0pp) | 144/22/57 (43.5pp) | 81/4/12 (57.5pp) | 22.5 |
| Qwen3-8B-Base + BackflowV3 (After) | `bare_logit` | 85 | 103 | 95/22/40 (55.0pp) | 146/31/62 (42.0pp) | 90/7/13 (64.17pp) | 26.5 |
| Qwen3-4B-Base (Before) | `bare_logit` | 35 | 19 | 83/0/60 (23.0pp) | 147/13/87 (30.0pp) | 68/3/10 (48.33pp) | 12.0 |
| Qwen3-4B-Base + BackflowV3 (After) | `bare_logit` | 48 | 28 | 91/7/48 (43.0pp) | 147/78/81 (33.0pp) | 79/7/13 (55.0pp) | 5.0 |


## Zero-Training Mitigations (Stage 2)

# Stage 2: Zero-Training Calibration & Mitigation Comparison

Comparing Single-Item Raw vs. **Problem-Conditioned Null-Anchor Subtraction** ($s(x_i,y)-s(x_i,y_\varnothing)$) vs. 4-Shot ICL vs. Order-Debiased Pairwise A/B.

| Model | Suite | Raw Rk / I@0 / C@b* / ICC | Null-Sub I@0 / C@b* / OOF5 / ICC | 4-Shot ICL Rk / I@0 / C@b* | Pairwise A/B (Debiased / Both) | Null-Sub Orig→Ext Xfer% |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B-Base (Before) | `original_step` | 93/0/45 (0.78) | 33/56/55 (0.71) | 92/32/35 | 94/100 (55/100) | -- |
| Qwen3-8B-Base (Before) | `extension_step` | 144/22/57 (0.70) | 49/64/57 (0.67) | 148/45/71 | 139/200 (72/200) | 29.5 |
| Qwen3-8B-Base (Before) | `multistep_sixdomain` | 81/4/12 (0.96) | 10/12/7 (0.96) | 91/6/14 | 77/120 (37/120) | -- |
| Qwen3-8B-Base + BackflowV3 (After) | `original_step` | 95/22/40 (0.89) | 22/41/41 (0.92) | 95/29/47 | 93/100 (86/100) | -- |
| Qwen3-8B-Base + BackflowV3 (After) | `extension_step` | 146/31/62 (0.70) | 33/56/53 (0.73) | 149/73/82 | 138/200 (104/200) | 25.0 |
| Qwen3-8B-Base + BackflowV3 (After) | `multistep_sixdomain` | 90/7/13 (0.90) | 5/16/9 (0.87) | 91/7/12 | 80/120 (10/120) | -- |
| Qwen3-4B-Base (Before) | `original_step` | 83/0/60 (0.42) | 50/59/57 (0.48) | 91/37/53 | 83/100 (42/100) | -- |
| Qwen3-4B-Base (Before) | `extension_step` | 147/13/87 (0.68) | 41/84/79 (0.72) | 146/78/82 | 138/200 (99/200) | 13.5 |
| Qwen3-4B-Base (Before) | `multistep_sixdomain` | 68/3/10 (0.94) | 0/10/5 (0.95) | 91/10/18 | 76/120 (18/120) | -- |
| Qwen3-4B-Base + BackflowV3 (After) | `original_step` | 91/7/48 (0.78) | 59/61/59 (0.73) | 93/44/50 | 87/100 (58/100) | -- |
| Qwen3-4B-Base + BackflowV3 (After) | `extension_step` | 147/78/81 (0.69) | 37/81/70 (0.61) | 148/66/90 | 143/200 (103/200) | 14.5 |
| Qwen3-4B-Base + BackflowV3 (After) | `multistep_sixdomain` | 79/7/13 (0.88) | 1/16/11 (0.86) | 93/3/18 | 83/120 (30/120) | -- |


## Layer-Wise Probing (Stage 3)

# Stage 3: Mechanistic Layer-Wise Correctness vs. Cross-Item Drift Probing

| Model | Suite | Best Layer (Rank) | Peak Diff-Rank CV% | Peak Global-Indep CV% | Final Layer Diff-Rank% | Final Layer Global-Indep% | Final Layer ICC(mu) | Final Cos(Unembed) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-Base (Before) | `original_step` | L22/36 | 96.0% | 89.0% (L27) | 93.0% | 86.0% | 0.906 | +0.101 |
| Qwen3-8B-Base (Before) | `multistep_sixdomain` | L36/36 | 83.3% | 40.8% (L36) | 83.3% | 40.8% | 0.987 | +0.045 |
| Qwen3-8B-Base + BackflowV3 (After) | `original_step` | L20/36 | 96.0% | 89.0% (L23) | 93.0% | 87.0% | 0.931 | +0.083 |
| Qwen3-8B-Base + BackflowV3 (After) | `multistep_sixdomain` | L36/36 | 77.5% | 39.2% (L28) | 77.5% | 37.5% | 0.947 | +0.082 |
| Qwen3-4B-Base (Before) | `original_step` | L20/36 | 94.0% | 87.0% (L22) | 84.0% | 84.0% | 0.494 | +0.115 |
| Qwen3-4B-Base (Before) | `multistep_sixdomain` | L36/36 | 79.2% | 35.8% (L36) | 79.2% | 35.8% | 0.979 | +0.027 |
| Qwen3-4B-Base + BackflowV3 (After) | `original_step` | L20/36 | 94.0% | 85.0% (L23) | 91.0% | 85.0% | 0.746 | +0.112 |
| Qwen3-4B-Base + BackflowV3 (After) | `multistep_sixdomain` | L22/36 | 80.8% | 35.8% (L36) | 78.3% | 35.8% | 0.904 | +0.047 |
