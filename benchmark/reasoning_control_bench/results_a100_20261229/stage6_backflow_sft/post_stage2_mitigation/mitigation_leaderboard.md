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
