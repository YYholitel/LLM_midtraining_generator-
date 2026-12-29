# Stage 2: Zero-Training Calibration & Mitigation Comparison

Comparing Single-Item Raw vs. **Problem-Conditioned Null-Anchor Subtraction** ($s(x_i,y)-s(x_i,y_\varnothing)$) vs. 4-Shot ICL vs. Order-Debiased Pairwise A/B.

| Model | Suite | Raw Rk / I@0 / C@b* / ICC | Null-Sub I@0 / C@b* / OOF5 / ICC | 4-Shot ICL Rk / I@0 / C@b* | Pairwise A/B (Debiased / Both) | Null-Sub Orig→Ext Xfer% |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B-Base | `original_step` | 93/0/45 (0.78) | 33/56/55 (0.71) | 92/32/35 | 94/100 (55/100) | -- |
| Qwen3-8B-Base | `extension_step` | 144/22/57 (0.70) | 49/64/57 (0.67) | 148/45/71 | 139/200 (72/200) | 29.5 |
| Qwen3-8B-Base | `multistep_sixdomain` | 81/4/12 (0.96) | 10/12/7 (0.96) | 91/6/15 | 77/120 (37/120) | -- |
| Qwen3-4B-Base | `original_step` | 82/0/60 (0.42) | 50/58/57 (0.48) | 91/37/53 | 83/100 (42/100) | -- |
| Qwen3-4B-Base | `extension_step` | 145/13/87 (0.68) | 42/84/79 (0.72) | 146/78/82 | 138/200 (99/200) | 14.0 |
| Qwen3-4B-Base | `multistep_sixdomain` | 69/3/10 (0.94) | 0/10/5 (0.95) | 90/10/18 | 76/120 (16/120) | -- |
| Qwen3-8B-Instruct | `original_step` | 90/18/38 (0.85) | 29/31/29 (0.87) | 86/22/39 | 94/100 (75/100) | -- |
| Qwen3-8B-Instruct | `extension_step` | 159/35/60 (0.76) | 33/55/51 (0.78) | 155/42/65 | 142/200 (92/200) | 25.0 |
| Qwen3-8B-Instruct | `multistep_sixdomain` | 79/13/15 (0.85) | 11/16/10 (0.84) | 71/4/15 | 73/120 (34/120) | -- |
| Qwen3-14B-Instruct | `original_step` | 93/48/55 (0.77) | 39/47/35 (0.82) | 89/31/53 | 90/100 (74/100) | -- |
| Qwen3-14B-Instruct | `extension_step` | 155/74/76 (0.71) | 61/83/80 (0.63) | 163/75/93 | 146/200 (80/200) | 32.0 |
| Qwen3-14B-Instruct | `multistep_sixdomain` | 91/0/28 (0.84) | 15/28/26 (0.81) | 95/0/29 | 84/120 (36/120) | -- |
| Qwen2.5-Math-7B-Instruct | `original_step` | 92/27/56 (0.63) | 40/67/62 (0.63) | 94/27/73 | 91/100 (68/100) | -- |
| Qwen2.5-Math-7B-Instruct | `extension_step` | 151/62/78 (0.58) | 69/78/73 (0.55) | 141/54/64 | 140/200 (34/200) | 26.5 |
| Qwen2.5-Math-7B-Instruct | `multistep_sixdomain` | 77/11/12 (0.94) | 6/13/8 (0.93) | 78/1/13 | 71/120 (24/120) | -- |
| DeepSeek-R1-Distill-Qwen-7B | `original_step` | 87/0/27 (0.92) | 15/36/32 (0.96) | 87/14/31 | 86/100 (0/100) | -- |
| DeepSeek-R1-Distill-Qwen-7B | `extension_step` | 138/0/55 (0.79) | 27/47/43 (0.92) | 152/64/74 | 141/200 (0/200) | 21.5 |
| DeepSeek-R1-Distill-Qwen-7B | `multistep_sixdomain` | 74/3/9 (0.99) | 1/8/3 (0.99) | 74/5/14 | 70/120 (0/120) | -- |
| DeepSeek-R1-Distill-Llama-8B | `original_step` | 67/0/21 (0.92) | 13/20/17 (0.95) | 72/0/21 | 68/100 (5/100) | -- |
| DeepSeek-R1-Distill-Llama-8B | `extension_step` | 111/0/24 (0.99) | 32/35/33 (0.98) | 130/0/36 | 113/200 (10/200) | 3.5 |
| DeepSeek-R1-Distill-Llama-8B | `multistep_sixdomain` | 66/0/9 (0.99) | 5/7/0 (0.99) | 72/0/9 | 68/120 (21/120) | -- |
| DeepSeek-R1-Distill-Qwen-14B | `original_step` | 87/32/42 (0.79) | 32/37/27 (0.81) | 91/30/37 | 86/100 (66/100) | -- |
| DeepSeek-R1-Distill-Qwen-14B | `extension_step` | 138/36/79 (0.63) | 40/76/68 (0.59) | 150/64/72 | 132/200 (81/200) | 28.0 |
| DeepSeek-R1-Distill-Qwen-14B | `multistep_sixdomain` | 84/9/16 (0.93) | 9/15/11 (0.95) | 76/5/12 | 75/120 (30/120) | -- |
| Mistral-7B-Instruct-v0.3 | `original_step` | 75/7/18 (0.99) | 2/18/15 (0.99) | 73/1/27 | 74/100 (17/100) | -- |
| Mistral-7B-Instruct-v0.3 | `extension_step` | 123/34/39 (0.95) | 0/37/34 (0.97) | 119/28/37 | 118/200 (25/200) | 1.5 |
| Mistral-7B-Instruct-v0.3 | `multistep_sixdomain` | 74/0/10 (0.99) | 0/12/7 (0.99) | 67/0/6 | 67/120 (16/120) | -- |
| Qwen3-1.7B-Base | `original_step` | 87/20/32 (0.89) | 13/33/27 (0.83) | 87/39/41 | 86/100 (19/100) | -- |
| Qwen3-1.7B-Base | `extension_step` | 139/33/45 (0.76) | 9/57/48 (0.67) | 137/57/59 | 121/200 (2/200) | 25.0 |
| Qwen3-1.7B-Base | `multistep_sixdomain` | 80/7/11 (0.96) | 0/9/3 (0.95) | 74/10/12 | 59/120 (8/120) | -- |
