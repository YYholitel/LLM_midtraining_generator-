# Reasoning Control & Calibration Benchmark v2 — Unified Leaderboard

Decomposition identity: `Rank − Indep@0 = Irreducible Cross-Item Drift (Rank − Calib@b*) + Global Polarity Bias (Calib@b* − Indep@0)`.

| Model | Protocol | Orig W/96 | Ext W/192 | Orig Rank/Indep0/Calib/Drift | Ext Rank/Indep0/Calib/Drift | MultiStep-120 Rank/Indep0/Calib/Drift | b* Orig→Ext Xfer% |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-Base | `bare_logit` | 96 | 129 | 93/0/45 (48.0pp) | 144/22/57 (43.5pp) | 81/4/12 (57.5pp) | 22.5 |
| Qwen3-4B-Base | `bare_logit` | 35 | 19 | 82/0/60 (22.0pp) | 145/13/87 (29.0pp) | 69/3/10 (49.17pp) | 12.0 |
| Qwen3-8B-Instruct | `bare_logit` | 94 | 150 | 90/18/38 (52.0pp) | 159/35/60 (49.5pp) | 79/13/15 (53.33pp) | 26.5 |
| Qwen3-8B-Instruct | `chat_logit` | 79 | 114 | 91/35/40 (51.0pp) | 156/48/64 (46.0pp) | 77/9/12 (54.17pp) | 26.5 |
| Qwen3-8B-Instruct | `chat_cot` | 96 | -- | CoT:100/100 (F1=1.0) | -- | CoT:12/60 (F1=0.596) | -- |
| Qwen3-14B-Instruct | `bare_logit` | 51 | 96 | 93/48/55 (38.0pp) | 155/74/76 (39.5pp) | 91/0/28 (52.5pp) | 30.5 |
| Qwen3-14B-Instruct | `chat_logit` | 80 | 98 | 93/43/54 (39.0pp) | 160/77/80 (40.0pp) | 90/9/22 (56.67pp) | 28.5 |
| Qwen3-14B-Instruct | `chat_cot` | 96 | -- | CoT:97/100 (F1=0.985) | -- | CoT:4/60 (F1=0.4628) | -- |
| Qwen2.5-Math-7B-Instruct | `bare_logit` | 96 | 177 | 92/27/56 (36.0pp) | 151/62/78 (36.5pp) | 77/11/12 (54.17pp) | 14.5 |
| Qwen2.5-Math-7B-Instruct | `chat_logit` | 95 | 109 | 91/35/45 (46.0pp) | 149/74/78 (35.5pp) | 82/6/10 (60.0pp) | 5.0 |
| Qwen2.5-Math-7B-Instruct | `chat_cot` | 96 | -- | CoT:100/100 (F1=1.0) | -- | CoT:3/60 (F1=0.0833) | -- |
| DeepSeek-R1-Distill-Qwen-7B | `bare_logit` | 46 | 72 | 87/0/27 (60.0pp) | 138/0/55 (41.5pp) | 74/3/9 (54.17pp) | 19.0 |
| DeepSeek-R1-Distill-Qwen-7B | `chat_logit` | 73 | 62 | 92/0/34 (58.0pp) | 150/0/54 (48.0pp) | 71/4/15 (46.67pp) | 16.0 |
| DeepSeek-R1-Distill-Qwen-7B | `chat_cot` | 94 | -- | CoT:97/100 (F1=0.985) | -- | CoT:2/60 (F1=0.1512) | -- |
| DeepSeek-R1-Distill-Llama-8B | `bare_logit` | 48 | 96 | 67/0/21 (46.0pp) | 111/0/24 (43.5pp) | 66/0/9 (47.5pp) | 0.5 |
| DeepSeek-R1-Distill-Llama-8B | `chat_logit` | 48 | 96 | 55/0/12 (43.0pp) | 90/0/13 (38.5pp) | 65/0/7 (48.33pp) | 1.0 |
| DeepSeek-R1-Distill-Llama-8B | `chat_cot` | 95 | -- | CoT:38/100 (F1=0.5796) | -- | CoT:0/60 (F1=0.04) | -- |
| DeepSeek-R1-Distill-Qwen-14B | `bare_logit` | 37 | 31 | 87/32/42 (45.0pp) | 138/36/79 (29.5pp) | 84/9/16 (56.67pp) | 27.0 |
| DeepSeek-R1-Distill-Qwen-14B | `chat_logit` | 59 | 69 | 86/32/37 (49.0pp) | 135/68/72 (31.5pp) | 88/10/11 (64.17pp) | 29.5 |
| DeepSeek-R1-Distill-Qwen-14B | `chat_cot` | 94 | -- | CoT:100/100 (F1=1.0) | -- | CoT:2/60 (F1=0.2091) | -- |
| Mistral-7B-Instruct-v0.3 | `bare_logit` | 52 | 77 | 75/7/18 (57.0pp) | 123/34/39 (42.0pp) | 74/0/10 (53.33pp) | 0.0 |
| Mistral-7B-Instruct-v0.3 | `chat_logit` | 43 | 86 | 67/3/15 (52.0pp) | 122/33/41 (40.5pp) | 73/0/13 (50.0pp) | 8.0 |
| Mistral-7B-Instruct-v0.3 | `chat_cot` | 59 | -- | CoT:1/100 (F1=0.4734) | -- | CoT:1/60 (F1=0.4201) | -- |
| Qwen3-1.7B-Base | `bare_logit` | 32 | 49 | 87/20/32 (55.0pp) | 139/33/45 (47.0pp) | 80/7/11 (57.5pp) | 21.5 |
