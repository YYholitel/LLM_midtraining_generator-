# Stage 4: Full-Suite CoT & Self-Consistency (SC-k) Calibration Leaderboard

| Model | CoT Orig W/96 | CoT Ext W/192 | CoT Orig I@0/100 | CoT Ext I@0/200 | CoT MS I@0/120 | SC-k Orig Rk/I@0.5/C@b*/Drift | SC-k MS Rk/I@0.5/C@b*/Drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-Instruct | 96 | 122 | 100 | 197 | 22 | 100/100/100 (0.0pp) | 47/20/25 (18.33pp) |
| Qwen3-14B-Instruct | 96 | 192 | 98 | 197 | 24 | 99/97/98 (1.0pp) | 53/17/32 (17.5pp) |
| Qwen2.5-Math-7B-Instruct | 95 | 180 | 100 | 188 | 15 | 100/100/100 (0.0pp) | 56/34/45 (9.17pp) |
| DeepSeek-R1-Distill-Qwen-7B | 92 | 188 | 97 | 196 | 12 | 100/99/100 (0.0pp) | 66/31/56 (8.33pp) |
| DeepSeek-R1-Distill-Llama-8B | 95 | 136 | 43 | 58 | 0 | 89/60/86 (3.0pp) | 38/4/37 (0.83pp) |
| DeepSeek-R1-Distill-Qwen-14B | 95 | 162 | 100 | 190 | 10 | 100/100/100 (0.0pp) | 74/38/61 (10.83pp) |
| Mistral-7B-Instruct-v0.3 | 59 | 68 | 1 | 31 | 7 | 24/2/17 (7.0pp) | 36/8/18 (15.0pp) |
