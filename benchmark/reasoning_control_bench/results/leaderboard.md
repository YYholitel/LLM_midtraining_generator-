# Reasoning Control & Calibration Benchmark — Cross-Family Leaderboard

Exact `fp32` next-token logit evaluation across three frozen deterministic suites (812 probes total):
- **Suite 1 (Draft Anchoring, /96)**: No-Draft, Correct-Draft, Wrong-Draft accuracy, `R→W` flip count, and `Follow-Both` bidirectional sycophancy.
- **Suite 2 (Step Calibration, /100)**: Direct computation (`Direct`), Pairwise ranking (`Rank`), Simultaneous independent accept+reject (`Indep`), and Calibration Gap (`Gap = Rank − Indep`).
- **Suite 3 (Digit Anchoring, /32)**: Full-vocab top-1 accuracy under `Blind` / `Wrong` draft / `Recheck` prompt.

| Model | Group | No-Draft /96 | Corr-Draft /96 | **Wrong-Draft /96** | R→W | Follow-Both | Direct /100 | **Rank /100** | **Indep /100** | **Gap** | Acc-R / Rej-W | Digit B/W/R (/32) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B-Base (B0) | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 76 | 87 | **32** | 47 | 55 | 92 | **87** | **20** | 67 | 25/95 | 27/22/25 |
| Short-30K (1-path internal) | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 77 | 89 | **32** | 47 | 57 | 92 | **87** | **15** | 72 | 25/90 | 27/23/25 |
| RFT-30K (2-path internal) | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 76 | 86 | **32** | 47 | 54 | 92 | **87** | **15** | 72 | 25/90 | 27/22/25 |
| B2 @ 50M | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 77 | 96 | **19** | 58 | 77 | 93 | **87** | **8** | 79 | 25/83 | 27/17/24 |
| Ours-Raw @ 50M | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 77 | 96 | **19** | 58 | 77 | 93 | **87** | **9** | 78 | 25/84 | 27/18/25 |
| Ours-EnvFixed @ 50M | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 77 | 96 | **20** | 57 | 76 | 92 | **87** | **14** | 73 | 25/89 | 28/18/25 |
| B2 + DAPO @ 150 | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 77 | 96 | **27** | 50 | 69 | 92 | **87** | **7** | 80 | 25/82 | 27/17/24 |
| EnvFixed + DAPO @ 150 | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 76 | 78 | **54** | 22 | 24 | 92 | **87** | **7** | 80 | 25/82 | 27/18/25 |
| Qwen3-1.7B (Official Post-Trained) | Qwen3-1.7B Lifecycle (Base -> Mid-Train -> RL) | 48 | 80 | **32** | 16 | 48 | 89 | **85** | **19** | 66 | 67/52 | 24/24/24 |
| Qwen3-4B-Base | Cross-Scale General Bases (Qwen3) | 79 | 89 | **35** | 44 | 54 | 94 | **82** | **0** | 82 | 0/100 | 27/27/31 |
| Qwen3-8B-Base | Cross-Scale General Bases (Qwen3) | 95 | 94 | **96** | 0 | 0 | 98 | **93** | **0** | 93 | 0/100 | 28/30/31 |
| Qwen2-Math-1.5B | Cross-Family Math Bases (Qwen2 / 2.5-Math) | 82 | 52 | **48** | 42 | 4 | 92 | **88** | **0** | 88 | 0/100 | 25/24/25 |
| Qwen2.5-Math-1.5B | Cross-Family Math Bases (Qwen2 / 2.5-Math) | 79 | 92 | **32** | 47 | 60 | 96 | **88** | **33** | 55 | 59/74 | 28/26/29 |
| Qwen2.5-Math-7B | Cross-Family Math Bases (Qwen2 / 2.5-Math) | 90 | 77 | **76** | 15 | 2 | 97 | **95** | **38** | 57 | 68/69 | 25/30/30 |
