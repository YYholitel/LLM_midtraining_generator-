# Reasoning Control & Calibration Benchmark v2 — Unified Leaderboard

Decomposition identity: `Rank − Indep@0 = Irreducible Cross-Item Drift (Rank − Calib@b*) + Global Polarity Bias (Calib@b* − Indep@0)`.

| Model | Protocol | Orig W/96 | Ext W/192 | Orig Rank/Indep0/Calib/Drift | Ext Rank/Indep0/Calib/Drift | MultiStep-120 Rank/Indep0/Calib/Drift | b* Orig→Ext Xfer% |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-Base (Before) | `bare_logit` | 96 | 129 | 93/0/45 (48.0pp) | 144/22/57 (43.5pp) | 81/4/12 (57.5pp) | 22.5 |
| Qwen3-8B-Base + BackflowV3 (After) | `bare_logit` | 85 | 103 | 95/22/40 (55.0pp) | 146/31/62 (42.0pp) | 90/7/13 (64.17pp) | 26.5 |
| Qwen3-4B-Base (Before) | `bare_logit` | 35 | 19 | 83/0/60 (23.0pp) | 147/13/87 (30.0pp) | 68/3/10 (48.33pp) | 12.0 |
| Qwen3-4B-Base + BackflowV3 (After) | `bare_logit` | 48 | 28 | 91/7/48 (43.0pp) | 147/78/81 (33.0pp) | 79/7/13 (55.0pp) | 5.0 |
