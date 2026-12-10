# L2 Taking-a-Cue 配对实验

模型 Qwen3-1.7B-Base，GPU 2，自动 Cue Let's。前缀和续写共同计入生成预算。

| 预算 | 实验臂 | N | EQUIV | STRONG | SOFT | EXTRA | PARTIAL | WRONG | INFRA | P50 | P90 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | B0_raw | 60 | 25 | 10 | 15 | 2 | 0 | 20 | 13 | 534.5 | 1024.0 |
| 1024 | B0_auto_cue | 60 | 36 | 21 | 15 | 0 | 0 | 10 | 14 | 578.5 | 1024.0 |
| 1024 | B0_structured_cue | 60 | 22 | 15 | 7 | 4 | 0 | 25 | 9 | 473.0 | 927.5 |
| 2048 | B0_raw | 60 | 30 | 12 | 17 | 2 | 0 | 23 | 5 | 530.5 | 1287.8 |
| 2048 | B0_auto_cue | 60 | 43 | 25 | 18 | 1 | 0 | 14 | 2 | 578.5 | 1197.9 |
| 2048 | B0_structured_cue | 60 | 26 | 16 | 10 | 3 | 0 | 25 | 6 | 486.0 | 963.0 |

## 双侧精确 McNemar

对 EQUIV，救回指原先非等价、干预后等价。对 avoid_EXTRA_or_WRONG，救回表示离开这两个错误档，也可能流向格式失败等其他档。

| 预算 | 对照臂 | 样本 | 指标 | 救回 | 退化 | p |
|---:|---|---|---|---:|---:|---:|
| 1024 | B0_raw | all_60 | EQUIV | 10 | 13 | 0.6776 |
| 1024 | B0_raw | all_60 | STRONG_ACCEPT | 9 | 4 | 0.2668 |
| 1024 | B0_raw | all_60 | avoid_EXTRA_or_WRONG | 12 | 19 | 0.281 |
| 1024 | B0_raw | holdout_45 | EQUIV | 7 | 10 | 0.6291 |
| 1024 | B0_raw | holdout_45 | STRONG_ACCEPT | 5 | 3 | 0.7266 |
| 1024 | B0_raw | holdout_45 | avoid_EXTRA_or_WRONG | 8 | 14 | 0.2863 |
| 1024 | B0_auto_cue | all_60 | EQUIV | 5 | 19 | 0.006611 |
| 1024 | B0_auto_cue | all_60 | STRONG_ACCEPT | 6 | 12 | 0.2379 |
| 1024 | B0_auto_cue | all_60 | avoid_EXTRA_or_WRONG | 4 | 23 | 0.0003107 |
| 1024 | B0_auto_cue | holdout_45 | EQUIV | 4 | 16 | 0.01182 |
| 1024 | B0_auto_cue | holdout_45 | STRONG_ACCEPT | 4 | 10 | 0.1796 |
| 1024 | B0_auto_cue | holdout_45 | avoid_EXTRA_or_WRONG | 3 | 17 | 0.002577 |
| 2048 | B0_raw | all_60 | EQUIV | 10 | 14 | 0.5413 |
| 2048 | B0_raw | all_60 | STRONG_ACCEPT | 9 | 5 | 0.424 |
| 2048 | B0_raw | all_60 | avoid_EXTRA_or_WRONG | 11 | 14 | 0.69 |
| 2048 | B0_raw | holdout_45 | EQUIV | 6 | 12 | 0.2379 |
| 2048 | B0_raw | holdout_45 | STRONG_ACCEPT | 5 | 4 | 1 |
| 2048 | B0_raw | holdout_45 | avoid_EXTRA_or_WRONG | 7 | 11 | 0.4807 |
| 2048 | B0_auto_cue | all_60 | EQUIV | 6 | 23 | 0.002316 |
| 2048 | B0_auto_cue | all_60 | STRONG_ACCEPT | 8 | 17 | 0.1078 |
| 2048 | B0_auto_cue | all_60 | avoid_EXTRA_or_WRONG | 6 | 19 | 0.01463 |
| 2048 | B0_auto_cue | holdout_45 | EQUIV | 5 | 19 | 0.006611 |
| 2048 | B0_auto_cue | holdout_45 | STRONG_ACCEPT | 7 | 15 | 0.1338 |
| 2048 | B0_auto_cue | holdout_45 | avoid_EXTRA_or_WRONG | 5 | 15 | 0.04139 |

主分析使用全部 60 题，另列未参与 Cue 校准的 45 题。p 值为未做多重比较校正的双侧值。同预算设计控制长度上限，各臂实际用量以表中观测为准。
