# 一轮诊断修复和复用评测

> 历史探索运行。此版 Family B 的 EMPTY 提示包含实根存在性信息。中性提示的可引用恢复率见 [修复漏斗 v2 勘误](repair_funnel_v2_report.md)。

使用 nccserv0 的物理 RTX 3090，GPU ID 为 **4, 5, 6**。推理用时 **256.13 秒**，全流程墙钟耗时 **711.12 秒**。
诊断生成 184.52 秒，修复作答的 CPU 重判 62.91 秒，留出基线重判 0.61 秒。
墙钟耗时包含一次 27.51 秒的 vLLM 启动失败。失败发生在生成前，恢复后每题只生成一次。

模型 Qwen3-1.7B-Base，budget=2048，seed=42，temperature=0.6，top_p=0.95，冻结前缀为 Let's。
修复推理只接收公开题面、模型原作答、固定诊断提示和前缀。Family B 的 EMPTY 按协议只提示存在实根。
修复作答在 nccserv0 的 CPU 上用只读 verifier_v1.0 重判，记录二元 accept 与离散 reject_tag。

## 一轮修复

| 题型 | 原拒绝 | 修复通过 | 恢复率 | 剩余拒绝 |
|---|---:|---:|---:|---:|
| 整体 | 999 | 10 | 1.00% | 989 |
| A | 575 | 1 | 0.17% | 574 |
| B | 243 | 3 | 1.23% | 240 |
| C | 181 | 6 | 3.31% | 175 |

### reject_tag 变化

| 题型 | reject_tag | 修复前 | 修复后 |
|---|---|---:|---:|
| 整体 | NONE | 0 | 10 |
| 整体 | PROCESS_FAIL | 1 | 1 |
| 整体 | MATH_FAIL | 891 | 867 |
| 整体 | INFRA_FAIL | 107 | 121 |
| A | NONE | 0 | 1 |
| A | PROCESS_FAIL | 0 | 0 |
| A | MATH_FAIL | 482 | 476 |
| A | INFRA_FAIL | 93 | 98 |
| B | NONE | 0 | 3 |
| B | PROCESS_FAIL | 1 | 1 |
| B | MATH_FAIL | 233 | 223 |
| B | INFRA_FAIL | 9 | 16 |
| C | NONE | 0 | 6 |
| C | PROCESS_FAIL | 0 | 0 |
| C | MATH_FAIL | 176 | 168 |
| C | INFRA_FAIL | 5 | 7 |

### 逐题错因转移

| 题型 | 原错因 | 原条数 | 恢复通过 | 其余错因去向 |
|---|---|---:|---:|---|
| 整体 | EMPTY | 46 | 0 | EMPTY=45, FORMAT_FAIL=1 |
| 整体 | EXTRA | 29 | 1 | EXTRA=27, FORMAT_FAIL=1 |
| 整体 | FORMAT_FAIL | 37 | 0 | FORMAT_FAIL=36, WRONG=1 |
| 整体 | PARTIAL | 38 | 2 | PARTIAL=35, TRUNCATED=1 |
| 整体 | PROCESS_FAIL | 1 | 0 | PROCESS_FAIL=1 |
| 整体 | TRUNCATED | 70 | 0 | FORMAT_FAIL=1, TRUNCATED=68, WRONG=1 |
| 整体 | WRONG | 778 | 7 | EMPTY=2, FORMAT_FAIL=3, PARTIAL=2, TRUNCATED=10, WRONG=754 |
| A | FORMAT_FAIL | 29 | 0 | FORMAT_FAIL=28, WRONG=1 |
| A | TRUNCATED | 64 | 0 | FORMAT_FAIL=1, TRUNCATED=63 |
| A | WRONG | 482 | 1 | FORMAT_FAIL=2, TRUNCATED=4, WRONG=475 |
| B | EMPTY | 46 | 0 | EMPTY=45, FORMAT_FAIL=1 |
| B | EXTRA | 29 | 1 | EXTRA=27, FORMAT_FAIL=1 |
| B | FORMAT_FAIL | 7 | 0 | FORMAT_FAIL=7 |
| B | PARTIAL | 38 | 2 | PARTIAL=35, TRUNCATED=1 |
| B | PROCESS_FAIL | 1 | 0 | PROCESS_FAIL=1 |
| B | TRUNCATED | 2 | 0 | TRUNCATED=2 |
| B | WRONG | 120 | 0 | EMPTY=2, FORMAT_FAIL=1, PARTIAL=2, TRUNCATED=3, WRONG=112 |
| C | FORMAT_FAIL | 1 | 0 | FORMAT_FAIL=1 |
| C | TRUNCATED | 4 | 0 | TRUNCATED=3, WRONG=1 |
| C | WRONG | 176 | 6 | TRUNCATED=3, WRONG=167 |

### 确定性诊断

| 诊断 | 条数 |
|---|---:|
| derivative_check_timeout | 32 |
| derivative_constant_mismatch | 238 |
| derivative_mismatch | 212 |
| format_check | 37 |
| process_check | 1 |
| recheck_empty_set | 46 |
| recheck_equation | 120 |
| recheck_extra_roots | 29 |
| recheck_missing_roots | 38 |
| recheck_sign | 176 |
| truncated | 70 |

## 双轨切分

按 Family 分层，按 template_hash 分组，seed=42。永久留出目标 25%，各 Family 内取最接近目标的分组。
训练候选仅落盘。两个文件的 template_hash 交集为 **0**。

| 题型 | 永久留出 | 训练候选 |
|---|---:|---:|
| A | 0 | 1 |
| B | 1 | 2 |
| C | 2 | 4 |
| 合计 | 3 | 7 |

永久留出 SHA-256 为 4b75fea611c79c045d07008b02722e8769da54cdad952e19b0726298fb0ba5d3。重复运行验证相同内容，拒绝覆盖不同内容。

## run_b0_eval.py --suite repaired 验证

离线重判已落盘的 B0_auto_cue 原作答。这些原作答生成时未接收诊断提示。留出题来自原始失败集合，回放通过率用于核对复用入口和来源一致性。

| Budget | N | accept | NONE | PROCESS_FAIL | MATH_FAIL | INFRA_FAIL | P50_tokens | P90_tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 3 | 0 (0.00%) | 0 | 0 | 3 | 0 | 544.00 | 837.60 |

逐条结果共 3 条，包含 accept、reject_tag 和生成 token 数。
