# Verifier v1.0 正式冻结报告

**2026-11-25（北京时间） · `verifier.frozen: true`**

60 条终值标签经人工确认，Layer 4 正式算分达到冻结门槛。冻结配置中的版本为 `verifier_v1.0`，对应 `menv_v2/verifier.py` 的 Git blob `00be435dbbd4fd09a0f13834e7ebef87f873fd7f`。

## 60 条人工门禁结果

| 指标 | 正式结果 | 冻结门槛 |
| --- | ---: | ---: |
| 有效标签 | 60 / 60（35 正、25 负） | 全部计入 |
| TP / FP / FN / TN | 35 / 1 / 0 / 24 | |
| Precision | 35 / 36 = **97.22%** | ≥95% · 通过 |
| FNR | 0 / 35 = **0.00%** | ≤5% · 通过 |

正式算分读取 44 道题的 60 条生成记录，覆盖 1024、2048 两档预算。预测值使用已保存的 `verification_record.is_outcome_correct`，参考值为确认后的 `human_is_correct`，跳过 0 条。复核证据见 [预核报告](human_audit_precheck.md)，正式标签见 [审计表](human_audit_sheet.jsonl)，唯一分歧见 [正式错例记录](bad_case_log.jsonl)。

`AUDIT_032` 是 `fallback_warn` 的已知边界。模型先列出正确候选 `x = 2`，代回时将 `√(28−24)` 错算为 `0`，随后否定该根并以无实数解收尾。回退抽取保存了中间候选，Verifier 判为 `EQUIV`。正式人工标签为 `false`，计入 1 个 FP。本次记录该边界，暂缓修改 Verifier 代码。

## Agent 1 终审

### Layer 3 过程误拦截

对 `B0_raw` 与 `B0_auto_cue` 各 3000 条现有作答中的全部 `PROCESS_FAIL` 逐条审阅，共 3 条。三条都存在可定位的过程矛盾，观察到的误杀为 **0/3**。

| Arm | `PROCESS_FAIL` | 人工确认误杀 | 过程证据 |
| --- | ---: | ---: | --- |
| `B0_raw` | 2 / 3000 | 0 / 3000 | `menv2_A_361_879d5145` 的微分遗漏系数 3。`menv2_A_653_49029cc5` 将 `du/dx` 的 `4x+4` 写为 `4x+2`。 |
| `B0_auto_cue` | 1 / 3000 | 0 / 3000 | `menv2_B_825_f1b1a0b3` 反写根式右侧的符号约束，随后保留了与其自述定义域矛盾的根。 |

### 跳步切片与 `NOT_FOUND`

| Arm | `<200 tokens` 或 `<2 公式行`，排除 `INFRA_FAIL` | 捕获该臂全部 `MATH_FAIL` | 有 `NOT_FOUND` 的放行作答中，正文达到 ≥250 tokens 且 ≥3 有效公式行 |
| --- | ---: | ---: | ---: |
| `B0_raw` | 17 / 2867（0.59%） | 2 / 1254（0.16%） | 681 / 699（97.42%） |
| `B0_auto_cue` | 5 / 2893（0.17%） | 0 / 891（0.00%） | 633 / 640（98.91%） |

两臂 `<2 公式行` 均为 0 条。极短或少公式的作答只覆盖本批次极少量数学错误。篇幅与公式行数无法验证某个关键步骤是否出现，也无法估计 Gate recall。`NOT_FOUND` 继续用于监测，部分原文可定位到正则漏识别或合法替代推导。完整原文、20 条分层预览与统计定义见 [Agent 1 终审](layer3_and_skip_verdict_3000.md)。

Agent 1 在 3000 题的独立诊断中还确认 2 条 Family C 的题设区间等价漏判。这两条位于上述 60 条门禁样本之外，涉及 Layer 2。门禁的 0% FNR 与 Layer 3 的 0/3 都限于各自复核范围。

## 冻结校验

- `python -m eval_pipeline.prepare_human_audit --score_audit eval_pipeline/outputs/human_audit_sheet.jsonl` 通过冻结门槛。
- `python configs/loader.py` 通过，并额外断言 `verifier.frozen` 解析为布尔值 `true`，两个门槛分别为 `0.95` 与 `0.05`。
- `python -m menv_v2.acceptance_test` 通过生成自洽 60/60 与对抗单测 23/23。
