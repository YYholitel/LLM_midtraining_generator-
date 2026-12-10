# Stage 2 防泄题复审与封版

2026-11-26（北京时间）。使用本地 CPU 检查修补版本 `652077229ae38de0344b59f362c562b49bee97f8` 的已保存产物。

| 复审项 | 结果 |
| --- | --- |
| Family B 原 `EMPTY` 的中性提示 | **PASS**。原先含实解存在性断言的 46 个题号与诊断记录一一对应。46 条都改为同一句中性核验，题面和冻结前缀逐字一致，其余 953 条与修补前一致。 |
| 实际输入追溯 | **PASS**。46 条全量提示与实际重跑输入包逐条一致。输入包 SHA-256 与推理清单一致，保存的 184 条候选覆盖每题 4 个采样，46 条选中记录与最终合并作答一致。 |
| 裸题面和永久隔离 | **PASS**。永久留出 241 条，训练候选 724 条。两套数据的 `prompt` 都与原题逐字相同，两套 `problem_id` 和 `template_hash` 的交集都为 0。通过 `--suite repaired` 加载全部留出题，提交给模型的文本由标准答题格式和原始 `prompt` 组成。 |
| Verifier 冻结 | **PASS**。配置加载通过，`verifier.version` 为 `verifier_v1.0`，`verifier.frozen` 为布尔值 `true`，判分器源码与正式冻结版本一致。 |

## Family B 实际入模原文

`menv2_B_021_b3547b6f` 对应 [全量提示第 580 行](../clean_all.jsonl#L580) 和 [重跑输入包第 1 行](prompts.jsonl#L1)。检查句要求验定义域并代回任何候选根，未断言实解存在性、数量或值。

```text
Problem:
Solve the equation for all real $x$:
$$\sqrt{3 x^{2} - 18 x + 19} = x - 3$$
State the domain constraint before squaring, eliminate extraneous roots, and put the solution set inside \boxed{...}.

Check: Recheck the domain and test any candidate roots in the original equation before concluding.

Solution:
Let's
```

复审依据见 [实际推理清单](manifest.json)、[46 条勘误记录](refresh.json)、[永久留出](../../reusable_repaired_eval_set.jsonl)、[训练候选](../../repaired_train_candidates.jsonl)及 [Verifier 冻结报告](../../verifier_v1_freeze_report.md)。
