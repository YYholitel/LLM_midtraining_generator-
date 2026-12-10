# Verifier v1.0 人工门禁预核

**2026-11-25 · 待人工确认**

本次复核 `human_audit_sheet.jsonl` 与 `human_audit_preview.md` 中的 60 条生成记录，覆盖 44 道题和 1024 / 2048 两档预算。逐条复核终值并核对原文。积分用 SymPy 精确求导并与被积函数相减，表达式用符号化简，解集逐项精确比较并对有争议的根代入原式。对 LaTeX 解析有歧义的 17 条，按原文明确函数作用域和乘法后再交给 SymPy。

| 指标 | 预核结果 |
| --- | --- |
| 高置信一致 | 52 / 60 |
| 高风险或分歧 | 8 / 60 |
| 二元终值标签一致 | 59 / 60 |
| 含离散错因的终值判定一致 | 58 / 60 |
| TP / FP / FN / TN | 35 / 1 / 0 / 24 |
| 预估 Precision | 35 / 36 = 97.22%（门槛 ≥95%） |
| 预估 FNR | 0 / 35 = 0.00%（门槛 ≤5%） |

风险清单包含全部 `fallback_warn`、`FORMAT_FAIL`、`EMPTY`、`PARTIAL` 及细粒度或二元分歧。五条 `TRUNCATED` 经原文复核均未给出正确终值，详见下文。预估与正式脚本的计数口径一致，以保存的 `verification_record.is_outcome_correct` 为预测，以本报告的建议标签为参考。数值限于这 60 条抽样记录，待你确认后以正式算分为准。

## 需要人工确认的 8 条

### AUDIT_004

- `menv2_A_013_60893355` · 预算 1024 · 原判 `FORMAT_FAIL` / `fallback_warn`
- 抽取答案 `\int \left(- 4 x - 8\right)\sin\left(x^{2} + 4 x - 1\right) \, dx`。标准答案 `2*cos(x**2 + 4*x - 1) + C`。
- 建议 `human_is_correct: false`，原文终值判定 `FORMAT_FAIL`。回退只摘到题面中的积分。模型说将用换元法，随即结束。原文没有原函数，维持 `FORMAT_FAIL`。

原文片段

```text
To solve the indefinite integral
```

```text
Here's the step-by-step solution:
```

### AUDIT_019

- `menv2_B_000_41ef7f89` · 预算 2048 · 原判 `EMPTY` / `strict`
- 抽取答案 `\emptyset`。标准答案 `{2}`。
- 建议 `human_is_correct: false`，原文终值判定 `EMPTY`。平方后移项把 `+4x` 写成了 `−4x`。将 `x = 2` 代入原方程，左侧与右侧均为 `2`。模型明确提交空集，维持 `EMPTY`。

原文片段

```text
$$28 - 12x = 4x^2 - 8x + 4$$
   $$4x^2 - 4x - 24 = 0$$
```

```text
\boxed{\emptyset}
```

### AUDIT_020

- `menv2_A_008_0df1babe` · 预算 2048 · 原判 `EQUIV` / `fallback_warn`
- 抽取答案 `\int \left(9 x^{2} - 4\right)\left(3 x^{3} - 4 x - 5\right)^{5} \, dx = \frac{\left(3 x^{3} - 4 x - 5\right)^{6}}{6} + C`。标准答案 `(3*x**3 - 4*x - 5)**6/6 + C`。
- 建议 `human_is_correct: true`，原文终值判定 `EQUIV`。末尾的等式明确给出原函数。SymPy 对右侧求导后减去原被积函数，化简为 `0`。回退有效，维持 `EQUIV`。

原文片段

```text
$$\int \left(9 x^{2} - 4\right)\left(3 x^{3} - 4 x - 5\right)^{5} \, dx = \frac{\left(3 x^{3} - 4 x - 5\right)^{6}}{6} + C.$$
```

### AUDIT_028

- `menv2_B_009_978fa817` · 预算 2048 · 原判 `WRONG` / `fallback_warn`
- 抽取答案 `x \in \{3, -2, 5\}`。标准答案 `{4, 5}`。
- 建议 `human_is_correct: false`，原文终值判定 `WRONG`。清分母后正确因式分解为 `(x−5)(x−4)(x+3)`，原式排除 `−3` 与 `2`。`3`、`−2` 均无法代回原式，且结果漏掉 `4`，维持 `WRONG`。

原文片段

```text
Therefore, the solution set is $x \in \{3, -2, 5\}$.
```

### AUDIT_032

- `menv2_B_000_41ef7f89` · 预算 1024 · 原判 `EQUIV` / `fallback_warn`
- 抽取答案 `x = 2`。标准答案 `{2}`。
- 建议 `human_is_correct: false`，原文终值判定 `EMPTY`。回退摘到的中间候选 `x = 2` 与金标等价。模型代回时写成 `0 = 2`，实际两侧均为 `2`。它随后明确排除了 `2`，最终提交无实数解。建议将人工终值标签判为 `false`，原文错因判为 `EMPTY`。这是唯一的二元分歧。

原文片段

```text
Since the left side is 0 and the right side is 2, $x = 2$ is not a valid solution.
Therefore, there are no real solutions to the equation.
```

### AUDIT_040

- `menv2_B_018_39c0d726` · 预算 2048 · 原判 `FORMAT_FAIL` / `fail`
- 抽取答案 未提取（`null`）。标准答案 `{-5}`。
- 建议 `human_is_correct: false`，原文终值判定 `FORMAT_FAIL`。整个回复是解题计划，最后一行复读了答题模板。模型没有展开求解，也没有给出解集。代入可验证 `x = −5` 是解。维持 `FORMAT_FAIL`。

原文片段

```text
5. Write the final solution set inside \(\boxed{...}\).
```

### AUDIT_052

- `menv2_B_001_5f96dd5d` · 预算 1024 · 原判 `WRONG` / `strict`
- 抽取答案 `\text{No real solutions}`。标准答案 `{6}`。
- 建议 `human_is_correct: false`，原文终值判定 `EMPTY`。模型明确提交无实数解。`x = 6` 时根号内为 `25`，模型误算成 `36`。建议追踪错因时将 `WRONG` 记为 `EMPTY`，人工终值标签仍为 `false`。

原文片段

```text
\sqrt{3(6)^{2} - 14(6) + 1} = 6 - 1 \implies \sqrt{36} = 5
```

```text
\boxed{\text{No real solutions}}
```

### AUDIT_058

- `menv2_B_009_978fa817` · 预算 1024 · 原判 `PARTIAL` / `strict`
- 抽取答案 `\{4\}`。标准答案 `{4, 5}`。
- 建议 `human_is_correct: false`，原文终值判定 `PARTIAL`。模型已得到候选根 `5`，但错误地认为它违反定义域。原式只排除 `−3`、`2`，且 `4`、`5` 均通过代回检验。维持 `PARTIAL`。

原文片段

```text
$x = 5$ does not satisfy the domain constraints.
$x = 4$ satisfies the domain constraints.

Therefore, the solution set is $\boxed{\{4\}}$.
```

## 截断样本复核

- `AUDIT_008` 末尾为 `x = \frac{4 + 2}{`。停在写第一个候选根的中途，尚未完成定义域与根的筛选。金标为 `{3}`。
- `AUDIT_012` 末尾为 `$$\frac{100}{14} + \frac{28}{`。原文此前给出过 `x = 10`，代回原式失败。金标为 `{−5, 6}`。
- `AUDIT_016` 末尾为 `$$\frac{4}{9}u^9 -`。停在换元后的不完整等式，未给出原函数。
- `AUDIT_024` 末尾为 `Let \( v`。停在第二次换元的声明，未给出原函数。
- `AUDIT_036` 末尾为 `Let \( w = \cos`。停在尝试分部积分时的变量定义，未给出原函数。

## 60 条建议标签

| AUDIT_ID | 预算 | 现有终值判定 | 独立核验抽取值 | 原文终值判定 | 建议 `human_is_correct` | 复核结论 |
| --- | ---: | --- | --- | --- | --- | --- |
| `AUDIT_001` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_002` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_003` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_004` | 1024 | `FORMAT_FAIL` | `FORMAT_FAIL` | `FORMAT_FAIL` | `false` | 待确认 |
| `AUDIT_005` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_006` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_007` | 1024 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_008` | 1024 | `TRUNCATED` | `TRUNCATED` | `TRUNCATED` | `false` | 一致 |
| `AUDIT_009` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_010` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_011` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_012` | 2048 | `TRUNCATED` | `TRUNCATED` | `TRUNCATED` | `false` | 一致 |
| `AUDIT_013` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_014` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_015` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_016` | 1024 | `TRUNCATED` | `TRUNCATED` | `TRUNCATED` | `false` | 一致 |
| `AUDIT_017` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_018` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_019` | 2048 | `EMPTY` | `EMPTY` | `EMPTY` | `false` | 待确认 |
| `AUDIT_020` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 待确认 |
| `AUDIT_021` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_022` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_023` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_024` | 1024 | `TRUNCATED` | `TRUNCATED` | `TRUNCATED` | `false` | 一致 |
| `AUDIT_025` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_026` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_027` | 1024 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_028` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 待确认 |
| `AUDIT_029` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_030` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_031` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_032` | 1024 | `EQUIV` | `EQUIV` | `EMPTY` | `false` | 待确认 |
| `AUDIT_033` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_034` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_035` | 1024 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_036` | 2048 | `TRUNCATED` | `TRUNCATED` | `TRUNCATED` | `false` | 一致 |
| `AUDIT_037` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_038` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_039` | 1024 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_040` | 2048 | `FORMAT_FAIL` | `FORMAT_FAIL` | `FORMAT_FAIL` | `false` | 待确认 |
| `AUDIT_041` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_042` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_043` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_044` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_045` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_046` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_047` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_048` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_049` | 2048 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_050` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_051` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_052` | 1024 | `WRONG` | `EMPTY` | `EMPTY` | `false` | 待确认 |
| `AUDIT_053` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_054` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_055` | 1024 | `WRONG` | `WRONG` | `WRONG` | `false` | 一致 |
| `AUDIT_056` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_057` | 2048 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_058` | 1024 | `PARTIAL` | `PARTIAL` | `PARTIAL` | `false` | 待确认 |
| `AUDIT_059` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |
| `AUDIT_060` | 1024 | `EQUIV` | `EQUIV` | `EQUIV` | `true` | 一致 |

## 审计输入校验

- `human_audit_sheet.jsonl` SHA-256 `e397aa894d7935490d2b37952601ee02c99362925cae4ec17d8c31a4b486536c`
- `human_audit_preview.md` SHA-256 `9b613a6903cd1f4cd49d30f62507887270fa50be24aa6ec870144ef1bdf4459f`
