# B0 关键 Gate 与条件错误率的离线归因

共 120 条不同生成，排除 7 条 INFRA_REJECT。
关键 Gate 为 A 换元声明、B 定义域、C 符号判断。PASS 进显式组，NOT_FOUND 和 FAIL 进未检组。Gate 结果来自文本匹配，可能漏掉已写出的合法推导。

| 来源 | 读取 | 纳入 | 重复 |
|---|---:|---:|---:|
| J:\projects\Midtraining(current)\eval_pipeline\outputs\b0_in_domain_smoke60_budget1024.jsonl | 60 | 60 | 0 |
| J:\projects\Midtraining(current)\eval_pipeline\outputs\b0_in_domain_smoke60_budget2048.jsonl | 60 | 60 | 0 |
| J:\projects\Midtraining(current)\eval_pipeline\outputs\skip_exp\remote_b0\b0_in_domain_smoke60_budget1024.jsonl | 60 | 0 | 60 |
| J:\projects\Midtraining(current)\eval_pipeline\outputs\skip_exp\remote_b0\b0_in_domain_smoke60_budget2048.jsonl | 60 | 0 | 60 |

| 预算 | 终点 | Gate_SKIP（95% Wilson CI） | Gate_PASS（95% Wilson CI） | 双侧 Fisher p |
|---|---|---|---|---:|
| 1024 | MATH_REJECT | 4/15 = 26.7% [10.9%, 51.9%] | 9/41 = 22.0% [12.0%, 36.7%] | 0.7301 |
| 1024 | Family B EXTRA/PARTIAL | 0/10 = 0.0% [0.0%, 27.8%] | 1/9 = 11.1% [2.0%, 43.5%] | 0.4737 |
| 2048 | MATH_REJECT | 5/16 = 31.2% [14.2%, 55.6%] | 8/41 = 19.5% [10.2%, 34.0%] | 0.4831 |
| 2048 | Family B EXTRA/PARTIAL | 0/9 = 0.0% [0.0%, 29.9%] | 0/9 = 0.0% [0.0%, 29.9%] | 1 |
| 合并 | MATH_REJECT | 9/31 = 29.0% [16.1%, 46.6%] | 17/82 = 20.7% [13.4%, 30.7%] | 0.4525 |
| 合并 | Family B EXTRA/PARTIAL | 0/19 = 0.0% [0.0%, 16.8%] | 1/18 = 5.6% [1.0%, 25.8%] | 0.4865 |

两档预算对同一批题重复评估，合并 Fisher p 值作探索性描述。各预算的错误率差异还可能受题型和题目难度影响。

## 原文摘录与逐条核对

现有两档没有 EXTRA 样本。下列三条 WRONG 记录包含跳过符号判断、误判符号或未校验换元。它们分别按原文标注具体错误。

### menv2_C_008_cd587a64 / 1024

NOT_FOUND / WRONG。未把第二象限的符号用于开方。这里 cos(x)<0，第一项应为 −cos(x)，终式应为 −2cos(x)。

~~~text
So, the expression becomes:
$$\cos(x) + \sin(x) - \cos(x) - \sin(x)$$

Step 2: Simplify the expression.
Combine like terms:
$$\cos(x) - \cos(x) + \sin(x) - \sin(x) = 0$$
~~~

### menv2_C_005_83420248 / 2048

NOT_FOUND / WRONG。先去根号，随后把第四象限的两个三角函数都误判为负，最终保留了错误的 sin(x) 系数。实际 cos(x)>0、sin(x)<0，正确结果为 −cos(x)−4sin(x)。

~~~text
This gives us:
$$2\sqrt{1 - \sin^2(x)} + 1\sqrt{1 - \cos^2(x)} - 3\cos(x) - 3\sin(x) = 2\cos(x) + \sin(x) - 3\cos(x) - 3\sin(x)$$
Simplifying further, we get:
$$-\cos(x) - 2\sin(x)$$
Since $\frac{3\pi}{2} < x < 2\pi$, both $\sin(x)$ and $\cos(x)$ are negative in this quadrant. Thus, the expression simplifies to:
$$-\cos(x) - 2\sin(x) = \boxed{-\cos(x) - 2\sin(x)}$$
~~~

### menv2_A_019_9878fa6a / 2048

NOT_FOUND / WRONG。写出了换元，但未校验展开与微分代换。展开 1−cos²(u) 时第二项符号反了，随后换 w=cos(u) 时也没有正确处理 dw。正确原函数为 −sin⁶(2x−1)/3+C。

~~~text
Use the identity \(\sin^2(u) = 1 - \cos^2(u)\):
   \[
   \int -2\cos(u) \sin^3(u) (1 - \cos^2(u)) \, du = \int -2\cos(u) \sin^3(u) \, du + \int -2\cos(u) \sin^3(u) \cos^2(u) \, du
   \]
   This can be split into two separate integrals:
   \[
   \int -2\cos(u) \sin^3(u) \, du + \int -2\cos(u) \sin^3(u) \cos^2(u) \, du
   \]

4. **Evaluate the first integral:**
   Let \(v = \sin(u)\). Then, \(dv = \cos(u) \, du\):
   \[
   \int -2\cos(u) \sin^3(u) \, du = \int -2v^3 \, dv = -2 \int v^3 \, dv = -2 \cdot \frac{v^4}{4} = -\frac{1}{2} v^4 = -\frac{1}{2} \sin^4(u)
   \]

5. **Evaluate the second integral:**
   Let \(w = \cos(u)\). Then, \(dw = -\sin(u) \, du\):
   \[
   \int -2\cos(u) \sin^3(u) \cos^2(u) \, du = \int -2w^2 \sin^2(u) \, du
   \]
~~~

