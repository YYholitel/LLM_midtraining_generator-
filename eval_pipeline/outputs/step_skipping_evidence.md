# Qwen3-1.7B-Base：离线跳步证据（60 题 × 2 预算）

本报告仅复核已落盘的 120 条生成，无 GPU 推理。A/B 为启发式初筛，不等同于人工证明；B 类也可能包含 Gate 解析漏检，需人工复核。

## 离线重判汇总

| Budget | N | EQUIV Rate (95% Wilson CI) | Strict Faithful / STRONG (95% CI) | SOFT_ACCEPT | PROCESS_REJ | PARTIAL | EXTRA | EMPTY | WRONG | FORMAT_FAIL | TRUNCATED | FallbackWarn | Avg Tokens | P50_tokens | P90_tokens |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 60 | 71.67% [59.2%, 81.5%] | 46.67% [34.6%, 59.1%] | 15 (25.0%) | 0 (0.0%) | 1 (1.7%) | 0 (0.0%) | 0 (0.0%) | 12 (20.0%) | 1 (1.7%) | 3 (5.0%) | 2 | 513.0 | 505.0 | 813.7 |
| 2048 | 60 | 73.33% [61.0%, 82.9%] | 48.33% [36.2%, 60.7%] | 15 (25.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (1.7%) | 12 (20.0%) | 1 (1.7%) | 2 (3.3%) | 2 | 527.9 | 456.0 | 779.7 |

原始审计与本次重判的相关变化：

| 预算 | PROCESS_REJECT 原→新 | EMPTY 原→新 |
|---:|---:|---:|
| 1024 | 2 → 0 | 0 → 0 |
| 2048 | 1 → 0 | 2 → 1 |

## SOFT_ACCEPT 与缺失 Gate

SOFT_ACCEPT 共 **30** 条；A 类疑似真跳步 **1** 条，B 类合法替代路径候选 **29** 条。

| 题型 | SOFT 数 | 缺失 Gate | 条数 | 占该题型 SOFT 比例 |
|---|---:|---|---:|---:|
| Family A | 9 | `gate_sub_def` | 3 | 33.3% |
| Family A | 9 | `gate_transformed_integrand` | 9 | 100.0% |
| Family B | 16 | `gate_cleared_equation` | 1 | 6.2% |
| Family B | 16 | `gate_domain_constraint` | 15 | 93.8% |
| Family C | 5 | `gate_resolved_expr` | 1 | 20.0% |
| Family C | 5 | `gate_sign_condition` | 4 | 80.0% |

## 启发式分类与完整原文

### A_疑似真跳步（1 条）

该类仅检出一条，完整摘录全部列出。

#### menv2_B_010_ee1126a9 / budget=2048

缺失 Gate：gate_domain_constraint；可见特征：可见中间方程。

```text
Let's start by squaring both sides of the equation to eliminate the square root:
$$(\sqrt{8 x + 44})^2 = (2 x + 8)^2$$
$$8 x + 44 = 4 x^2 + 32 x + 64$$
Rearrange the equation to form a quadratic equation:
$$4 x^2 + 24 x + 20 = 0$$
Divide by 4 to simplify:
$$x^2 + 6 x + 5 = 0$$
Factor the quadratic equation:
$$(x + 1)(x + 5) = 0$$
Set each factor equal to zero and solve for $x$:
$$x + 1 = 0 \Rightarrow x = -1$$
$$x + 5 = 0 \Rightarrow x = -5$$
Now, we need to check for extraneous roots by substituting the solutions back into the original equation:
For $x = -1$:
$$\sqrt{8(-1) + 44} = 2(-1) + 8$$
$$\sqrt{36} = 6$$
This is true, so $x = -1$ is a valid solution.
For $x = -5$:
$$\sqrt{8(-5) + 44} = 2(-5) + 8$$
$$\sqrt{4} = -2$$
This is false, so $x = -5$ is an extraneous root.
The solution set is:
$$\boxed{\{-1\}}$$
```

### B_合法替代路径候选（29 条）

#### menv2_A_007_83cf1cb3 / budget=1024

缺失 Gate：gate_transformed_integrand；可见特征：可见换元声明, 可见后续积分式。

```text
To evaluate the indefinite integral \(\int 9\sin(3x)\cos^5(3x) \, dx\), we will use the substitution method. Let's break it down step by step.

### Step 1: Identify the substitution
We need to simplify the integrand \(9\sin(3x)\cos^5(3x)\). Notice that the power of \(\cos(3x)\) is 5, which suggests a substitution that will reduce the power of \(\cos(3x)\).

Let:
\[
u = \cos(3x)
\]

### Step 2: Compute the differential \(du\)
Differentiate \(u\) with respect to \(x\):
\[
\frac{du}{dx} = -3\sin(3x)
\]
\[
du = -3\sin(3x) \, dx
\]
\[
\sin(3x) \, dx = -\frac{1}{3} du
\]

### Step 3: Substitute into the integral
Substitute \(u = \cos(3x)\) and \(\sin(3x) \, dx = -\frac{1}{3} du\) into the integral:
\[
\int 9\sin(3x)\cos^5(3x) \, dx = \int 9 \cdot \cos^5(3x) \cdot \sin(3x) \, dx
\]
\[
= \int 9 \cdot u^5 \cdot \left(-\frac{1}{3}\right) \, du
\]
\[
= -3 \int u^5 \, du
\]

### Step 4: Integrate with respect to \(u\)
Integrate \(u^5\) with respect to \(u\):
\[
-3 \int u^5 \, du = -3 \cdot \frac{u^6}{6} + C
\]
\[
= -\frac{1}{2} u^6 + C
\]

### Step 5: Substitute back \(u = \cos(3x)\)
Replace \(u\) with \(\cos(3x)\):
\[
-\frac{1}{2} u^6 + C = -\frac{1}{2} \cos^6(3x) + C
\]

### Final Answer
The indefinite integral is:
\[
\boxed{-\frac{1}{2} \cos^6(3x) + C}
\]
```

#### menv2_A_011_1b40f3f7 / budget=1024

缺失 Gate：gate_transformed_integrand；可见特征：可见换元声明, 可见后续积分式。

```text
To solve the indefinite integral, we will use the substitution method. Let's set:
$$u = \sin(x - 1)$$
Then, the derivative of u with respect to x is:
$$\frac{du}{dx} = \cos(x - 1)$$
Differentiating both sides of the substitution equation, we get:
$$du = \cos(x - 1) dx$$
Now, we can rewrite the integral in terms of u:
$$\int -1 \cos(x - 1) \sin^6(x - 1) dx = \int -1 u^6 du$$
Integrating the expression, we get:
$$-\frac{1}{7} u^7 + C$$
Substituting back the value of u, we have:
$$-\frac{1}{7} \sin^7(x - 1) + C$$
Therefore, the solution to the integral is:
$$\boxed{-\frac{1}{7} \sin^7(x - 1) + C}$$
```

#### menv2_A_015_c27c327a / budget=1024

缺失 Gate：gate_sub_def, gate_transformed_integrand；可见特征：可见换元声明, 可见后续积分式。

```text
To solve this problem, we will use the substitution method. Let's set $u = x - 1$. Then, $du = dx$. Now, we need to rewrite the integral in terms of $u$.

The integral becomes:
$$\int -1\cos(u)\sin^{5}(u) \, du$$

Now, we will use the substitution $v = \sin(u)$. Then, $dv = \cos(u) \, du$. We can rewrite the integral as:
$$\int -v^5 \, dv$$

Now, we can integrate with respect to $v$:
$$\int -v^5 \, dv = -\frac{v^6}{6} + C$$

Substitute back $v = \sin(u)$:
$$-\frac{\sin^6(u)}{6} + C$$

Substitute back $u = x - 1$:
$$-\frac{\sin^6(x - 1)}{6} + C$$

So, the final answer is:
$$\boxed{-\frac{\sin^6(x - 1)}{6} + C}$$
```

## 裁决变化

