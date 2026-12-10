# 初版修复 Prompt 与新增格式失败审计

新增 INFRA_FAIL 16 条，2 条转出。新增错因 {'FORMAT_FAIL': 5, 'TRUNCATED': 11}。

旧 Prompt 把完整旧解放在原题和 Solution 之间，个别旧解本身带有 Solution 标题。开场白停机样本只记录了 stop，无法区分 EOS 与具体停词。重复推导和框内残留积分分别见下例。

新 Prompt 仅拼接原题、单句英文检查和固定解答前缀；保留下一道 Problem 的停词，移除可能出现在解答中的水平分隔线停词，记录实际 stop_detail。

## menv2_A_032_44515fe7 · FORMAT_FAIL · 32 tokens

实际旧 Prompt

~~~~text
Solve the following mathematics problem step by step.
First state any key domain or sign constraints and show your derivation steps clearly, then write your final answer inside \boxed{...}.

Problem:
Evaluate the indefinite integral:
$$\int \left(4 - 3 x^{2}\right)\left(x^{3} - 4 x + 5\right)^{6} \, dx$$
Show your substitution step clearly and put your final antiderivative inside \boxed{...}.

Previous attempt (model output, for review):
<previous_attempt>
Let's solve the integral step by step.

First, we need to simplify the integrand. The integrand is given by:
\[
(4 - 3x^2)(x^3 - 4x + 5)^6
\]

Let's make a substitution to simplify this expression. Let:
\[
u = x^3 - 4x + 5
\]

Then, we need to find the derivative of \(u\) with respect to \(x\):
\[
\frac{du}{dx} = 3x^2 - 4
\]

Rearranging this, we get:
\[
du = (3x^2 - 4) \, dx
\]

Now, we can rewrite the integral in terms of \(u\):
\[
\int (4 - 3x^2)(x^3 - 4x + 5)^6 \, dx = \int (4 - 3x^2) u^6 \, dx
\]

Since \(du = (3x^2 - 4) \, dx\), we can express \(4 - 3x^2\) as:
\[
4 - 3x^2 = \frac{4}{3} \cdot \frac{3x^2 - 4}{3x^2 - 4} = \frac{4}{3} \cdot \frac{du}{dx} = \frac{4}{3} \, du
\]

Substituting this into the integral, we get:
\[
\int \frac{4}{3} u^6 \, du
\]

Now, we can integrate with respect to \(u\):
\[
\int \frac{4}{3} u^6 \, du = \frac{4}{3} \int u^6 \, du
\]

The integral of \(u^6\) is:
\[
\int u^6 \, du = \frac{u^7}{7}
\]

So, we have:
\[
\frac{4}{3} \cdot \frac{u^7}{7} = \frac{4}{21} u^7
\]

Substituting back \(u = x^3 - 4x + 5\), we get:
\[
\frac{4}{21} (x^3 - 4x + 5)^7 + C
\]

Therefore, the final answer is:
\[
\boxed{\frac{4}{21} (x^3 - 4x + 5)^7 + C}
\]
</previous_attempt>

Diagnostic feedback:
求导回代与原被积函数相差常数系数或负号，请重新核对 du 系数与符号。

Solve the original problem again using the feedback. Give one complete revised solution.

Solution:
Let's
~~~~

完整旧修复作答

~~~~text
Let's solve the integral step by step again, carefully ensuring that the substitution and integration steps are correct, and that the final answer is properly formatted.
~~~~

同题实际新 Prompt

~~~~text
Problem:
Evaluate the indefinite integral:
$$\int \left(4 - 3 x^{2}\right)\left(x^{3} - 4 x + 5\right)^{6} \, dx$$
Show your substitution step clearly and put your final antiderivative inside \boxed{...}.

Check: Check the constant factor and sign in du by differentiating your antiderivative.

Solution:
Let's
~~~~

## menv2_A_284_d0449983 · FORMAT_FAIL · 605 tokens

实际旧 Prompt

~~~~text
Solve the following mathematics problem step by step.
First state any key domain or sign constraints and show your derivation steps clearly, then write your final answer inside \boxed{...}.

Problem:
Evaluate the indefinite integral:
$$\int \left(6 - 6 x^{2}\right)\left(x^{3} - 3 x + 5\right)^{7} \, dx$$
Show your substitution step clearly and put your final antiderivative inside \boxed{...}.

Previous attempt (model output, for review):
<previous_attempt>
Let's solve the integral step by step.

First, we need to simplify the integrand. We can rewrite the integrand as:
$$\int (6 - 6x^2)(x^3 - 3x + 5)^7 \, dx = \int 6(x^3 - 3x + 5)^7 - 6x^2(x^3 - 3x + 5)^7 \, dx$$

Now, let's make a substitution. Let \( u = x^3 - 3x + 5 \). Then, the derivative of \( u \) with respect to \( x \) is:
$$\frac{du}{dx} = 3x^2 - 3$$

We can rewrite the integral in terms of \( u \):
$$\int 6(x^3 - 3x + 5)^7 - 6x^2(x^3 - 3x + 5)^7 \, dx = \int 6u^7 - 6x^2u^7 \, dx$$

Now, we need to express \( x^2 \) in terms of \( u \). Since \( u = x^3 - 3x + 5 \), we have:
$$x^3 = u + 3x - 5$$

Solving for \( x^2 \), we get:
$$x^2 = \left(\frac{u + 3x - 5}{x}\right)^2 = \frac{(u + 3x - 5)^2}{x^2}$$

Substituting this into the integral, we get:
$$\int 6u^7 - 6\left(\frac{(u + 3x - 5)^2}{x^2}\right)u^7 \, dx$$

Now, we can simplify the integral further:
$$\int 6u^7 - 6\left(\frac{(u + 3x - 5)^2}{x^2}\right)u^7 \, dx = \int 6u^7 - 6\left(\frac{(u + 3x - 5)^2}{x^2}\right)u^7 \, dx$$

We can see that the integral is now in terms of \( u \) and \( x \). To proceed, we need to find a way to express \( x \) in terms of \( u \). However, this is not possible without additional information. Therefore, we cannot solve the integral further without additional constraints or information.
</previous_attempt>

Diagnostic feedback:
求导回代与原被积函数相差常数系数或负号，请重新核对 du 系数与符号。

Solve the original problem again using the feedback. Give one complete revised solution.

Solution:
Let's
~~~~

完整旧修复作答

~~~~text
Let's solve the integral step by step, following the feedback.

First, we need to simplify the integrand. We can rewrite the integrand as:
$$\int \left(6 - 6 x^{2}\right)\left(x^{3} - 3 x + 5\right)^{7} \, dx = \int 6(x^3 - 3x + 5)^7 - 6x^2(x^3 - 3x + 5)^7 \, dx$$

Now, let's make a substitution. Let \( u = x^3 - 3x + 5 \). Then, the derivative of \( u \) with respect to \( x \) is:
$$\frac{du}{dx} = 3x^2 - 3$$

We can rewrite the integral in terms of \( u \):
$$\int 6(x^3 - 3x + 5)^7 - 6x^2(x^3 - 3x + 5)^7 \, dx = \int 6u^7 - 6x^2u^7 \, dx$$

Now, we need to express \( x^2 \) in terms of \( u \). Since \( u = x^3 - 3x + 5 \), we have:
$$x^3 = u + 3x - 5$$

Solving for \( x^2 \), we get:
$$x^2 = \left(\frac{u + 3x - 5}{x}\right)^2 = \frac{(u + 3x - 5)^2}{x^2}$$

Substituting this into the integral, we get:
$$\int 6u^7 - 6\left(\frac{(u + 3x - 5)^2}{x^2}\right)u^7 \, dx$$

Now, we can simplify the integral further:
$$\int 6u^7 - 6\left(\frac{(u + 3x - 5)^2}{x^2}\right)u^7 \, dx = \int 6u^7 - 6\left(\frac{(u + 3x - 5)^2}{x^2}\right)u^7 \, dx$$

We can see that the integral is now in terms of \( u \) and \( x \). To proceed, we need to find a way to express \( x \) in terms of \( u \). However, this is not possible without additional information. Therefore, we cannot solve the integral further without additional constraints or information.

Final Answer:
$$\boxed{\int 6u^7 - 6\left(\frac{(u + 3x - 5)^2}{x^2}\right)u^7 \, dx}$$
~~~~

同题实际新 Prompt

~~~~text
Problem:
Evaluate the indefinite integral:
$$\int \left(6 - 6 x^{2}\right)\left(x^{3} - 3 x + 5\right)^{7} \, dx$$
Show your substitution step clearly and put your final antiderivative inside \boxed{...}.

Check: Check the constant factor and sign in du by differentiating your antiderivative.

Solution:
Let's
~~~~

## menv2_A_176_aa9cb7d6 · TRUNCATED · 2048 tokens

实际旧 Prompt

~~~~text
Solve the following mathematics problem step by step.
First state any key domain or sign constraints and show your derivation steps clearly, then write your final answer inside \boxed{...}.

Problem:
Evaluate the indefinite integral:
$$\int \left(12 x + 3\right)\left(2 x^{2} + x - 3\right)^{7} \, dx$$
Show your substitution step clearly and put your final antiderivative inside \boxed{...}.

Previous attempt (model output, for review):
<previous_attempt>
Let's solve the integral step by step.

First, we need to simplify the integrand. We can rewrite the integrand as:
$$\int (12x + 3)(2x^2 + x - 3)^7 \, dx$$

Let $u = 2x^2 + x - 3$. Then, we need to find $du$ in terms of $dx$.

Differentiating $u$ with respect to $x$, we get:
$$du = (4x + 1) \, dx$$

Now, we can rewrite the integral in terms of $u$ and $du$:
$$\int (12x + 3)(2x^2 + x - 3)^7 \, dx = \int (12x + 3)u^7 \, dx$$

To substitute $u$ and $du$ into the integral, we need to express $12x + 3$ in terms of $u$. We can do this by using the fact that $u = 2x^2 + x - 3$.

We can rewrite $12x + 3$ as:
$$12x + 3 = 12x + 12 - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12x + 3)u^7 \, dx = \int (12(x + 1) - 9)u^7 \, dx$$

Using the substitution $du = (4x + 1) \, dx$, we can rewrite the integral as:
$$\int (12(x + 1) - 9)u^7 \, dx = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can simplify the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12u - 9)u^7 \, du$$

Now, we can integrate with respect to $u$:
$$\int (12u - 9)u^7 \, du = \int (12u^8 - 9u^7) \, du$$

Integrating, we get:
$$\int (12u^8 - 9u^7) \, du = 2u^9 - \frac{9}{8}u^8 + C$$

Now, we can substitute $u$ back into the antiderivative:
$$2u^9 - \frac{9}{8}u^8 + C = 2(2x^2 + x - 3)^9 - \frac{9}{8}(2x^2 + x - 3)^8 + C$$

Finally, we can simplify the antiderivative:
$$2(2x^2 + x - 3)^9 - \frac{9}{8}(2x^2 + x - 3)^8 + C = \frac{16(2x^2 + x - 3)^9 - 9(2x^2 + x - 3)^8}{8} + C$$

So, the final antiderivative is:
$$\boxed{\frac{16(2x^2 + x - 3)^9 - 9(2x^2 + x - 3)^8}{8} + C}$$
</previous_attempt>

Diagnostic feedback:
求导回代不匹配，请重新核对换元与回代步骤。

Solve the original problem again using the feedback. Give one complete revised solution.

Solution:
Let's
~~~~

完整旧修复作答

~~~~text
Let's solve the integral step by step, following the feedback.

First, we need to simplify the integrand. We can rewrite the integrand as:
$$\int (12x + 3)(2x^2 + x - 3)^7 \, dx$$

Let $u = 2x^2 + x - 3$. Then, we need to find $du$ in terms of $dx$.

Differentiating $u$ with respect to $x$, we get:
$$du = (4x + 1) \, dx$$

Now, we can rewrite the integral in terms of $u$ and $du$:
$$\int (12x + 3)(2x^2 + x - 3)^7 \, dx = \int (12x + 3)u^7 \, dx$$

To substitute $u$ and $du$ into the integral, we need to express $12x + 3$ in terms of $u$. We can do this by using the fact that $u = 2x^2 + x - 3$.

We can rewrite $12x + 3$ as:
$$12x + 3 = 12x + 12 - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12x + 3)u^7 \, dx = \int (12(x + 1) - 9)u^7 \, dx$$

Using the substitution $du = (4x + 1) \, dx$, we can rewrite the integral as:
$$\int (12(x + 1) - 9)u^7 \, dx = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can simplify the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and $du$ into the integral:
$$\int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1} = \int (12(x + 1) - 9)u^7 \cdot \frac{du}{4x + 1}$$

Now, we can rewrite $12(x + 1) - 9$ as:
$$12(x + 1) - 9 = 12(x + 1) - 9 = 12(x + 1) - 9$$

Now, we can substitute $u$ and
~~~~

同题实际新 Prompt

~~~~text
Problem:
Evaluate the indefinite integral:
$$\int \left(12 x + 3\right)\left(2 x^{2} + x - 3\right)^{7} \, dx$$
Show your substitution step clearly and put your final antiderivative inside \boxed{...}.

Check: Check your substitution and back-substitution by differentiating your antiderivative.

Solution:
Let's
~~~~

## menv2_A_346_6614260f · TRUNCATED · 2048 tokens

实际旧 Prompt

~~~~text
Solve the following mathematics problem step by step.
First state any key domain or sign constraints and show your derivation steps clearly, then write your final answer inside \boxed{...}.

Problem:
Evaluate the indefinite integral:
$$\int \left(2 - 4 x\right)e^{2 x^{2} - 2 x - 4} \, dx$$
Show your substitution step clearly and put your final antiderivative inside \boxed{...}.

Previous attempt (model output, for review):
<previous_attempt>
Let's solve the integral step by step.

First, we need to find a suitable substitution. The key is to recognize the form of the integrand. Notice that the exponent of \(e\) is \(2x^2 - 2x - 4\), which can be rewritten as \(2(x^2 - x) - 4\).

Let's make the substitution \(u = x^2 - x\). Then, we need to find \(du\):
\[
du = (2x - 1) \, dx
\]
However, our integrand is \((2 - 4x)e^{2x^2 - 2x - 4} \, dx\). We can rewrite the integral in terms of \(u\):
\[
\int (2 - 4x)e^{2x^2 - 2x - 4} \, dx = \int e^{u + 2} \, du
\]
This simplifies to:
\[
\int e^u \cdot e^2 \, du = e^2 \int e^u \, du
\]
The integral of \(e^u\) is \(e^u\), so we have:
\[
e^2 \int e^u \, du = e^2 e^u + C = e^{u + 2} + C
\]
Substituting back \(u = x^2 - x\), we get:
\[
e^{x^2 - x + 2} + C
\]
Therefore, the final antiderivative is:
\[
\boxed{e^{x^2 - x + 2} + C}
\]
</previous_attempt>

Diagnostic feedback:
求导回代不匹配，请重新核对换元与回代步骤。

Solve the original problem again using the feedback. Give one complete revised solution.

Solution:
Let's
~~~~

完整旧修复作答

~~~~text
Let's solve the integral step by step again, making sure to match the derivative of the substitution with the integrand.

Given:
\[
\int (2 - 4x)e^{2x^2 - 2x - 4} \, dx
\]

First, notice that the exponent of \(e\) is \(2x^2 - 2x - 4\). This suggests a substitution involving the derivative of the exponent. Let's make the substitution:
\[
u = 2x^2 - 2x - 4
\]

Next, we need to find \(du\):
\[
du = \frac{d}{dx}(2x^2 - 2x - 4) \, dx = (4x - 2) \, dx
\]

Now, rewrite the integral in terms of \(u\):
\[
\int (2 - 4x)e^{2x^2 - 2x - 4} \, dx = \int e^u (2 - 4x) \, dx
\]

Notice that \(2 - 4x\) can be rewritten in terms of \(u\). Specifically:
\[
2 - 4x = -2(2x - 1)
\]

So, the integral becomes:
\[
\int e^u (-2(2x - 1)) \, dx = -2 \int e^u (2x - 1) \, dx
\]

Now, we need to express \(2x - 1\) in terms of \(u\). Recall that \(u = 2x^2 - 2x - 4\), so:
\[
2x - 1 = \frac{u + 4}{2}
\]

Substitute this back into the integral:
\[
-2 \int e^u \left(\frac{u + 4}{2}\right) \, dx = -\int (u + 4)e^u \, dx
\]

However, we need to express \(dx\) in terms of \(du\). From the substitution \(u = 2x^2 - 2x - 4\), we have:
\[
du = (4x - 2) \, dx \implies dx = \frac{du}{4x - 2}
\]

Substitute \(dx\) into the integral:
\[
-\int (u + 4)e^u \left(\frac{du}{4x - 2}\right)
\]

This expression is still quite complex, so let's try a different approach. Instead of substituting \(u = 2x^2 - 2x - 4\), let's consider the entire integrand directly. Notice that:
\[
(2 - 4x)e^{2x^2 - 2x - 4} = -2(2x - 1)e^{2x^2 - 2x - 4}
\]

Let's make the substitution:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This still seems complicated, so let's try another substitution. Let's consider:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This approach is not simplifying the integral. Let's try a different method. Notice that:
\[
(2 - 4x)e^{2x^2 - 2x - 4} = -2(2x - 1)e^{2x^2 - 2x - 4}
\]

Let's make the substitution:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This still seems complicated, so let's try another substitution. Let's consider:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This approach is not simplifying the integral. Let's try a different method. Notice that:
\[
(2 - 4x)e^{2x^2 - 2x - 4} = -2(2x - 1)e^{2x^2 - 2x - 4}
\]

Let's make the substitution:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This still seems complicated, so let's try another substitution. Let's consider:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This approach is not simplifying the integral. Let's try a different method. Notice that:
\[
(2 - 4x)e^{2x^2 - 2x - 4} = -2(2x - 1)e^{2x^2 - 2x - 4}
\]

Let's make the substitution:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This still seems complicated, so let's try another substitution. Let's consider:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This approach is not simplifying the integral. Let's try a different method. Notice that:
\[
(2 - 4x)e^{2x^2 - 2x - 4} = -2(2x - 1)e^{2x^2 - 2x - 4}
\]

Let's make the substitution:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This still seems complicated, so let's try another substitution. Let's consider:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (4x - 2) \, dx
\]

Rewrite the integral:
\[
\int -2(2x - 1)e^{2x^2 - 2x - 4} \, dx = -2 \int e^u \left(\frac{du}{4x - 2}\right)
\]

This approach is not simplifying the integral. Let's try a different method. Notice that:
\[
(2 - 4x)e^{2x^2 - 2x - 4} = -2(2x - 1)e^{2x^2 - 2x - 4}
\]

Let's make the substitution:
\[
u = 2x^2 - 2x - 4
\]
\[
du = (
~~~~

同题实际新 Prompt

~~~~text
Problem:
Evaluate the indefinite integral:
$$\int \left(2 - 4 x\right)e^{2 x^{2} - 2 x - 4} \, dx$$
Show your substitution step clearly and put your final antiderivative inside \boxed{...}.

Check: Check your substitution and back-substitution by differentiating your antiderivative.

Solution:
Let's
~~~~
