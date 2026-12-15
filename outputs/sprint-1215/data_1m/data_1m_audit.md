# Sprint 1215 · 1M-OursMix 验货报告

纯 CPU 构建，未开训。两个版本都为 512 × 2,048 = 1,048,576 tokens。每篇完整入窗，含 EOS，零填充，零切断。

## 回流来源与限制

历史 DAPO 只保留 14 组八采样原文，9 组满足 30%–80% 正确率。仅取 correct 且 reward=1 的回答。清洗后有 8 题、18 条、9,137 tokens，距 314,573 仍缺 305,436。轮次汇总无法补回原文。

|目录|Ours-Curated|真实 DAPO|Reasoning Clean v2|原 Replay|文档数 / 唯一文档|
|---|---:|---:|---:|---:|---:|
|1M-OursMix|524,288|9,137|305,436|209,715|5,394 / 5,394|
|1M-OursMix-dapo-repeat|524,288|314,573|0|209,715|5,354 / 4,752|

无重复版的回流包含 594 条 v2，逐条核对历史 accept 和回答原文。通过率来自同题 Raw、Auto Cue、Structured Cue 三次对照中的 1/3 或 2/3，不能解释为在线 RL 的八采样通过率。

纯 DAPO 复用版按完整回答重复，共 620 次，按 token 计 34.43 轮，单篇最多 35 次。该版本存在严重记忆风险。两版 Replay 均来自原始 50M 的 12 片，按原 token 逐篇核对，配额相同，具体选篇随拼窗而变。

## Ours-Curated 七域分配

|领域|新生成并通过|入选文档|Tokens|占 Ours|平均 tokens/篇|
|---|---:|---:|---:|---:|---:|
|代数|历史池|131|74,899|14.286%|571.7|
|微积分|历史池|153|74,899|14.286%|489.5|
|数论|1080|821|74,898|14.286%|91.2|
|概率|1080|767|74,898|14.286%|97.7|
|组合计数|1080|583|74,898|14.286%|128.5|
|优化与极值|1440|701|74,898|14.286%|106.8|
|几何构造与解析转化|1080|713|74,898|14.286%|105.0|

代数和微积分取自 Ours 四分支。其余五域由 CPU 生成，共 5,760 条，最长 186 tokens。入选 Ours 共 3869 个不同题面。

## 验证与反解

- verifier_v1.0 严格提取、逐节点 PASS、终值 EQUIV 与 VerificationRecord.accept 全部通过。16 条改错终值均拒绝，删去中间推导均不能强放行。对照标签由程序产生，不能据此推断人工精度。
- 两版均反解检查全部文档的 EOS 151643、cu_seqlens、doc_boundaries、原文和重新编码。loss_mask_spans 为空。围栏、工具指令、角色标签、选择题标记、全角或 CJK、网页残留、重复段和解答多框规则均为 0 命中。通用 Replay 保持原文，数学及回流使用统一 Problem / Solution 格式。
- MATH-500、241 数学、500 跨域、120 诊断的文件 SHA-256 与条数均匹配。1,361 条规范化题面碰撞 0。采用 NFKC、去外壳与答题指令、统一大小写与空白和 LaTeX 排版，并核对可得的 ID 及模板哈希。该检查不保证排除语义改写。
- 每个目录内的分片为 shards/shard_00000.parquet。逐篇来源及采样分母见 documents.jsonl。完整性校验见 data_1m_manifest.json。

## 三条实际入选样本

### 组合计数

~~~text
Problem:
How many integers from 1 through 215 are divisible by 5 or 14?

Solution:
The number of multiples of 5 is floor(215/5) = $43$.
The number of multiples of 14 is floor(215/14) = $15$.
The overlap consists of multiples of lcm(5,14) = 70. Its size is $3$.
Subtracting the overlap once gives 43 + 15 - 3 = \boxed{55}.<|endoftext|>
~~~

### 优化与极值

~~~text
Problem:
For positive reals x and y with x+y=12, minimize 81/x + 9/y.

Solution:
In the Cauchy bound the sum of the positive square roots of the numerators is $12$.
Equality requires x and y proportional to those square roots. The constraint therefore gives x = $9$.
Subtracting this from the fixed sum gives y = $3$.
The lower bound (9+3)^2/12 is attained, so the minimum is \boxed{12}.<|endoftext|>
~~~

### 几何构造与解析转化

~~~text
Problem:
A chord of a circle has length 10. The center is 18 units from the chord. Find the square of the radius.

Solution:
Drop a perpendicular from the center. It bisects the chord, so the half-length is $5$.
The other leg of the resulting right triangle has squared length $324$.
By Pythagoras the squared hypotenuse is 5^2 + 324 = \boxed{349}.<|endoftext|>
~~~
