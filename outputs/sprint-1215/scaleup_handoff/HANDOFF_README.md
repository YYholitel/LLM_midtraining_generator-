# Sprint-1215 Scale-Up 算力交接

北京时间 **2026-12-15 15:23:07**。本交接核对已落盘训练输入和回流来源。后续实验的配置、授权卡位和结果分别以实际运行回执登记。

## 已验收训练输入

根目录为 /data/lihy/tmp/sprint-1215/wsd_scaling_50m/packed/。正式配对使用 **Ours-WSD** 和 **ExternalRef-fineweb**。两臂各有 **50,331,648 主干 tokens**、**9,109,504 退火 tokens**，全长节点各 **59,441,152 tokens**。同一退火流按节点取不同长度前缀，分叉复用的前缀应另记算力工时。

| 实验臂 | 正式清单文件 | SHA-256 |
| --- | --- | --- |
| Ours-WSD | packed/Ours-WSD/manifest.json | 9a900ba69417f8956e0b25ddf8ba830f2d7e147f9495f916044f81a957779ec2 |
| ExternalRef | packed/ExternalRef-fineweb/manifest.json | 7858fdacb6aa9ff7a467ef81ce2d656cd27ace54927bab49d32878414be653a5 |

同目录的 **SHARD_MANIFEST.json** 列出每个 Parquet 的绝对路径、文件 SHA-256、窗口数、步区间、来源实测 tokens 及 readback 回执。使用 2,048 token 满窗、EOS 151643、文档内注意力和文档起点 loss mask。先核对 manifest、readback、tokenizer 及各文件的 SHA-256，再按表中顺序加载。

| 实验臂 | 流 | 文件名 | 步区间 | tokens |
| --- | --- | --- | --- | ---: |
| Ours-WSD | trunk | trunk_0000_0256.parquet | 0–256 | 16,777,216 |
| Ours-WSD | trunk | trunk_0256_0512.parquet | 256–512 | 16,777,216 |
| Ours-WSD | trunk | trunk_0512_0768.parquet | 512–768 | 16,777,216 |
| Ours-WSD | decay | decay_0000_0003.parquet | 0–3 | 196,608 |
| Ours-WSD | decay | decay_0003_0009.parquet | 3–9 | 393,216 |
| Ours-WSD | decay | decay_0009_0029.parquet | 9–29 | 1,310,720 |
| Ours-WSD | decay | decay_0029_0087.parquet | 29–87 | 3,801,088 |
| Ours-WSD | decay | decay_0087_0139.parquet | 87–139 | 3,407,872 |
| ExternalRef-fineweb | trunk | trunk_0000_0016.parquet | 0–16 | 1,048,576 |
| ExternalRef-fineweb | trunk | trunk_0016_0160.parquet | 16–160 | 9,437,184 |
| ExternalRef-fineweb | trunk | trunk_0160_0768.parquet | 160–768 | 39,845,888 |
| ExternalRef-fineweb | decay | decay_0000_0003.parquet | 0–3 | 196,608 |
| ExternalRef-fineweb | decay | decay_0003_0029.parquet | 3–29 | 1,703,936 |
| ExternalRef-fineweb | decay | decay_0029_0139.parquet | 29–139 | 7,208,960 |

| 实验臂 | 流 | 来源 | tokens | 流内占比 |
| --- | --- | --- | ---: | ---: |
| Ours-WSD | trunk | replay | 14,260,633 | 28.33% |
| Ours-WSD | trunk | ours_cpu | 13,991,895 | 27.80% |
| Ours-WSD | trunk | ours | 8,867,062 | 17.62% |
| Ours-WSD | trunk | historical_backflow | 12,034,534 | 23.91% |
| Ours-WSD | trunk | backflow | 1,177,524 | 2.34% |
| Ours-WSD | decay | replay | 3,643,802 | 40.00% |
| Ours-WSD | decay | ours | 5,119,359 | 56.20% |
| Ours-WSD | decay | ours_cpu | 346,343 | 3.80% |
| ExternalRef-fineweb | trunk | external | 40,265,318 | 80.00% |
| ExternalRef-fineweb | trunk | replay | 10,066,330 | 20.00% |
| ExternalRef-fineweb | decay | external | 5,465,702 | 60.00% |
| ExternalRef-fineweb | decay | replay | 3,643,802 | 40.00% |

## 飞轮回流台账

核验输入 **783 条 / 179 题**，与 1,361 条冻结评测题的规范化题面、模板或内嵌题面命中均为 **0**。原生成、逐条判分及 3–6/8 来源组逐项对齐。

- 已在 Ours-WSD 主干的回流共有 **577 条 / 154 题 / 295,849 tokens**。所用采样 ID 与正文哈希同退火、历史回流及其他正式输入核验无重复。
- 本次补充候选池新增 **0 条 / 0 tokens**，其他池中的重复副本 **0 条**。同题的不同合格推导保留独立文档身份。
- 隔离 **206 条**。装框规范 110 条、重复推导 70 条、长度 / EOS 10 条、对话或角色残留 7 条、选项残留 6 条、工具痕迹 3 条。剥壳后内容变化 0 条，删除完整围栏 0 个。未达门禁的记录见逐条审计。


放行轨迹属于训练回流，1,361 条冻结样本属于评测。原飞轮按照同题八次采样中终值通过 3–6 次筛选。历史回流按照同题同分支八次采样中剪枝器和裁判联合放行 3–6 次筛选。报告分别记录两种分母与通过口径。正式回流的可追溯 ID 在 Ours-WSD 的 provenance.jsonl 内，增量候选由 SHARD_MANIFEST.json 单独登记。

## 模板 1 · 稳定化与 WSD

**问题**　固定语料、基座和实际 token 预算时，稳定的小学习率配置和 WSD 分叉能否提高同预算表现，并降低梯度波动？

- 使用 Qwen3-1.7B-Base 同一份权重与 tokenizer。1M 已验证的稳定化配置为 BF16、gradient checkpointing、seq_len 2,048、microbatch 1、global batch 16 序列、32 更新、warmup 4、peak LR 5e-6、尾部 1e-6，裁剪范数 1.0。Scale-Up 之前记录所选的峰值学习率、预热 tokens 与放行回执。
- 现有 WSD 入口使用 2 卡 DDP、global batch 32 序列、65,536 tokens/更新，按 seed 42 固定数据顺序和 RNG。热身按锁定的 **warmup tokens** 换算步数，主干保持峰值学习率，每个分叉余弦退火至峰值的 10%。主干节点保存模型、优化器与每 rank RNG；分叉从该状态续训，分叉结束恢复主干。更换并行拓扑时保持全局 batch tokens 和序列顺序，记录实际吞吐、峰值显存、卡时及恢复测试。
- 对照设置同语料、同种子、同 token 的常规一次性 cosine 与 WSD 分叉。在独立开发集固定方案，再用冻结最终考场报告同题配对结果。分开记录训练 loss、裁剪前梯度范数、吞吐和每节点评测。将实际消耗的主干加尾段 tokens 用作模型横轴，将各分叉重复计算计入项目成本。

| 主干步 | 主干 tokens | 退火步 | 节点合计 tokens | 同预算双臂 |
| ---: | ---: | ---: | ---: | --- |
| 16 | 1,048,576 | 3 | 1,245,184 | 是 |
| 48 | 3,145,728 | 9 | 3,735,552 | 仅 Ours-WSD |
| 160 | 10,485,760 | 29 | 12,386,304 | 是 |
| 480 | 31,457,280 | 87 | 37,158,912 | 仅 Ours-WSD |
| 768 | 50,331,648 | 139 | 59,441,152 | 是 |

## 模板 2 · 四维元推理

**问题**　中训是否改变自主选步、错误监测、无提示自纠错及追加计算的收益？

| 指标 | 配对设计及输出字段 |
| --- | --- |
| M_ctrl | 同一状态分别做无提示选步、明确给出一种有效操作后的执行。M_ctrl = P(无提示成功 ∣ 引导执行成功)。保存 problem_id、state_id、unguided_ok、guided_exec_ok，报告两种原始成功率与分母。 |
| M_mon | 对同一中间步骤匹配正确版和注入单处错误的版本，随机展示，记录 has_error、predicts_error、prob_error。M_mon = (F1 + AUROC)/2，同时报告 Brier、假阳性及假阴性。 |
| M_corr | 同一初答后追加统一的中性复审句，保存 first_correct、second_correct 与 neutral_self_check。分别报告错变对 P(W→R) 和对变错 P(R→W)，M_corr = (1 + P(W→R) − P(R→W))/2。 |
| M_comp / VoC | 同题独立运行 1,024 与 2,048 预算。VoC 为两档正确率差，保留新做对、转错、截断和实际生成长度。以冻结难度对 2,048 预算生成长度求 Spearman ρ，M_comp = ½[(ρ+1)/2 + (VoC+1)/2]。报告难度定义、样本数、ρ 和 VoC。 |

所有臂使用相同题面、评分版本、温度及随机种子。区间按题目配对 Bootstrap，同题多状态以母题聚合。四轴都有观测后再算算术及调和 MRI；缺失结果保留 PENDING。现有 77 题双预算面板与主考场和 RL 池隔离，正式外部分数使用 1,241 题只读考场。

## 模板 3 · 持续训练、Replay 与长链

**问题**　增大预算后，收益来自阶段顺序、Replay 总比例还是保留长推导？基线的终值表现与通用能力分别如何变化？

- 固定语料文档、有效监督 token 和基座，比较三段有序与同一份序列全局打乱。现有 Ours-WSD 主干 Replay 为 **15% → 30% → 40%**，尾段 **40%**。独立做总 Replay 比例的对照时固定调度。独立做长链对照时固定题池、生成配置、数学与 Replay 配额；保长臂保护 768–1,024 token 完整解答，另一臂从同题正确短解选样，报告有效 loss tokens、复用轮数与题覆盖。
- 按 **0、1.245M、3.736M、12.386M、37.159M、59.441M** 的实际节点预算记录学习曲线。其中 1.245M、12.386M、59.441M 有当前双臂同预算对照，其余是 Ours-WSD 中间节点。后续新预算测相同 200 题探针、77 题双预算、通用保持率和最终 1,241 题；每节点报告 Pass@1、Pass@16、PASSUNTIL、围栏率、VoC 和配对区间。
- 运行账本至少记录 run_id、代码 SHA、权重与 manifest SHA、配方、卡型和卡数、seed、实际非填充与 loss tokens、每阶段来源占比、训练与生成卡时、检查点路径、原始逐题日志。拟合 Scaling 只纳入实际测量的节点，并与同预算基线比较。现有分片用于已经验收的预算，新增规模使用另行验收的语料清单。
