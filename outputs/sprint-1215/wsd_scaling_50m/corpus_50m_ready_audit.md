# Iter-2B 语料就绪审计

更新时间（北京时间）2026-12-15 14:05:14

| 扫描池 | 状态 | 已留存 tokens |
| --- | --- | ---: |
| internal | AUDITED | 27,833,966 |
| external | AUDITED | 44,972,233 |
| external_extra | AUDITED | 22,071,095 |
| replay | AUDITED | 24,020,307 |

留存 token 是候选文档容量。正式流须经过全局去重、精确配额、完整文档打包和 Parquet 回读。
使用 1,361 条冻结考题的字节哈希、规范化题面与嵌入题面筛查。网页源和 Replay 另过 13-gram 检查。

| Ours 来源 | 文档 | 唯一题面 | tokens | 768–1,024 token 长回答 |
| --- | ---: | ---: | ---: | ---: |
| backflow_math | 2,197 | 1,346 | 1,173,812 | 121 |
| backflow_symbolic | 8 | 5 | 3,712 | 0 |
| ours_math | 55,154 | 13,655 | 26,594,243 | 3,721 |
| ours_symbolic | 128 | 128 | 62,199 | 0 |
近期飞轮追加通过本轮筛查 577 条，295,849 tokens。

历史 Ours 单列。还原 180,000 次请求，核对 76,343 条留存，同题同分支按八次分组，保留联合放行 3–6 条的组。清洗复判通过 22,326 篇，共 13,157,110 tokens。
早剪请求缺终值，联合放行率包含剪枝和终值验证。原飞轮的 3/8–6/8 按终值命中率统计。入选历史文档从主池及退火池扣除。
新题来自十类参数化构造，分属组合、几何和优化。题面数量不能代表独立解题方法数量。

按候选配比核对来源容量，实际入选量见分片表。
| Ours 规格 | 回流需求 | 现有回流上限 | 至少还缺 |
| --- | ---: | ---: | ---: |
| 10M Mix-A | 3,145,728 | 14,334,634 | 0 |
| 10M Mix-B-1M | 2,752,512 | 14,334,634 | 0 |
| 50M 候选配比 | 13,212,058 | 14,334,634 | 0 |

ExternalRef 数学跨文件去重后 66,683,869 tokens，154,912 条文档，重复文档 924 条。
ExternalRef Parquet 主干与退火分片均已逐段回读核对 token 数，清单 `/data/lihy/tmp/sprint-1215/wsd_scaling_50m/packed/ExternalRef-fineweb/manifest.json`。训练用 Replay 全部来自已校验的固定版本 FineWeb-Edu 分片。

## 逐文档 Parquet 回读

| 实验臂 | 流 | 来源 | tokens |
| --- | --- | --- | ---: |
| Ours-WSD | trunk | ours_cpu | 13,991,895 |
| Ours-WSD | trunk | historical_backflow | 12,034,534 |
| Ours-WSD | trunk | replay | 14,260,633 |
| Ours-WSD | trunk | ours | 8,867,062 |
| Ours-WSD | trunk | backflow | 1,177,524 |
| Ours-WSD | decay | ours | 5,119,359 |
| Ours-WSD | decay | replay | 3,643,802 |
| Ours-WSD | decay | ours_cpu | 346,343 |
| ExternalRef-fineweb | trunk | external | 40,265,318 |
| ExternalRef-fineweb | trunk | replay | 10,066,330 |
| ExternalRef-fineweb | decay | external | 5,465,702 |
| ExternalRef-fineweb | decay | replay | 3,643,802 |

Ours-WSD 复核 207,034 篇，主干与退火合并去重。重复 0，评测题命中 0，工具围栏 0，选择题标记 0。清单 SHA-256 为 9a900ba69417f8956e0b25ddf8ba830f2d7e147f9495f916044f81a957779ec2。

历史回流实选 20,424 篇，原回流实选 2,205 篇。同一臂内同时按采样 ID 和规范化全文哈希验重。两种回流与主池、退火池的文档交集均为 0。同题不同推导可以保留。

ExternalRef-fineweb 复核 141,352 篇，主干与退火合并去重。重复 0，评测题命中 0，工具围栏 0，选择题标记 0。清单 SHA-256 为 7858fdacb6aa9ff7a467ef81ce2d656cd27ace54927bab49d32878414be653a5。

两臂各 50,331,648 主干 tokens 和 9,109,504 独立退火 tokens 已回读，语料缺口为 0。五个退火分叉使用同一独立尾段的不同长度前缀。两臂 Replay 同源，按各自配比选取。

Iter-2A 联合门禁回执待产出，Mix-Best 与 peak_lr 待锁定。
DAPO 公平性回执标记为 `READY_FAIR_MATCHED`。

## WSD 节点预算

| 主干步 | 主干 tokens | 退火步 | 退火 tokens | 节点实际总 tokens |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1,048,576 | 3 | 196,608 | 1,245,184 |
| 48 | 3,145,728 | 9 | 589,824 | 3,735,552 |
| 160 | 10,485,760 | 29 | 1,900,544 | 12,386,304 |
| 480 | 31,457,280 | 87 | 5,701,632 | 37,158,912 |
| 768 | 50,331,648 | 139 | 9,109,504 | 59,441,152 |

ExternalRef 主干配额为数学 40,265,318、Replay 10,066,330。等预算退火另留数学 5,465,702、Replay 3,643,802。
对照组按相同主干步及退火步记账。尾段实际总 token 用作 Scaling 横轴。

<!-- scaleup-flywheel-start -->

## 783 条飞轮复核与 Scale-Up 交接

更新时间（北京时间）2026-12-15 15:23:07

核验输入 **783 条 / 179 题**，与 1,361 条冻结评测题的规范化题面、模板或内嵌题面命中均为 **0**。原生成、逐条判分及 3–6/8 来源组逐项对齐。

- 已在 Ours-WSD 主干的回流共有 **577 条 / 154 题 / 295,849 tokens**。所用采样 ID 与正文哈希同退火、历史回流及其他正式输入核验无重复。
- 本次补充候选池新增 **0 条 / 0 tokens**，其他池中的重复副本 **0 条**。同题的不同合格推导保留独立文档身份。
- 隔离 **206 条**。装框规范 110 条、重复推导 70 条、长度 / EOS 10 条、对话或角色残留 7 条、选项残留 6 条、工具痕迹 3 条。剥壳后内容变化 0 条，删除完整围栏 0 个。未达门禁的记录见逐条审计。

当前每臂可直接消费 **59,441,152 tokens**，由 **50,331,648 主干**和 **9,109,504 退火**组成。两臂分开执行时共计 **118,882,304 tokens**，按实验臂分别计数。候选池容量单列。本批已入库飞轮占 Ours-WSD 主干 **0.59%**，占主干原回流 **25.12%**。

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

逐文件 SHA、节点预算、逐条审计索引与后续实验设计见 `/data/lihy/tmp/sprint-1215/scaleup_handoff`。

<!-- scaleup-flywheel-end -->
