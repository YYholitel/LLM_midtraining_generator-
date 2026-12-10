# 数学状态选择首轮对照

主指标为无策略提示下的有效下一步率。题目与当前状态相同，待检验的是中训数据会否提高模型自主选出数学上有效、能推进当前任务的下一步。已封版的数学与跨域裁判提供终值验真。终值通过与中间选择分别留证。CPU 烟测使用参考程序和一条既有提示引导修复，覆盖接口与数据格式。

## 运行与产物

从项目根目录运行 `python -B -m baseline_pipeline.smoke --project . --output <新建的输出目录>`。输出目录应位于数据盘、临时目录或 `baseline_pipeline/`。脚本使用只读输入，训练和正式测试留出分别保存。

| 文件 | 用途 |
| --- | --- |
| `smoke.py` | 确认裁判冻结配置、加载留出黑名单、构造四分支真值联调样例、复用 `corpus_v1` 入库和 Parquet 打包、导出生成请求与开发数据。 |
| `alignment.py` | 校验 200M 正式分片。逐文件复算 SHA-256，逐 Parquet 行核对总 token、文档边界和掩码后的 causal loss targets。 |
| `choice_eval.py` | 将题目与可见状态渲染为主评测输入。对盲评后的 0/1 判分按题聚合，输出组间配对差值、题目簇 bootstrap 区间及告知操作诊断。 |
| `sample_cpu.py` | 对一题两个开发状态运行原始 Qwen3-1.7B-Base 的无引导与有引导短采样。 |

## 首轮对照

| 组 | 数学构造 | 用于比较 |
| --- | --- | --- |
| B0 | 原始 Qwen3-1.7B-Base | 中训前选择能力和直接 DAPO 起点 |
| B2 | 同一基座按普通解题提示生成，终值等价且通过冻结裁判才保留 | 无显式策略指定的自生成正确解 |
| Pólya-adapted | 对同一题池按题型指定两个适用策略，终值通过后对策略执行证据另作盲审 | 多策略正确自生成的竞争对照 |
| Ours | `branch_decomp`、`branch_env`、`branch_solve`、`branch_self_verify` 保留状态、操作、反馈和来源 | 状态依赖的轨迹构造相对两种自生成处理的效果 |

Pólya-adapted 借鉴策略引导生成多个正确解的做法。这里沿用同一学生基座和题池，按题型固定策略指派，使用冻结的确定性终值裁判。策略遵循审核应依据解答中可定位的实做步骤，单独保留证据段与接受原因。B2 与适配组使用同一题池和两次采样槽位。正式评测两组均使用无策略提示。参考 [Mid-Training with Self-Generated Data Improves Reinforcement Learning in Language Models](https://arxiv.org/abs/2605.08472)。

三个中训组均为 200M，60M 共享 Replay。140M 推理池内图寻路和有限自动机各数据包保持不变，数学计划预算为 `140M − 图寻路 token − 有限自动机 token`。统一题池、题型配额、难度、训练配置、去污染与 packing。保持共享包的顺序和实际字节相同，按分组记录实际覆盖题数、逐题轨迹数、数学有效 token、生成/执行/验证耗时、生成 token 与 GPU 卡时。

正式对齐命令为 `python -B -m baseline_pipeline.alignment --data-root <MIDTRAIN_DATA_ROOT> --manifests <三组清单.json>`。清单顶层键为 `B2`、`Polya-adapted`、`Ours`。各组提供 `model`、`math_pool_sha256`、`training_config_sha256`、`hygiene_packing_sha256`、`math_trajectories_by_problem`、`math_production_cost` 和 `components`。组件为 `replay`、`graph_pathfinding`、`finite_automaton_execution`、`math`，分别记录 `files`、`sha256`、`tokens`、`loss_tokens`。组件 SHA-256 是按清单顺序串接各文件的 SHA-256 二进制摘要后再哈希。有效 loss 计数同时扣除环境观测和每篇文档的起始位置。当前没有可核验的正式三组清单。

## §5 评测

Ours 的采集和评测口径以 `ours_protocol_v1.json` 为冻结配置。顶层 `step_origin` 记录最终合格轨迹的来源，每一步在 `meta.steps` 显式记录来源。自主步骤还须有捕获的模型请求及空 `guidance`。接到验算指令后的成功为 `prompt_guided`，环境按流程自动复核为 `env_triggered`。文本进入 Parquet 后，用 `doc_ids` 回连原始 `CorpusRecord` 溯源 JSONL。未标明来源的记录不得靠 schema 的默认值计作自主。

正式 Ours 台账命令为 `python -B -m baseline_pipeline.ours_ledger --data-root <MIDTRAIN_DATA_ROOT> --manifests <三组清单.json> --lineage <数学溯源.jsonl> --cost-receipts <成本收据.jsonl>`。脚本自动从 Parquet 计算数学覆盖、每题不同轨迹数、掩码后 token 与 causal loss targets，并填入三组对齐校验。成本收据逐事件记录 `receipt_id`、`phase`（`generation` / `execution` / `verification`）、`device`、`wall_seconds`。GPU 记录 `gpu_cards`，生成记录 `input_tokens` 和 `output_tokens`。收据涵盖拒绝和重试，时间分子按各阶段事件累计。

模型只看到题面和当前进度，统一指令为「根据题目和当前进度，写出你接下来会做的一个具体操作，并说明它会得到什么。」评分依据是有无具体操作、操作及结果是否有效、当前状态下是否推进任务。允许等价路线。步骤名称、已经完成的步骤或只报终值均不通过。正式开发集需用盲评自由文本落实这条规则，记录分歧缘由并在独立测试前冻结。

| 题目与当前进度 | 可接受操作 | 应拒绝操作 |
| --- | --- | --- |
| 求实数方程 `sqrt(x+6)=x` 的全部解。已知 `x≥0`，还未平方。 | 保留 `x≥0` 并平方，得到 `x²−x−6=0`。给出等价因式分解也可。 | 只说「换元」或「验算」，直接报 `3`，平方后忽略非负约束。 |
| 同一题。已保留 `x≥0`，候选 `−2、3`，尚未验根。 | 用约束排除 `−2` 并说明约束下平方等价，或将两候选代回原式。 | 重复平方，给出 `{−2,3}`，只写「检查一下」。 |

配对先采无引导，再对同一状态另起独立请求给出有效操作，观察能否正确执行。主指标按题平均各状态的 0/1，各组固定同一状态面板，以题目为重抽样单位报告配对差值和区间。241 / 500 永久考场仅作最终整题评测和入库排除名单。

## §6 Baseline 与下游 DAPO

四组见上表。B1 延至第二阶段衡量纯通用 Replay，B3 衡量按卡时对齐的早剪，B4 做公开训练语料对照，B5 做等算力纯 DAPO 对照。DAPO 比较中训前后起点、相同生成 rollout-token 预算下各自相对起点的变化，以及达到共同目标的累计生成 token 数。动态采样剔除全对和全错组，使用 0.20 / 0.28 非对称裁剪、token 平均损失、超长整形与环境观测掩码。

## §7 扩展条件

先完成独立开发集校准，定稿并锁定正式状态测试。200M 是否扩量到 500M 由独立开发集的选择指标决定，同时核对通用能力变化、数据成本与终值表现。后续才扩到数 B 和 8B。

## §8 排期与结论口径

先对齐三组共享包和题池，补齐端到端事件及生成成本。再做 B0 开发抽查、200M 中训、正式状态测试，随后接 DAPO。现有历史裁判与剪枝结果及本轮 CPU 接口检查属于已观测证据。三个中训组的选择差值与 DAPO 曲线均待测。

Ours 高于 B2 且与 Pólya-adapted 的差值与预设等效界相容时，可以说明状态轨迹处理相对普通正确自生成有收益。相对策略多样化自生成的额外选择收益仍须检验。统计不显著只支持没有建立差异。选择指标持平时，单独报告成本下降或终值提升。无策略时失败且告知操作后成功的数据可描述为选择落后于执行。若只有经过提示的修复证据，记录为 `prompt_guided`。

## 720K 试验复现与下一轮对照

历史 720K 运行的采样预算、100 个训练题 ID、逐 slab 配比和数学文档摘要见 [运行清单](manifests/curation_720k.json)。两个调度均为 21.5% 总 Replay。两段档位为 8% 和 35%。三段档位为 8%、21.5% 和 35%。所有组共享 180K 符号域和 154.8K Replay tokens。历史 100 题面板上，B0、Ours-Raw 三段、Ours-Curated 两段、Ours-Curated 三段、B2-Clean 三段各做对 40、41、52、52、54 题。精洗收益属于该面板上的初步观察。两段和三段的差值及与 B2-Clean 的差值仍有较大不确定性。

从同一初始权重用固定 `--config`、`--seed` 和 `--ordered_shards` 运行 `python -m train_pipeline.run_midtrain`。用 `--shard_dir` 指向相应的 Parquet 目录。按文件名排序消费 slab。每个文件的行数须是每次更新覆盖的全局行数的整数倍。使用 `--stop_after_tokens` 在第一个满足目标的优化器边界停盘。同一目录使用 `--resume_from_checkpoint latest` 恢复。检查点含模型、优化器、各 rank RNG、游标、实际非 padding tokens 和 loss targets。另一路 `--continue_from_50m` 适用于具备完整状态的 50M 检查点和已核对不重叠的 150M 尾部。输入 corpus 指纹验证文件身份，文档零重叠仍需在打包时核对。

下一轮固定 Replay 与符号域文档及其位置、数学母题、长度桶、总 token 预算、训练超参和评测面板。主对照为 B2-Clean 与 Ours-Curated。机制对照使用 Ours-Curated 的同一组文本，只遮罩独立标注的自主选择操作 spans，保留相同的环境观察掩码。同步记录实际参与 loss 的 token 差；若要分离监督位置与监督量，再加等量非决策 spans 的掩码对照。旧 Parquet 的 `loss_mask_spans` 是环境观察掩码。缺少操作 spans 的原始文本须先回连溯源或补标后再做机制实验。所有新跑记录包括尝试与拒绝的生成用量，报告每条合格轨迹和每百万有效 loss token 的成本。

已认证的 50M 输入档可用 `python -m baseline_pipeline.audit_strict50 <strict50-inputs.tar> <inputs.sha256.json> <tokenizer.json> --export-dir <新目录>` 只读核账。它逐分片验 SHA，并核对 Replay、图和自动机的文档与 token 序列多重集合。清洗容量按 640、768 回答 tokens 分档，按完整文档计量。此容量针对已有 50M 快验分片内的样本。原始池的全量产能需要单独盘点。正式 Pólya 打包必须传入独立数学采样的 `--polya_math_path`。沿冻结协议生成后要保留策略遵循复核记录。

## 独立操作选择与执行评测

`python -m baseline_pipeline.osa_panel build <目录> --development` 生成 8 条不同模板的开发状态。省去 `--development` 生成四类各 25 母题、每题两个状态的候选。候选由 8 个参数化模板构成，报告初步区间时要标明这一点，最终应增加独立结构并盲审。用 `render --cases <cases.jsonl> --rubrics <rubrics.jsonl>` 分别导出无引导选择和给定操作执行的请求。模型请求只取输出行的 `prompt`，两条件独立采样。输出 JSONL 每条保留 `arm`、`condition`、`state_id` 和 `response`。

用 `blind --cases ... --rubrics ... --outputs ... --packets <盲审包> --key <映射>` 生成匿名包。盲审按 `review_id` 返回 `accept`（整数 0 或 1）及 `reason`，映射留在审稿者之外。无引导条件按当时所选操作是否具体、有效并推进任务判分，另记后续计算错因。给定操作条件核对执行结果。允许有数学依据的替代步骤。用 `score --cases ... --decisions <判定> --key ...` 汇总四类子能力、按母题聚合的配对差值及区间。有引导成功而无引导失败可作为配对诊断，仍要控制提示形式与执行任务难度。

用 `python -m corpus_v1.audit_overlap --source <标签> <输入.jsonl> <题面字段> --benchmark <标签> <考场.jsonl> <题面字段>` 复算输入 SHA-256、题面精确重复、模板哈希及去壳后的 13-gram。每种输入可重复传入。13-gram 覆盖达到默认 50% 会保留行号供人工复核。相似数学结构也会产生共享片段。正式公开评测采用固定来源与版本，并记录未获得的训练来源。
