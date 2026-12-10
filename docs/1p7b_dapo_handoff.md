# 代跑指令｜Qwen3-1.7B-Base 三臂 DAPO 对齐实验

你负责接续现有实验，交付可复核的 Ours-Raw RL 曲线和三臂对照。先核验并复用现有资产，执行预检、冒烟、训练、评测、落盘和核验，直到交付完成或出现明确的输入、权限或算力阻塞。

## 0. 接手时先读远端最近一轮

截至北京时间 **2026-12-05 13:54**，本轮可核验的最近训练是 **lihy 上 B2 @ 50M → DAPO**。启动器及 4 个训练 rank 均在运行，最新落盘为 **141 次有效更新、2,081 轮、66,592 条 rollout、32,967,575 个生成 tokens**。最新完整可恢复目录是 `/data/lihy/tmp/stage2d-1204-dapo-3090/runs/B2/full_step_0100/`，已核对 DCP 元数据和 4 个 rank 状态。141 是日志步数，恢复以已完整落盘的断点为准。

首 5 次更新平均 **7.54 分钟/步**，已经触发原来的慢速门禁。让 B2 按现有进程继续到 **150 次更新存盘停点**，检查 150 断点、训练遥测和评测是否完整。保持现有作业继续，不从旧断点开第二份 B2。进程意外退出时只从最新完整断点考虑恢复，并核对已获准的运行上限。

lihy 本轮仅有 B2 DAPO，Ours 暂无同轮 RL 曲线。TI-ONE 当前状态查询返回 `AuthFailure.SecretIdNotFound`，CFS 候选权重须通过有权限的用户环境实读核准。下节的 Ours 优先级指下一项缺失实验，当前 B2 仍按原停点运行。

最近 B2 的固定 32 题探针实测如下。观察点仅供同题对齐，峰值出现后有回落。

| 实际更新 | 累计生成 tokens | 通过数 |
| ---: | ---: | ---: |
| 0 | 0 | 19/32 |
| 25 | 5,197,969 | 21/32 |
| 50 | 10,526,174 | 22/32 |
| 75 | 15,862,538 | 21/32 |
| 100 | 21,470,148 | 28/32 |
| 125 | 28,229,862 | 22/32 |

## 1. 先跑什么

| 顺序 | 实验臂 | RL 起点 | 执行要求 |
| --- | --- | --- | --- |
| 1 | Ours-Raw + DAPO | 同一批 50M 对照实验的 Ours-Raw 检查点 | 找到原始权重并验证身份，优先补齐这条缺失的曲线。 |
| 并行核账 | B2 + DAPO | 已落盘的 B2 @ 50M | 读现有进程、日志和断点。已有有效结果直接复用。按原停点策略处理，避免重复提交。 |
| 2 | B0 + DAPO | 同版 Qwen3-1.7B-Base | 最后补直接 RL 对照。lihy 的基座目录为 `/data/lihy/tmp/stage2c-strict50-1202-lihy-v1/data/Qwen3-1.7B-Base`，运行前核对基座版本及 tokenizer。 |

先交付 Ours 第 5 次有效更新测速和第 25 次更新固定探针。三臂收口前，暂缓 200M 续训、Pólya、扩模型和新数据生成。现有 741 题永久考场仅用作防污染核验，本轮出分使用冻结开发集和独立 RL 探针。

## 2. 代码与资产核对

- GitHub 仓库为 [YYholitel/Meta-scaling-verifier-](https://github.com/YYholitel/Meta-scaling-verifier-)。2026-12-05 核实远端 `main` 为 `b85e64223f412c1a4fe338ecdd7f717477ed273e`。在隔离 checkout 记录实际 Git SHA、运行包及关键文件 SHA-256、环境版本和启动参数。尊重当前仓库的多窗口写隔离，训练产物放在获准的运行目录。
- **对齐用的是 B2 实际运行包。** 仓库入口为 `rl_pipeline/run_dapo.py`，公开 CLI 提供 `--selfcheck_cpu`、`--smoke_train_loop` 和 `--eval_dev_states_only`。lihy 的 B2 使用了额外的 rank 同步、按实际更新调度、CPU EMA 和完整断点逻辑。优先复用 `/data/lihy/tmp/stage2d-1204-dapo-3090/lihy_dapo_bundle_v1.tar.gz`，SHA-256 为 `96718f6cc9a4aceb18b8b0ae1b9c11360931736761d188087a3303118091b62c`。运行包中的 `rl_pipeline/run_dapo.py` SHA-256 为 `5439d47fd83d5da21b998bf45e38b778be221bd07c3d21e393dbed1f221ce6b2`。已有 launcher 位于同一远端根目录的 `launcher/launch.py`。它为 lihy 四卡写死拓扑，迁移到 H20 时用独立适配启动器调用同一 `run_distributed_dapo`，记录差异。
- **Ours 检查点先做来源核验。** CFS 候选为 `/mnt/cfs-omni/lhy/mtt/data/stage2d-dapo-ours50-1203-v1/`。先找对应 `ready.json`、原始 50M 训练与评测收据，核对 arm、实训 token 数、基座版本和权重哈希。跨机器只同步 DAPO 起跑所需的 HF 权重、配置及 tokenizer，持久化 checksum 收据，用 `from_pretrained` 验证能加载。lihy 中另一次 Ours 中训日志仅走到 8/48 步、8,359,709 tokens；该运行目录无法提供完整 50M 权重。
- **B2 可读检查点**为 `/data/lihy/tmp/stage2c-strict50-1202-lihy-v1/runs/single3090-v1/B2/midtrain/training_checkpoints/step-00000048-tokens-000050000000`。已确认中训 50,000,000 个 packed tokens。B2 的 DAPO 日志与断点在 `/data/lihy/tmp/stage2d-1204-dapo-3090/runs/B2/`。
- **遇到权重或权限阻塞**，用当前有权限的 mtt 环境只读核实已有任务与 CFS 收据，并行完成其余预检。交代缺少的具体文件或权限。若确认无可用 Ours 50M 权重，但正式 `ours_raw_50M` 分片与原始配置可读，把复跑 50M 作为单独阶段按原口径执行，并用新 run ID 重评 16 状态；用新测分数替换该复跑臂的起点，历史分数保留原 run 归属。复跑需使用已获准的算力额度。
- **算力**按本轮实际授权分配。lihy 仅用已授权且空闲的 RTX 3090 `CUDA_VISIBLE_DEVICES=1,2,5,6`，用独立 tmux 会话。H20 走用户指定的新版 `mtt-gpu.skill` 和本人账号。核对所获卡数、作业 ID、日志和使用范围。保留其他进程和现有实验产物。

## 3. 冻结 RL 题池、验证器与评测

1. 原池位于 `/mnt/cfs-omni/lhy/mtt/data/stage2d-200m-1203-v1/rl_prompts_pool.jsonl`，lihy 已有副本 `/data/lihy/tmp/stage2d-1204-dapo-3090/data/rl_prompts_pool.jsonl`。共 24,597 条，原池 SHA-256 为 `9e9940931f7b0bb00afbc82cb33cdf27d2097b6d7dbc57985856f0975f384b01`。实际开跑复用 B2 的 `ordered_rl_prompts.jsonl`，SHA-256 为 `2d8a81f9e47e6f0794745763f8cbe7054bb0851e554653d780905c7d8dbfdbb4`。**前 32 条为固定探针，余下 24,565 条用于采样。** 核对有序 ID、探针与训练交集、上游隔离审计。既有 MATH-500 核验的规范化题面、核心题面及 13-gram 候选交集均为 0。其余项目分别注明是否核实。
2. 数学用冻结的 `menv_v2/verifier.py` 二元裁决，图寻路／自动机用冻结 `sources/` 确定性裁决。CPU 先跑正、负样本，校验同一输出三臂得分相同。训练输入只含题面及统一答题提示。保存二元正确标志与含超长惩罚的 shaping reward 两列。
3. 主评测使用 `baseline_pilot/baseline_freeze_v1.json`、`baseline_pilot/dev_states.json` 和 `rl_pipeline/state_eval_interface.py` 的冻结契约。验证原始字节哈希，保持 8 道母题／16 个状态、greedy、`max_new_tokens=384`、固定提示，输入限定为题目和当前状态。无策略主指标与告知操作诊断分别报告。评测入口产生的原始 responses 需按冻结 rubric 判分并保存逐状态判分理由；不要把生成完 16 条当作出分。
4. 主指标同时报告状态数 `x/16`、按 8 道母题聚合的有效下一步率、逐题配对差及按母题重采样的不确定性。动作 token loss 为冻结参考动作的 teacher-forced NLL 按参考动作 token 加权，输出熵按实际生成 tokens 加权。引用 `stage2d_eval.py` 的已用计算口径。**RL 固定 32 题探针准确率与 16 状态的有效下一步率分别落表。**

## 4. 固定 DAPO 配置与停点

与既有 B2 对齐以下参数。先打印真实解析值并与日志逐项核对。

| 项目 | 配置 |
| --- | --- |
| 起始随机种子 | 42；保存各 rank RNG，复跑使用同一题序和探针 |
| 采样 | 每题 8 条，temperature 1.0，top-p 0.95，最长 1024 tokens |
| Dynamic Sampling | 排除全对、全错及零方差组；每次更新固定集齐全局 32 个有效组；所有 rank 一致进入更新、评测及退出 |
| 策略更新 | FSDP、BF16、gradient checkpointing、policy microbatch 2、PPO epoch 1 |
| Optimizer | AdamW、weight decay 0.01、peak LR 1e-6、min LR 1e-7，前 15 次有效更新 warmup，后按有效更新步余弦退火 |
| DAPO / 稳定性 | Clip-Higher [0.80, 1.28]，Token-Level PG，超长缓冲 768–1024 tokens、最大惩罚 -1，env_obs 掩码，梯度裁剪 1.0，CPU EMA decay 0.99 |
| 节点 | 每 25 个有效更新跑同一 32 题探针，每 50 个有效更新保存完整可续训断点 |

- 先跑多 rank 正常及“一 rank 无有效组”回归，核对集体通信同步、全局 32 组、掩码梯度为 0、计数单调和断点恢复。用真权重冒烟并在第 5 次有效更新报告平均耗时、峰值显存、有效更新／采样轮数。
- 优先复用与 B2 相同的 FSDP 在线 rollout。若改 vLLM，须验证每次 rollout 的策略版本与本轮训练使用的版本对齐，并在记录里标注，否则独立报告其结果。
- **300 指实际梯度更新数。** 既有 lihy launcher 使用 `step_limit_only=True`，其日志中的 50M 是对齐采样预算。保持原口径并把 50M 单独作为对照读数。若当前授权只到 50M rollout 或更早的有效步数，在授权边界存盘；未达 300 就报实际步数与停止原因。前 5 次更新的平均耗时超过 2.5 分钟时，沿用 150 步存盘停点，后续续跑按授权执行。保持同一 LR 日程，恢复时核对原 optimizer、EMA、LR、RNG、题序游标、累计 tokens 和更新步。
- **按同采样成本和同步数分别对比。** 预先锁定累计 10M／25M／50M 生成 tokens 的对照节点，以及 0／25／50／100／150／300 有效更新节点。旧臂缺少准确节点时，用预算内最近一次真实评测并列出实际 tokens，缺失的标 N/A。同时报达到同一预登记探针目标（80%，32 题中至少 26 题）的首个已测节点，并标明为离散观测；若后续回落，单独记录。切勿用峰值代表最终性能。
- 计入全部 rollout 的生成 tokens，包括被丢弃的组、超长输出与未用于更新的额外采样。CUDA 活跃时长、卡数、墙钟用时分开记，便于核算 GPU 卡时。

## 5. 落盘与最终交付

统一在本次运行根目录下按 arm 分开落盘，追加 `experiments/EXPERIMENT_LOG.md` 和 `experiments/ledger.jsonl`。每条记录包含北京时间、run_id、Git/运行包 SHA、检查点和题池哈希、配置、卡型与卡数、有效更新与生成 tokens、对应曲线和评测路径。至少交付：

1. **三臂总表**，每臂列零步 32 题探针、同 rollout-token 预算的增量、达到共同目标的观测成本，及 RL 前后 16 状态主指标、动作 NLL、输出熵。注明实际停止原因和缺测。
2. **真正的 RL 曲线 PNG + 原始 JSONL/CSV**。两种横轴分别为实际更新步和累计 rollout tokens。画原始通过率、平均 shaping reward、policy loss（含对应平滑口径）、策略熵、有效更新率，并标记真实探针评测点。另报学习率、梯度范数、超长比例、采样条数与过滤比例。
3. **逐步日志与原文**。每轮落盘 `rollout_step`、`actual_update_steps`、是否跳过及原因、多个过滤计数、reward、loss、entropy、LR、grad norm、累计条数、累计生成 tokens、耗时。未更新时不可填造 loss 或 grad norm。每臂选至少一条正确、一条失败 rollout，保留完整题面、原始输出与裁判记录。附 16 状态逐题输出与判分。
4. **检查点和复现信息**。提供绝对路径、作业 ID、断点恢复命令、运行包哈希、环境版本和实际节点配置。报告分别解释起点差异与 RL 增量；同预算下对照充分时再讨论采样效率。

历史 50M 开发集曾汇报 B0 7/16、B2 10/16、Ours-Raw 11/16。执行时以各臂的实际权重、评测原文和判分清单核账。Ours 的 DAPO 要单独汇报真实逐步记录。
