# 项目状态

更新日期为 2026-11-29（北京时间）。

## 项目核心主轴

构建一套**数据低成本（便宜）、跨领域可迁徙、可平滑 Scale** 的可验证 Mid-training 与下游 **DAPO** 流水线：通过程序化异构环境 + 分层轻量过滤压低单位有效 Token 成本，以 5 分支物理独立语料（含轻量环境交互与 30% 通用 Replay 防**单向遗忘**）完成等 Token 中训练，再接入下游 **DAPO** 抬高推理与 Scaling 上限。

## 冻结基线

| 范围 | 已冻结提交 | 冻结内容 |
| --- | --- | --- |
| Stage 1–2 数学 | [`7fb4210346d42f200a22abaf323b595995e267bb`](https://github.com/YYholitel/Meta-scaling-verifier-/commit/7fb4210346d42f200a22abaf323b595995e267bb) | `verifier_v1.0`（60 条人工门禁 Precision 97.22% / FNR 0.00%，Layer 3 误杀 0/3，`verifier.frozen: true`），46 条 Family B 中性提示复审，241 条永久留出与 724 条训练候选，模板哈希交集为 0。 |
| Reasoning Core `sources/` | [`164aa1f6cb162678e2e3074bab8e097e4a15b127`](https://github.com/YYholitel/Meta-scaling-verifier-/commit/164aa1f6cb162678e2e3074bab8e097e4a15b127) | `graph_pathfinding` 与 `finite_automaton_execution` 各 250 道永久留出题，共 500 道（纯 CPU 602 题/秒，正负自检 500/500 全过）。模板哈希与训练侧及 241 道数学留出的交集为 0。 |
| Step 3A 分层剪枝 `pruner_v1.0` | [`abbad58299c3443c957797207620a6a341ec194a`](https://github.com/YYholitel/Meta-scaling-verifier-/commit/abbad58299c3443c957797207620a6a341ec194a) | 冻结分层过滤架构、可复用提取器 `pruning_pipeline/extractors.py`（图寻路/自动机边缘区 `difficulty=0.10` 可解析率 77% / 93%，通过率 32% / 29%）及三域混训消融归档 `ablation_multidomain_probe/`。 |

两套永久留出（241 数学 + 500 跨域）均仅供最终只读评估与入库防污染黑名单，严禁进入任何训练或阈值校准。

## 六窗口写隔离与职责边界

1. **Gemini 网页（总控）**：负责路线决策、验收与指令编排，不直接改码。
2. **Codex 1（`数据验证和修理清`）**：独占 `pruning_pipeline/`，已完成分层版 `pruner_v1.0` 4/4 纯 CPU 自检，退出本地调参阶段。
3. **Codex 2（`opening core`）**：独占 `sources/`，已完成双域接入与 500 题跨域考场封版（`164aa1f6`），纯 CPU 待命。
4. **Codex 3（`验证跑数据的可信性*阶`）**：独占审计报告、`PROJECT_STATE.md` 与 `CHANGELOG.md`，唯一 `scripts/git_sync.py` 封版推送出口，纯 CPU。
5. **Antigravity 1（已启用）**：独占 `corpus_v1/`，已完成 5 级数据入库引擎纯 CPU 对抗干跑（20/20 脏样本拦截、Packing 利用率 98.41%、5 分支误差 ≤0.023%），推进 Step 3D 数据放入与分片构建脚本。
6. **Antigravity 2（已启用）**：独占 `train_pipeline/` 与 `rl_pipeline/`，负责等 Token Baseline Mid-training 与下游 **DAPO** 训练栈。

## `pruner_v1.0` 冻结规格与消融发现

经三域实证测出冻结 `Qwen3-1.7B-Base` 隐状态的可观测性领域梯度（完整轨迹 AUROC：数学 `0.9257` / 图寻路 `0.8216` / 有限自动机 `0.5505`），且边缘区符号域 58%–71% 正确作答在 256 token 前已结束；据此停止多域联合探针调参，冻结为**低成本、零重训迁徙的分层过滤方案**：

1. **数学域（默认连续推理）**：锁定冻结骨干 + 单域线性头 `pruning_head_v1.npz`，256-token 截断阈值 `0.264474`；历史验证完整 AUROC `0.9257`、Precision `93.56%`、256-token 误剪率 `4.33%`、实测 Token 节省 `9.00%`（占零误剪 Oracle 上限 `15.65%` 的 `57.5%`）。
2. **跨域符号域（`graph_pathfinding`、`finite_automaton_execution` 及后续 `Reasoning Core` 域）**：采用零骨干加载的纯 CPU 结构/长度熔断 `check_circuit_breaker`（连续重复 N-gram 死循环截断 + 边缘区长度封顶：图寻路 `640` / 自动机 `512` / 默认 `640` tokens），幸存轨迹由纯 CPU 确定性求解器做二元终判。
3. **接口硬解耦**：`pruner.py` 仅接收纯文本 `(prompt, text)`，零求解器导入依赖；三域混训权重与报告已归档至 `pruning_pipeline/outputs/ablation_multidomain_probe/` 作为论文消融素材。

## 200M 启航版

阶段一四个本地席位的 CPU 收敛验收为 **4/4 PASS**。本版进入阶段二，执行集群 200M 首轮四组比较与下游 DAPO。

| 席位与产物 | 本地 CPU 验收 |
| --- | --- |
| `corpus_v1/` | 同底座公平、13-gram 防误杀、`env_obs` 掩码反解码、有效 epoch 上限四项硬校验通过。67/67 环境观测区间准确命中，推理正文误掩码为 0。Pólya-adapted 与对照共享 Replay、图寻路和自动机组分，仅替换数学组分。[Step 3D 联调脚本](corpus_v1/test_step3d_mock.py) |
| `baseline_pilot/` | 8 题、16 状态的开发集和 715 题洁净数学提示池已冻结，冻结文件哈希复核通过。开发集使用无策略提示和 384-token 解码上限。[冻结清单](baseline_pilot/baseline_freeze_v1.json) |
| `baseline_pipeline/` | Ours 的 `step_origin` 显式区分 `model_initiated`、`prompt_guided`、`env_triggered`。CPU 单测复核通过，按 `doc_ids` 回连溯源，并对齐轨迹计数、有效 loss token 与成本收据台账。[溯源协议](baseline_pipeline/ours_protocol_v1.json) · [台账入口](baseline_pipeline/ours_ledger.py) |
| `train_pipeline/` 与 `rl_pipeline/` | 四组配置对齐，B0 按配置跳过中训。跨文档注意力泄漏为 0，`env_obs` 掩码扰动差为 0，loss 均有限。DAPO 的 Dynamic Sampling、Clip-Higher、Token-Level Loss、超长惩罚和遥测干跑通过，无策略提示评测接口与冻结清单对齐。[中训干跑](train_pipeline/outputs/midtrain_cpu_dryrun_report.json) · [DAPO 自检](rl_pipeline/outputs/antigravity2_cpu_selfcheck_report.json) |

Verifier、241 道数学考场、500 道跨域考场和 `pruner_v1.0` 核心文件已与对应冻结提交核对。生产语料、Parquet 分片、剪枝特征缓存和模型权重由共享存储及 `.gitignore` 隔离。仓库保留已版本化的小型干跑夹具、验证证据和两个冻结线性探针。

阶段二以 `B0`、`B2`、`Pólya-adapted`、`Ours` 为四组。`B0` 直接从基座评估，另三组各按 200M token 对比。生产分片与训练台账使用集群的 `$MIDTRAIN_DATA_ROOT`。当前 `run_midtrain.py` 的正式分支执行分片预检，`run_dapo.py` 的正式分支输出运行参数。真正的中训、DAPO rollout 与独立状态测试属于集群阶段验收。

## 推进主线（语料 1 + 四组快验 + 下游 DAPO + Scaling）

1. **语料 1 独立分支与入库（`$MIDTRAIN_DATA_ROOT` 留存共享存储）**：5 分支物理隔离清洗去重（SHA-256 + MinHash）、`template_hash` + 13-gram 双锁防污染、彻底去壳、Best-fit Sequence Packing + `cu_seqlens` 文档内掩码（全 Baseline 共过防污染与 Packing 底座，锁定 `effective_epochs` 防隐性过拟合）。合成核配比：25% 拆解 / 21% 轻量 Python/SymPy 环境交互（标注 `env_obs_spans`）/ 34% 完整求解 / 20% 自我修复，叠加 **30% 通用 Replay** 防单向遗忘（首轮 200M 快验可开 `--fast_pilot` 先跑核心分支验证涨点）。
2. **首轮 4 组等 Token 快验（`Qwen3-1.7B-Base`，200M → 500M tokens）**：对比 `B0 (No-Mid)`、`Pólya-adapted (同题池策略引导)`、`B2 (原生/未剪枝对照)` 与 `Ours (语料 1)`，校验 241/500 考场与 MATH-500/AIME `pass@1 / pass@16` 涨点及通用保留率差值 Δ_gen ≥ -1.0%。
3. **下游 DAPO（RLVR）**：统一采用标准 **DAPO**——Dynamic Sampling（按组内正确率过滤 acc=0/1 零方差组 + 异步队列保固定有效 Batch）、Clip-Higher（`0.20 / 0.28`）、Token-Level Policy Gradient Loss、Overlong Reward Shaping 与 `env_obs` Loss Mask；全程追踪推理 `ACC`、`pass@k` 与 `Rollout Length`。
4. **双维度 Scaling**：快验过线后放量至**数 B tokens** 并扩展至 **`Qwen3-8B-Base`**，补齐分支消融、单位有效 Token 卡时成本（`B3` 等卡时对照）、社区公开语料参考（`B4`）及等效 FLOPs 纯 DAPO 对照（`B5`）。
