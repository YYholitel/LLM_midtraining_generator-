# 项目状态

更新日期为 2026-12-11（北京时间）。主仓库已统一为 [`YYholitel/LLM_midtraining_generator-`](https://github.com/YYholitel/LLM_midtraining_generator-)。

## 项目核心主轴

构建一套**数据低成本（便宜）、高多样性、防污染、可平滑 Scale** 的可验证数学 Mid-training 与下游 **DAPO** 端到端流水线：
- **离线确定性裁判 + 分层真两段式早剪**压低单位有效 Token 生产成本；
- **RL 高质量回流 + 双轨改写（轨 A 轨迹精炼 + 轨 B SymPy 沙箱验真造题）**替代旧版静态 `branch_env`，配合 **≥ 30% 通用 Replay** 防单向遗忘与事实召回下降；
- 经 4 重防污染门禁与 4 层风险盲审（≥ 95% Precision & 0 污染）后打包中训，再接下游 **DAPO** 抬高推理与 Scaling 上限。

## 冻结基线与已归档资产

| 范围 | 冻结/基线记录 | 内容摘要 |
| --- | --- | --- |
| Stage 1–2 数学裁判 | `verifier_v1.0` (`7fb42103`) | 60 条人工门禁 Precision 97.22% / FNR 0.00%，Layer 3 误杀 0/3；冻结 241 道数学永久留出考场。 |
| 跨域符号源 `sources/` | `164aa1f6` | `graph_pathfinding` 与 `finite_automaton_execution` 各 250 道永久留出题（纯 CPU 602 题/秒，500/500 自检通过）。 |
| Step 3A 分层剪枝 `pruner_v1.0` | `abbad582` | 实证隐状态早剪的领域可观测性梯度（数学 `0.9257` / 图寻路 `0.8216` / 自动机 `0.5505`）；数学锁定 256-token 线性头（阈值 `0.264474`），符号域采用纯 CPU 长度/复读熔断（640/512）。 |
| 工程底座全量修复与升级 | [`e15657b`](https://github.com/YYholitel/LLM_midtraining_generator-/commit/e15657b1d6b12efcc00f7aa1dd344c8dcf631148019f810b1408ab5f94728f39) | 修复坏 Git LFS 指针；升级 `pack_shards.py` 至 $O(N)$ 分桶 Best-Fit、`decontaminate.py` 至 8-char 倒排索引；实装真两段式 256-token 剪枝、多线程并发采样、单母题上限与真二轮修复；中训支持惰性 Parquet 读取与 FA2 varlen；DAPO 补齐防陈旧 vLLM 门禁、Cosine LR、CPU EMA 与断点续训。 |
| 外部参考与 B4 候选清单 | [`3d90c6a`](https://github.com/YYholitel/LLM_midtraining_generator-/commit/3d90c6a111685b3f0df5a37abd99aadb61d7aabb4d2c3ea00382172e740c6bd9) | 登记同量级参考（`Qwen2.5-Math-1.5B`、`Qwen3-1.7B`）、跨尺寸参考（`OctoThinker-3B-Hybrid-Base/Short-Base`、`Qwen3-4B-Base`）及 B4 公开语料候选（`MegaMath-Web-Pro`、`FineMath-4+`、`OpenMathInstruct-2`）。详见 [external_references.yaml](configs/external_references.yaml)。 |
| RL 回流 + 双轨改写 + 盲审门禁 | [`49d4033`](https://github.com/YYholitel/LLM_midtraining_generator-/commit/49d4033a7089f5259f0a71eaa29be955978c06ff517e00415ae3d1c645fc7352) | 新增 `branch_backflow_clean`（轨 A）与 `branch_rewrite_verified`（轨 B，隔离 SymPy 验算）及 `backflow_rewrite_v2` 混合预设；实装 4 道质量漏斗、4 重防污染（含 RL 世代隔离 `consumed_by_midtrain_hashes.json`）与 4 层风险 80 题盲审 95% 门禁。详见 [rl_backflow_protocol.md](docs/rl_backflow_protocol.md)。 |
| 元推理 Baseline 与 4 维评测套件 | 本版新增 (`configs/meta_reasoning_baselines.yaml`, `eval_pipeline/meta_reasoning_eval.py`) | 登记 3 个元推理专用同底座 Baseline：`M1 (Pólya-MultiStrategy)`、`M2 (Self-Backtracking / Meta-CoT)`、`M3 (SCoRe 二轮自纠错 RL)`；上线 4 维元推理评测模块（OSA 2×2 规划缺口 + 内在自纠错 `W→R / R→W` + ProcessBench 首错定位 F1 + 难度自适应算力校准）。 |
| 20% 推理回流 + 10% 外部回流审计与仓库标注 | [`729d697`](https://github.com/YYholitel/LLM_midtraining_generator-/commit/729d697c357ea51e2e2b37ce85432063b953a25e5f08767f3f1e2d7f71eb420c) (`mix_backflow_v2.yaml`, [backflow_curation_report.md](docs/backflow_curation_report.md)) | 拉取 20,000 条外部数学轨迹（`NuminaMath-CoT` + `OpenR1-Math`）与 6,193 条内部推理回流，在 7 大评测集 1,987 题上执行 L1–L5 严审与**零污染考题隔离**（源头排除 `numina:math`/`synthetic_math` 后 MATH-500 零触碰留存率 `63.6% → 96.2%`）；完成 5 级去重、Vendi/Gini/密度全套量化与 RTX 3090 `Qwen3-1.7B-Base` 600 条样本 NLL/探索熵实测（20%R+10%E 合池 Vendi 跃升 **2.28×**），产出 4 张轨迹分布图与 60 条人工核查表 [human_audit_v1.md](corpus_v1/outputs/backflow_audit_v1/human_audit_v1.md)。 |
| 答案/结构深检、Clean v3 零瑕疵过滤与 720K 纯洁 MATH-500 实测 | `Clean v3` (`build_clean_v3.py`, `audit_answer_structural_hq.py`) | 证实 Clean v2 解答侧 MATH-500 13-gram+同终值泄露为 **0**；落地 Clean v3 四条硬清洗（0 围栏、剔 MCQ 2,970 条、去 HTML/CJK/多解法/破损框、严格 1–2 框），验证 `external_clean_v3=7,643` 与 `reasoning_clean_v3=5,254` **零残余瑕疵**；720K GPU 实测 `Backflow-20R10E-v2` 在纯洁 MATH-500 (481) L1–L3 达 **80.35%**（超 `B2-Clean-3` +3.1 pp、超 `B0` +4.8 pp，围栏压至 1/481），并已将高难竞赛版 `Backflow-20R10E-v3-Hard` 排队上 `lihy` 3090 复测 L4–L5。 |

两套永久留出（241 数学 + 500 跨域）与公开基准黑名单（MATH-500 / AIME24 / GSM8K）仅供最终只读评估与入库防污染拦截，严禁进入任何训练、改写种子或阈值校准。

## 阶段二 50M / 720K 实测复盘（驱动本轮路线升级）

在 `lihy` 3090 集群完成的 50M 等 Token 对比（`Qwen3-1.7B-Base`，2048 预算贪心 Pass@1）及 12-10 的 720K 精洗面板实测显示：

| 考场 / 指标 | B0 (基座) | B2 @ 50M | Ours-Raw @ 50M | Ours-EnvFixed @ 50M | B2 + DAPO @ 150 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **MATH-500**（OOD） | 47.00% | **65.40%** | 61.80% | 62.40% | **67.00%** |
| **数学永久留出 (241)** | 52.70% | 64.32% | 64.32% | **65.98%** | **92.95%** |
| **跨域永久留出 (500)** | 21.20% | 22.20% | **24.00%** | 23.40% | **35.80%** |
| **1,241 题总分** | 37.71% | **47.78%** | 47.06% | 47.38% | **59.47%** |
| **120 高难诊断 Pass@1 (2048)** | 40.83% | **66.67%** | 60.83% | 48.33% | — |

- 720K 精洗面板（100 题）：`B0` 40、`Ours-Raw` 41、`Ours-Curated` 52、`B2-Clean` **54**（详见 [baseline_pipeline/README.md](baseline_pipeline/README.md)）。
- **核心诊断**：① Mid-training + DAPO 大方向成立；② 旧版 `Ours` 输给 `B2` 的主因是**682 母题过采样（单题最多 192 条）**叠加**伪工具外壳污染**；③ 因此升级为 **RL 高质量回流 + 双轨改写 + 单母题 ≤ 3 条 + 95% 人工盲审门禁**，取代旧版 `branch_env`。

## 对照矩阵与下一步推进主线

### 严格同底座控制变量 Baseline（全部基于同一 `Qwen3-1.7B-Base`）
1. **Phase 1 生死线（50M / 200M）**：`B0 (Base)`、`B1 (Replay-Only 抗遗忘锚点)`、`B2-Clean (同清洗普通正确自生成)`、`Ours-v2 (backflow_rewrite_v2)` + 最小闭环下游 **DAPO**。
2. **Phase 2 成本与外部竞争力（过线后补全表）**：`B3 (关早剪等生产 GPU 卡时)`、`B4 (MegaMath-Web-Pro / FineMath-4+ 公开语料切片)`、`B5 (等总算力纯 DAPO)`；表底虚线下方单列同预算（2048 tokens）实测的外部参考模型（[external_references.md](docs/external_references.md)）。
3. **评测口径**：主表置顶 OOD 公开基准（`MATH-500` / `GSM8K` / `AIME24`）的 **`pass@1` 与 `pass@16`**，同步报 241/500 留出、通用与事实召回留存（`MMLU-Pro` / `TriviaQA` 相对 `B1` $\Delta_{\text{gen}} \ge -1.0\%$）及真实 GPU 卡时成本。
