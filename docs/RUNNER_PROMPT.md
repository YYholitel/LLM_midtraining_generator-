# GPU 集群协作执行 Prompt（Qwen3-1.7B-Base 核心实验与多阶段回调）

你负责在 GPU 集群上接续执行 GitHub 仓库 `https://github.com/YYholitel/LLM_midtraining_generator-`（分支 `main`，起始提交 `88894cf` 或最新）的 **Qwen3-1.7B-Base** 核心实验。**本轮不做 4B/8B 或数 B tokens 冲顶**，只聚焦以下 4 项核心交付并按顺序推进：

---

## 0. 环境初始化、配套权重包与零污染红线（开跑前必做）

1. 登录 GitHub 克隆仓库并记录 `git rev-parse HEAD`、GPU 型号/卡数、`torch` / `transformers` / `vllm` 版本：
   ```bash
   git clone https://github.com/YYholitel/LLM_midtraining_generator-.git
   cd LLM_midtraining_generator-
   git rev-parse HEAD
   ```
   仓库自带 Agent Skill：`.agents/skills/remote-gpu-runner/SKILL.md`（若使用 AI Agent 执行可直接加载）。
2. 获取项目方另行发送的离线权重与数据交付包（`LLM_midtraining_handoff_20261211`），解压后核对校验和：
   ```bash
   sha256sum -c SHA256SUMS.txt
   ```
   交付包内提供：
   - `checkpoints/B2_50M/`：已有 B2 50M Mid-training HF 权重（用于补全 7 榜基线对照）
   - `checkpoints/B2_DAPO_150/`：已有 B2 + DAPO 150 步 HF 权重（用于补全 7 榜基线 + 作为 RL 高质量回流采样源）
   - `data/ordered_rl_prompts.jsonl`（24,597 题，前 32 题为固定探针，SHA-256 `2d8a81f9...`）与 `data/rl_prompts_pool.jsonl`
   - `data/dapo_step_logs_B2.jsonl` 与 `data/dapo_telemetry_B2.json`（用于三臂曲线同图对比）
   - `data/backflow_v1_clean/`（已经过五级去污染与密度门禁的 `reasoning_backflow_curated.jsonl` 与 `external_backflow_curated.jsonl`）
3. 安装依赖：`torch` (CUDA bf16)、`transformers>=4.51`、`tokenizers`、`accelerate`、`pyarrow`、`pyyaml`、`sympy`、`networkx`、`scikit-learn`、`vllm`、`math-verify`、`modelscope`、`huggingface_hub`、`reasoning-core`、`lm-eval`。
4. 拉取基座模型并核验（未打入离线包以节省传输）：
   ```bash
   # 国内机器默认 ModelScope；海外机器加 --source huggingface
   python scripts/download_models.py --models qwen3-1.7b-base
   python scripts/verify_models.py
   ```
   核对 `models/Qwen3-1.7B-Base/model.safetensors` SHA-256 = `6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841`。
5. 跑纯 CPU 预检（全部 PASS 后再占 GPU）：
   ```bash
   python tests/test_framework_upgrades.py
   python -m unittest baseline_pipeline.test_baseline -v
   ```
6. **绝对防污染与单变量实验台账红线**：
   - `eval_pipeline/outputs/reusable_repaired_eval_set.jsonl`（241 数学）、`sources/outputs/rc_eval_holdout_500.jsonl`（500 跨域）、`baseline_pilot/dev_states.json`（16 状态）以及 `corpus_v1/outputs/backflow_audit_v1/quarantined_eval_items.json` 中的隔离考题**严禁进入任何训练、改写种子或阈值校准**。
   - 评测 `MATH-500` 时须同时汇报 **全量 500 题** 与 `corpus_v1/outputs/backflow_audit_v1/clean_scoring_eval_sets.json` 中的 **纯净未触碰子集**。
   - 所有新增实验按 `configs/experiment_registry.yaml` 与 `docs/experiment_ledger.md` 规范登记。

---

## 任务 1：补全 Base 基线与参考模型同口径刷榜（零阻塞，立即开跑）

1. **补齐 `B0 + DAPO` 曲线**：
   - 起点：`models/Qwen3-1.7B-Base`
   - 题池：离线包 `data/ordered_rl_prompts.jsonl`（前 32 题为固定探针，余下 24,565 题采样）
   - 超参（严格对齐 `docs/1p7b_dapo_handoff.md` 与 `B2 + DAPO`）：
     - `G=8`, `temperature=1.0`, `top_p=0.95`, `max_response_length=1024`, `seed=42`
     - Dynamic Sampling：过滤全对/全错/零方差组，全局 32 有效组，跨 rank 同步
     - Clip-Higher `[0.80, 1.28]`、Token-Level PG、Overlong Shaping（768–1024 软惩罚至 -1.0）、`env_obs` 掩码
     - AdamW (`weight_decay=0.01`, `peak LR=1e-6`, `min LR=1e-7`, `warmup=15` 次有效更新，余弦退火，梯度裁剪 `1.0`, CPU EMA `0.99`)
     - 每 25 次有效更新跑固定 32 题探针，每 50 次保存完整断点，跑至 **150 步存盘**（算力充裕则跑满 **300 步 / 50M rollout tokens**）。
     - **严禁**在未开启 `--vllm_weight_sync_mode=http_reload_ckpt` 时连 vLLM（否则为陈旧策略）。
2. **统一 7 榜基线补全**：
   - 严格按 `configs/external_references.yaml` 闭卷口径：
     - Prompt（Arm A）：`Problem:\n{prompt}\n\nSolution:\n`（不加 system prompt 或 `Let's think`）
     - Stop strings：`["\n\nProblem:", "\nProblem:"]`
     - `max_new_tokens=2048`；`Pass@1` 贪心 (`T=0.0, top_p=1.0`)；`Pass@16` (`k=16, T=0.6, top_p=0.95`)
   - 评测 7 榜：**`MATH-500`、`GSM8K`、`AIME24`、`math_holdout_241`、`rc_eval_holdout_500`、`MMLU-Pro`、`TriviaQA`**（另跑 `python -m rl_pipeline.run_dapo --eval_dev_states_only` 测 16 状态）。
   - 待评模型：
     - 本项目已有/新增权重：`B0 (Qwen3-1.7B-Base)`、`B2 @ 50M`（离线包）、`B2 + DAPO @ 150`（离线包）、`B0 + DAPO`（本任务产出）
     - 外部同量级参考：`Qwen/Qwen2.5-Math-1.5B`、`Qwen/Qwen3-1.7B`（HF/ModelScope 直接拉取）

---

## 任务 2：生成高质量回流数据（200M Token 级，按 `corpus_v1/configs/mix_backflow_v2.yaml`）

1. 使用 vLLM 高并发 + `corpus_v1/generate_h20_pools.py`（启用**真两段式 256-token 早剪**，如实记录 Stage-1 / Stage-2 token 与真实 GPU 卡时）以及 `corpus_v1/rl_backflow.py`（结合离线包 `checkpoints/B2_DAPO_150` 采样与离线包 `data/backflow_v1_clean/`），构建 200M 生产池：
   - **推理回流（20%）**：内部验真 + 二轮修复 + RL 高质量回流轨迹（去除任何答案后伪工具外壳）
   - **洁净外部数学回流（10%）**：仅取低污染子源（`cn_k12` / `orca_math` / `olympiads` / 验真 `OpenR1-Math`，**源头排除 `numina:math` 与 `numina:synthetic_math`**）
   - **新鲜可验证合成（40%）**：新 seed 数学 + 跨域图寻路/自动机（`difficulty=0.10`）
   - **通用 Replay（30%）**：高质量通用预训练切片（`FineWeb-Edu` / `Dolmino`）
2. 全部数据强制通过：
   - `corpus_v1/strict_decon_audit.py`（L1–L5 五级去污染，确保对 7 大考场零污染）
   - SHA-256 + MinHash (0.80) 去重
   - **单母题硬上限 `max_per_template <= 4`**
   - 推理密度门禁（`composite_reasoning_density >= 0.28`、`ngram4_repetition_ratio <= 0.45`）
   - `corpus_v1/pack_shards.py`（Best-Fit 4096 打包、`cu_seqlens`、生产 `effective_epochs` 门禁全过）
3. 同步打包出同底座对照分片：`B1`（100% 通用 Replay，200M）、`B2-Clean`（同清洗普通自生成 + 30% Replay，200M）、`Ours-v2`（上述新版回流，200M），全部写入 `$MIDTRAIN_DATA_ROOT/packed_shards/`。

---

## 任务 3：200M 等 Token Mid-training（常规固定配比对照）

基于 `models/Qwen3-1.7B-Base`，使用 `torchrun -m train_pipeline.run_midtrain`（FSDP + BF16 + 4D/FA2 varlen 掩码 + `--checkpoint_interval_tokens 50000000` + `--seed 42`）跑齐 3 组 200M：
- **`B1`**：100% 通用 Replay（作为单向遗忘红线锚点）
- **`B2-Clean`**：同清洗原生对照
- **`Ours-v2`**：固定配比新版回流（30% Replay）

每组训完跑全套 7 榜评测（`Pass@1` + `Pass@16`），并对 `Ours-v2` 接下游 **DAPO**（同任务 1 超参，与 `B0 + DAPO` / `B2 + DAPO` 同题同预算对比）。

---

## 任务 4：多阶段自适应回调 Mid-training 尝试（`Ours-Adaptive-MultiStage`，200M）

在任务 3 之外，额外跑一组 **“高推理语料起跑 → 定时自动检测 → 掉点自动回滚并提高通用 Replay 比例”** 的多阶段实验（总有效预算 200M tokens，每 **50M tokens** 为一个阶段边界）：

1. **Stage 1（0 → 50M）起跑配置**：
   - **80% 推理/回流语料 + 20% 通用 Replay**（内部保持 2:1 推理回流:外部回流），峰值 `LR = 2e-5`。
2. **每满 50M 自动触发快检（无人工干预）**：
   - 自动在固定快检集上测 3 项指标（贪心 `Pass@1`，`max_new_tokens=2048`）：
     1. **数学推理探针**：`math_holdout_241` + `MATH-500`（纯净子集）
     2. **跨域符号留存**：`rc_eval_holdout_500`（重点盯 `finite_automaton_execution` 是否掉点）
     3. **通用能力留存**：`MMLU-Pro` + `TriviaQA` 快速子集，计算相对 `B0 / B1` 的 $\Delta_{\text{gen}}$
3. **自动回调触发条件（满足任一条即触发）**：
   - $\Delta_{\text{gen}} < -1.0\%$（触发单向遗忘红线）；
   - 跨域自动机准确率较上一达标节点下跌 $\ge 3.0\text{ pp}$；
   - 数学推理探针准确率较上一达标节点回落 $\ge 2.0\text{ pp}$。
4. **自动回调动作**：
   - **权重回滚**：自动回退到上一个全部达标的 50M 检查点（例如 100M 告警则回滚至 50M 达标点；回滚废弃的算力/tokens 必须如实记入总账，不可隐瞒）；
   - **提高通用 Replay 比例**：按阶梯 **`20% → 35% → 50%`** 上调通用 Replay（对应推理/回流占比降至 `65% → 50%`）；
   - **衰减学习率**：当前阶段峰值 LR 降为上一阶段的 **`0.5×`**（`2e-5 → 1e-5 → 5e-6`）；
   - **无重复续训**：用 `--ordered_shards` 从未消费过的新分片继续跑完剩余阶段，绝不重复刷同一批分片。
   - 若某阶段全部达标未触发回调，则平稳进入下一阶段并在末尾（150M → 200M）自然退火至 30%–40% Replay 收尾。
5. 全程输出 `multistage_controller_log.jsonl`，最终在 7 榜上与固定配比 `Ours-v2` 头对头对比。

---

## 最终交付物（统一归档在 `$RUN_ROOT/deliverables/` 回传）

1. **`SUMMARY.md`**：所有模型（`B0`、`B0+DAPO`、`B1`、`B2@50M`、`B2-Clean@200M`、`B2+DAPO@150`、`Ours-v2@200M`、`Ours-v2+DAPO`、`Ours-Adaptive-MultiStage@200M` 及外部参考模型）的 7 榜 `Pass@1 / Pass@16`、截断率、围栏率、$\Delta_{\text{gen}}$ 与真实 GPU 卡时总表。
2. **`multistage_controller_log.jsonl`**：每 50M 自动快检指标、是否触发回调、回滚点路径、阶段配比与 LR 切换记录。
3. **`curves/`**：DAPO 逐步日志 JSONL、遥测 JSON 及三臂对比曲线图（横轴分别为实际更新步与累计 rollout tokens，含 `policy_entropy`）。
4. **`eval_raw/`**：各榜逐题原始输出与判分明细 JSONL（`MATH-500` 同时附全量与 `clean_scoring_eval_sets.json` 纯净分）。
5. **`checkpoints/`**：核心产出的 HF 格式权重（`B0+DAPO`、`Ours-v2@200M`、`Ours-v2+DAPO`、`Ours-Adaptive@200M`）及 `SHA256SUMS`。
6. **`ledger.jsonl`**：每条实验的北京时间、Git SHA、硬件规格、完整命令行、随机种子、数据集与权重 SHA-256。
