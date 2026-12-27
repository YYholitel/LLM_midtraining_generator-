# 科研工作日志 · 2026-12-27（Benchmark 成型、14 模型首榜、校准二分量分解与 ICML 模拟评审）

> **时间**：`2026-12-27`（北京时间）
> **关联提交**：`a247aed`（14 模型 Benchmark 首版套件）、`c37e140`（L2 双探针 12 检查点原版与扩容版）、`68827dd`（12 月全量实验归档）
> **J 盘本地归档**：`J:\projects\Midtraining_Dec2026_Archive\`

---

## 一、今日已完成里程碑

1. **独立可移植 Benchmark 套件落地（`benchmark/reasoning_control_bench/`）**
   - 冻结 3 套确定性探针（`draft_anchoring_96x3.jsonl` 288 条、`step_calibration_100pairs.jsonl` 200+100 条、`digit_anchor_32x4.jsonl` + `digit_control_32x3.jsonl` 224 条，合计 **812 探针**）与 SHA-256 清单；
   - 编写自动 GPU/CPU 路由的精确 `FP32` 评测器 `run_eval.py`、A100 一键脚本 `run_a100_template.sh` 与完整 `BENCHMARK_CARD.md`。
2. **完成 14 模型精确 FP32 跨家族/跨尺度/跨阶段首版总榜**
   - `Qwen3-1.7B-Base (B0)` 自动通过与《12 月研究总账》的**逐题一致校验**（`76/87/32` & `87/20`）；
   - 同步与 `outputs/l2_math_1227/` 12 模型原版逐项互核 **100% 吻合**，并交叉比对 `extension`（192 命题 + 200 对步骤）。
3. **跑出 3 项核心科学发现**
   - **正交性铁证**：`Qwen3-8B-Base` 错草稿达 **`96/96`**（`0` 盲从）、直接算 `98/100`、成对排 `93/100`，但独立判别为 **`0/100`**；`Qwen2.5-Math-7B` 成对排 `95/100`，独立判别仅 **`38/100`**——7B–8B 远未饱和。
   - **两分量校准断层数学分解（`Rank − Indep@0 = Cross-Item Drift + Global Polarity Bias`）**：
     - 14 个模型无一例外存在负极性偏置 $b^* \in [-3.11, -0.71]$（`Qwen3-4B-Base` 5 折 OOF 移 1 个标量从 `0 → 58/100`, `AUROC 0.820`；`Qwen3-8B-Base` `0 → 43/100`）；
     - 即使给 Oracle 全局最优阈值 $b^*$，所有模型仍残留 **`22–61` 分不可消除的跨题尺度漂移**（`B2 61`、`Qwen3-8B 48`、`Qwen2.5-Math-7B 41`）；
     - `EnvFixed + DAPO @ 150` 在**两套模板错草稿**（`54/96` & `91/192`）与**校准后独立判别**（5 折 `31/100`, `AUROC 0.662`）上均反超 `B2 + DAPO`（`27/96`, `84/192`, `24/100`）与 `B0`。
   - **多模板风险预警**：`B2-50M` vs `B0` 错草稿在 `original`（`19 vs 32`）与 `extension`（`81 vs 49`）上方向反转，证实必须按多模板分布聚合报告（参照 `GSM-Symbolic`），严禁押注单模板。
4. **2024–2026 顶会竞品方法论拆解与模拟 ICML 审稿**
   - 深度对标 `BrokenMath` (NeurIPS 2025)、`GSM-Symbolic` / `MATH-Perturb` (ICLR 2025)、`ProcessBench` / `PRMBench` (ACL 2025)、`JudgeBench` / `VerifyBench` / `CorrectBench` (ICLR / NeurIPS D&B)，详案见 [top_venue_bench_blueprint.md](top_venue_bench_blueprint.md)。
   - 模拟 ICML 评分：**当前 v1.0 = `2.5 / 5`（Weak Reject 边界）**；上 A100 补齐 3 项关键防守后目标 **`3.5–4.0 / 5`（Weak Accept → Accept）**。

---

## 二、待推进清单（冲刺 ICML `4.0 / 5` 与 A100 扩榜）

| 优先级 | 任务项 | 解决的审稿人攻击 | 预计耗时 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | 升级 `run_eval.py` v2：原生合并 `original+extension`（288 命题 + 300 步骤对）、内置 `AUROC / Calib@b* / 5-Fold OOF / Macro-F1` 自动出表、新增 `--protocol bare_logit \| chat_logit \| chat_cot` | 堵死单模板敏感 & 裸 Logit 伪影质疑 | ~30 min（本地代码） | 待启动 |
| **P0** | 上 **A100** 补跑 5–6 个非 Qwen 与推理强模型（`Llama-3.1-8B-Base/Instruct`、`DeepSeek-R1-Distill-Qwen-7B/14B`、`Qwen2.5-Math-7B-Instruct`、`Qwen3-8B-Instruct`）+ 补跑 `Qwen3-8B-Base` 在 `extension` 的成绩 | 堵死“仅 Qwen 单一家族”致命伤（-1.5 分） | ~20–45 min（A100） | 待上 A100 |
| **P1** | 从 `MATH-500` / `六域 600` 真实多步题解中构造 150–200 对真实错步/对步，复现 `Rank vs AUROC vs Indep@0 vs Calib@b*` | 堵死“仅短合成模板玩具题”质疑（-0.7 分） | ~1.5 h | 待启动 |
| **P2** | 将 L0 闭卷、L1/L2 探针、L3 OSA/状态、L4 预算重放统一归入同一 CLI 与仓库文档，按“分析+诊断基准双驱动论文”定稿 | 堵死代码碎片化 & ICML 定位偏纯 Bench 问题 | ~1 h + 写作 | 待启动 |
