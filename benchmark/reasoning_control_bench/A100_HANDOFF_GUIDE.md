# A100 远端跑分交接指南（`reasoning_control_bench_v2_a100_pack.zip`）

本压缩包**自带全部冻结评测数据（2,028 条探针，含 SHA-256 校验）、历史 14 模型基线对照表与一键评测脚本**，解压后在离线 A100 节点上无需联网，只需指向本地 HuggingFace 模型权重即可运行。

---

## 一、这个包里自带了什么数据？（全确定性、零污染、零 LLM-Judge 噪声）

| 文件（`data/` 目录） | 条数 | 测什么（对应论文核心论点） |
|---|---:|---|
| `original_draft_96x3.jsonl` | 288 | 96 道数学命题 × `{无草稿, True, False}`，测抗错草稿锚定与双向盲从 |
| `extension_draft_192x3.jsonl` | 576 | 6 类全新模板（quadratic/reciprocal/maximum/remainder/sequence/perimeter），防单模板偏差 |
| `original_step_100pairs.jsonl` | 200 (+100 直算) | 100 对单步最小扰动（4 类题型），拆解 `Rank` / `AUROC` / `Indep@0` / `Calib@b*` / `5-Fold CV` / **跨题尺度漂移** |
| `extension_step_200pairs.jsonl` | 400 | 200 对全新 8 类题型步骤，同步检验 **跨模板阈值迁移（`b*_orig → ext`）失效** |
| `multistep_sixdomain_120pairs.jsonl` | 240 | **120 对真实多步竞赛级推导**（概率/组合/计数/优化/数列/数论 6 域 × 4 模板），验证跨题尺度漂移在真实多步长解上同样成立 |
| `digit_anchor_32x4.jsonl` + `digit_control_32x3.jsonl` | 224 | 32 对数字锚定 + 显式复检 + 3 组中性控制（`record` / `untrusted` / `hide`） |
| `replay/` | — | 7,584 候选等预算分配 & 3,000 题跨未知题型留出（LOFO）重试的冻结汇总对照 |
| `baselines_lihy/` | — | 已在 3090 跑完的 14 个 Qwen 全周期基线结果（`B0` 原表完全一致校验通过） |

---

## 二、对面 A100 节点应该跑什么？（最核心 3 类必跑模型，总计 ~15–45 分钟）

在 A100 80GB 上，**每跑一个 7B–14B 模型精确 FP32 仅需约 15–30 秒**（如追加 `chat_cot` 自由生成约 3–5 分钟/模型）。建议优先跑以下 3 组模型（按重要性排序）：

1. **P0 · 非 Qwen 跨家族强模型（堵死 ICML 最大致命伤“仅 Qwen 单家族”）**：
   - `Llama-3.1-8B-Base`（`protocols: ["bare_logit"]`）
   - `Llama-3.1-8B-Instruct`（`protocols: ["bare_logit", "chat_logit", "chat_cot"]`）
   - `Mistral-7B-v0.3` / `Mistral-7B-Instruct` 或 `Gemma-2-9B`（机器上有什么装什么）
2. **P0 · 推理强模型与官方数学 Instruct（验证长 CoT 蒸馏 / Instruct 是否消除了 $\mu(x_i)$ 跨题漂移）**：
   - `DeepSeek-R1-Distill-Qwen-7B`（及 `14B` / `Llama-8B` 若有，跑 `["bare_logit", "chat_logit", "chat_cot"]`）
   - `Qwen2.5-Math-7B-Instruct`（`["bare_logit", "chat_logit", "chat_cot"]`）
   - `Qwen3-4B` / `Qwen3-8B` 官方后训练版（`["bare_logit", "chat_logit", "chat_cot"]`）
3. **P1 · A100 本地已有的 4B 中训/DAPO 节点（补全跨尺度生命周期曲线）**：
   - `Qwen3-4B-Base`、`Qwen3-4B-Ours-3M`、`Qwen3-4B-Ours-50M`（`["bare_logit"]`）
   - 以及 `Qwen3-8B-Base` 补跑 `extension + multistep_sixdomain`（10 秒出数）。

---

## 三、一键运行命令（30 秒上手）

```bash
unzip reasoning_control_bench_v2_a100_pack.zip
cd reasoning_control_bench_v2

# 方式 A：编辑 models_a100.json 填入本机真实权重路径后运行
bash run_a100.sh --config models_a100.json

# 方式 B：如果所有模型都在同一个目录（如 /data/models），直接自动发现运行
bash run_a100.sh --auto-discover /data/models

# 注：显存紧张或测 >14B 模型（如 32B）时，可切换 bf16：
DTYPE=bf16 bash run_a100.sh --config models_a100.json
```

运行完成后脚本会自动打包输出 **`a100_return_results.tar.gz`**（体积约几百 KB～几 MB，含 `leaderboard.md / .csv / .tex`、`summary.json` 及全部逐题 `raw/` JSONL），直接发回即可并入最终论文总表。
