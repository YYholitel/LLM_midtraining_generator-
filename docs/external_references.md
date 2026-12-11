# 外部参考模型与公开语料标记清单（External References & B4 Candidates）

对应配置文件：[configs/external_references.yaml](../configs/external_references.yaml)

本清单用于区分 **主表同底座控制变量 Baseline（全部基于 `Qwen3-1.7B-Base`）** 与 **表底虚线下的外部参考（External References）**，同时锁定 `B4` 外部公开语料的候选来源。

---

## 一、已标记的外部参考模型

### 1. 同量级外部参考（1.5B–1.7B 档）

| Key | 模型 ID | 参数量 | 类型 | 用途 |
| :--- | :--- | ---: | :--- | :--- |
| `qwen2p5-math-1.5b` | `Qwen/Qwen2.5-Math-1.5B` | 1.54B | 数学专精中训基座 | 同档数学中训基座对照（非嵌入参数与 `Qwen3-1.7B` 最接近） |
| `qwen3-1.7b-official` | `Qwen/Qwen3-1.7B` | 1.72B | 同架构官方后训练版 | 100% 同参数官方上限参考；在统一 `2048` 预算下分别测 Non-thinking / Thinking（原论文 32K Thinking 报 MATH-500 `93.4%` 仅作表注参考） |

### 2. 跨尺寸外部参考（3B–4B 档，表格中须单列 `Larger-Scale Ref`）

| Key | 模型 ID | 参数量 | 类型 | 用途 |
| :--- | :--- | ---: | :--- | :--- |
| `octothinker-3b-hybrid-base` | `OctoThinker/OctoThinker-3B-Hybrid-Base` *(备选 `Short-Base`)* | 3.2B | 学术 Mid-training 代表基座 | GAIR-NLP 基于 Llama-3.2-3B + MegaMath-Web-Pro 220B Stable-then-Decay 中训的 RL 友好基座 |
| `qwen3-4b-base` | `Qwen/Qwen3-4B-Base` | 4.02B | 同家族更大基座 | 已配置在本地 `models/Qwen3-4B-Base`，检验 1.7B 中训/DAPO 能否逼近 4B 裸基座 |

---

## 二、已标记待试的外部公开数学中训语料（`B4` 同底座 Baseline）

用于喂给同一个 **`Qwen3-1.7B-Base`**，在完全一致的 **等 Token 预算、共享 Replay、共享符号域、防污染与 Packing** 底座下做严格 `B4` 对照：

1. **首选：`LLM360/MegaMath`（`MegaMath-Web-Pro` 切片）** — OctoThinker 实证最利好下游 RL 的开源数学中训语料。
2. **备选：`HuggingFaceTB/finemath`（`finemath-4plus` 切片）** — 轻量、高纯度开源网页数学语料。
3. **可选合成参考：`nvidia/OpenMathInstruct-2`** — 开源大规模合成数学问答语料参考。

---

## 三、统一评测红线

- 所有外部参考模型在入主表对比时，统一使用同一闭卷评测模板（`Problem / Solution`、停机串 `\n\nProblem:`）与一致的 **`2048` tokens** 生成预算实测 `MATH-500`、`GSM8K`、`AIME24`、`241` 数学留出、`500` 跨域留出及通用留存（`MMLU-Pro`、`TriviaQA`）。
- 严禁把外部模型原论文的 32K Thinking 指标直接混进 2048 预算表内直接比较；如引用原论文官方分数，必须在表注中明示预算与模式差异。
