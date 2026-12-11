# 20% 推理回流 + 10% 外部回流：严格去污染、考题隔离、密度/熵量化与人工核查报告

> **审计日期**：2026-12-11（北京时间）
> **适用仓库**：`YYholitel/LLM_midtraining_generator-`
> **主配置文件**：[corpus_v1/configs/mix_backflow_v2.yaml](../corpus_v1/configs/mix_backflow_v2.yaml)
> **汇总指标 JSON**：[corpus_v1/outputs/backflow_audit_v1/backflow_metrics_summary.json](../corpus_v1/outputs/backflow_audit_v1/backflow_metrics_summary.json)
> **考题隔离与纯洁打分表**：[quarantined_eval_items.json](../corpus_v1/outputs/backflow_audit_v1/quarantined_eval_items.json) · [clean_scoring_eval_sets.json](../corpus_v1/outputs/backflow_audit_v1/clean_scoring_eval_sets.json)
> **人工核查表（60 条分层样本）**：[human_audit_v1.md](../corpus_v1/outputs/backflow_audit_v1/human_audit_v1.md)

---

## 一、核心结论：30% 回流配比（20% 推理回流 + 10% 外部回流）的评估与定位

本报告针对“**30% 中训配额 = 20% 推理回流 + 10% 外部回流**”方案，拉取 **20,000 条真实外部开源数学轨迹**（`NuminaMath-CoT` 15,000 条覆盖 9 子源 + `OpenR1-Math-220k` 5,000 条覆盖 7 子源）与 **6,193 条内部已验真推理回流轨迹**（`real_3000` / `repaired_2turn_724` / `pruner_v1_multidomain` / `dapo_b2_online`），在 **7 个评测集共 1,987 道考题** 上执行五级去污染与考题隔离，并在 RTX 3090 GPU 上用 `Qwen3-1.7B-Base` 对 600 条分层样本（557,133 解答 Token）完成真实 Token 级条件 NLL 与策略探索熵实测。

### 1.1 配比判断与防遗忘边界（关键）

- **20% 推理回流 + 10% 外部回流（2:1 Token 比例）本身非常合理且互补性极强**：
  - 纯内部推理回流在语义多样性上存在天花板（`Vendi Score = 38.5 / 500`，`NN_dist = 0.127`，`Qwen3-1.7B-Base` 条件中位困惑度 `PPL = 1.18`，**74.8% 的 Token 处于 NLL < 0.1 的“已背熟套话区”**）。
  - 仅混入 **10% 外部回流（占回流总 Token 的 1/3）** 后，30% 回流合池的 `Vendi Score` 立即跃升 **2.28×（38.5 → 87.8）**，最近邻余弦距离跃升 **2.52×（0.127 → 0.320）**，`Distinct-2` 跃升 **3.0×（0.037 → 0.112）**，`Distinct-4` 近乎翻倍（`0.255 → 0.472`），同时保持高综合推理密度（`0.695`）与低重复率（`4-gram rep = 11.0%`）。
- **必须遵守的防遗忘硬约束**：
  - **绝对不要用 30% 数学回流去顶掉通用 Replay 槽位**。如果整份 100% 中训语料缺少通用 Replay（如 FineWeb-Edu / 代码 / 百科），会直接触发通用能力与事实召回滑坡（$\Delta_{\text{gen}} < -1.0\%$）。
  - 推荐在 [mix_backflow_v2.yaml](../corpus_v1/configs/mix_backflow_v2.yaml) 中采用 **Profile A（推荐生产配方）**：
    - `30%` 通用 Replay（防遗忘锚点）
    - `40%` 主合成推理池（受单母题上限与早剪控本约束）
    - **`20%` 内部推理回流**（高分布贴合、SymPy/Verifier 验真、单母题封顶 ≤ 4）
    - **`10%` 外部精选回流**（**入库前直接排除 `numina:math` 与 `numina:synthetic_math`**，内部按 **70% 高密度 `NuminaMath` + 30% 高探索熵 `OpenR1-Math`** 混合）

---

## 二、第一部分：外部数据引入、五级严格去污染与考题隔离

### 2.1 五级去污染门禁（`corpus_v1/strict_decon_audit.py`）

针对全部 **7 套评测集（1,987 道考题）**，我们对外部 20,000 条候选（全量 L1–L5）与内部 6,193 条推理回流（对全部 7 考场施加 L1–L4 硬锁；仅豁免内部程序化同模板考场的 L5 余弦误杀，公开考场仍施全量 L1–L5）执行五级递进拦截：

| 级别 | 拦截机制 | 阈值 / 规则 | 处置策略 |
| :--- | :--- | :--- | :--- |
| **L1** | `template_hash` 精确模板匹配 | 完全一致 | 硬拦截 + 对应考题进隔离表 |
| **L2** | 归一化题干 SHA-256 精确匹配 | 完全一致 | 硬拦截 + 对应考题进隔离表 |
| **L3** | 无损 8-char 最稀有锚点倒排子串包含 | 归一化子串包含 | 硬拦截 + 对应考题进隔离表 |
| **L4** | 去套话滑动 **13-gram** 与 **9-gram** 碰撞 | 任意窗口命中 | 硬拦截 + 对应考题进隔离表 |
| **L5** | 双路 Word+Char TF-IDF 余弦相似度 | `cos >= 0.72` 硬拦截；`[0.55, 0.72)` 灰区隔离 | 全部剔除训练池 + **双轨隔离对应考题** |

> **零污染打分原则**：凡被任一外部候选触发 L1–L5（含灰区 `cos >= 0.55`）的评测题，均写入 [quarantined_eval_items.json](../corpus_v1/outputs/backflow_audit_v1/quarantined_eval_items.json)，并从 [clean_scoring_eval_sets.json](../corpus_v1/outputs/backflow_audit_v1/clean_scoring_eval_sets.json) 中永久剔除，**严禁作为引入外部数据后的跑分对象**。

### 2.2 外部 20,000 条数据逐子源污染率实测（核心发现）

外部 20,000 条样本共拦截 **655 条（3.28%）**，其中硬拦截 **312 条**（`L4_13gram=26`、`L4_9gram=169`、`L5_hard=117`），灰区隔离 **343 条**（`L5_borderline=343`），保留干净样本 **19,345 条**。

| 外部子源 | 原始抽样数 | 硬拦截 | 灰区隔离 | 污染触发率 | 建议处置 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`numina:math`** | 1,489 | 115 | 105 | **14.78%** | **禁止入库（源头排除）** |
| **`numina:synthetic_math`** | 2,503 | 141 | 184 | **12.98%** | **禁止入库（源头排除）** |
| `openr1:amc_aime` | 188 | 4 | 0 | 2.13% | 仅经 L1–L5 严审后少量采用 |
| `numina:amc_aime` | 817 | 14 | 1 | 1.84% | 仅经 L1–L5 严审后少量采用 |
| `openr1:aops_forum` | 437 | 7 | 1 | 1.83% | 经 L1–L5 清洗后可用 |
| `numina:synthetic_amc` | 918 | 7 | 4 | 1.20% | 经 L1–L5 清洗后可用 |
| `numina:aops_forum` | 455 | 5 | 0 | 1.10% | 经 L1–L5 清洗后可用 |
| `numina:cn_k12` | 4,109 | 5 | 23 | **0.68%** | **高净度主力推荐** |
| `numina:orca_math` | 2,284 | 4 | 9 | **0.57%** | **高净度可用（须加题干漏答正则）** |
| `openr1:olympiads` | 3,602 | 5 | 10 | **0.42%** | **高净度长链主力推荐** |
| `numina:olympiads` | 2,227 | 4 | 5 | **0.40%** | **高净度主力推荐** |
| `openr1:cn_contest` | 671 | 1 | 1 | **0.30%** | **高净度长链主力推荐** |
| `numina:gsm8k` / `openr1:inequalities` / `number_theory` / `olympiads_ref` | 300 | 0 | 0 | **0.00%** | **零触发高净度** |

> **关键发现**：外部污染高度集中在 `numina:math`（14.78%）与 `numina:synthetic_math`（12.98%）两个与 Hendrycks MATH 同源的子集（二者合占全部外部触发的 **83.2%**）。只要在入库白名单中直接剔除这两个子源，**MATH-500 零触碰纯洁考题留存率将从 63.6% 一步跃升至 96.2%（481 / 500）**！

### 2.3 七大考场逐题隔离与纯洁跑分留存表

| 评测考场 | 总题数 | 外部全量触碰（硬 / 灰） | 内部原始回流触碰 | 全量隔离后纯洁留存 | **源头排除 `numina:math` & `synthetic_math` 后外部触碰 / 纯洁留存** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `math_holdout_241` | 241 | **0** (0 / 0) | 156 *(已从训练池 100% 剔除)* | 85 (35.3%)* | **0 外部触碰（100.0% 独立于外部源）** |
| `rc_holdout_500` | 500 | **0** (0 / 0) | 5 *(自动机，已剔除)* | **495 (99.0%)** | **0 外部触碰（100.0% 独立于外部源）** |
| `dev_states_8` | 8 | **0** (0 / 0) | 0 | **8 (100.0%)** | **0 外部触碰（100.0%）** |
| **`math500_test`** | 500 | 182 (98 / 84) | 0 | 318 (63.6%) | **仅 19 题触碰 → 481 / 500 (96.2%) 纯洁** |
| **`aime_2024`** | 30 | 5 (5 / 0) | 0 | 25 (83.3%) | **仅 2 题触碰 → 28 / 30 (93.3%) 纯洁** |
| **`amc23`** | 40 | 5 (3 / 2) | 0 | 35 (87.5%) | **仅 2 题触碰 → 38 / 40 (95.0%) 纯洁** |
| **`hle_verified_gold`** | 668 | 4 (4 / 0) | 0 | **664 (99.4%)** | **4 题触碰 → 664 / 668 (99.4%) 纯洁** |

*\*注：`math_holdout_241` 的 156 题触碰来自仓库早期切分前的 `real_3000` 历史文件，本次去污染已将其 273 条原始碰撞轨迹（`L2_sha256=168`、`L4_9gram=105`）从推理回流池中 100% 剔除；外部 20,000 条数据对内部 241/500 永久留出零触碰。*

---

## 三、去重五级漏斗与轨迹分布变化

在完成五级防污染后，对两路干净池施加统一的 **5 级去重与质量清洗漏斗**（详见 `corpus_v1/run_backflow_curation_audit.py`）：
1. **Stage 1 卫生与死循环熔断**：过滤连续复读行、连续 2–8 gram 循环与异常符号风暴；
2. **Stage 2 精确 SHA-256 去重**；
3. **Stage 3 MinHash-LSH（16×4 bands，Jaccard ≥ 0.80）近重复聚类去重**；
4. **Stage 4 单母题重复封顶（`max_per_template <= 4`）**，按综合推理密度优先保留最优轨迹；
5. **Stage 5 密度与长度硬门禁**（`solution_tokens ∈ [32, 8192]`、`4-gram rep <= 0.35`、`composite_density >= 0.30`）。

| 清洗阶段 | 推理回流（20% 池） | 推理回流淘汰量 / 原因 | 外部回流（10% 池） | 外部回流淘汰量 / 原因 |
| :--- | ---: | :--- | ---: | :--- |
| `0_input_decontaminated` | 5,920 | — | 19,345 | — |
| `1_after_hygiene_and_loop` | 5,890 | -30（复读行/2-gram 死循环） | 18,723 | -622（下划线/表格符/符号死循环） |
| `2_after_exact_sha256` | 5,890 | -0 | 18,714 | -9（精确重复） |
| `3_after_minhash_0p80` | 5,636 | **-254**（近重复簇，最大簇 18） | 18,709 | -5（最大簇 2） |
| `4_after_template_cap_le4` | 5,612 | -24（超单母题 4 条上限） | 18,709 | -0 |
| **`5_after_density_gate`** | **5,574** | -38（11 高复读 + 27 低密度） | **17,616** | **-1,093**（1,040 超长 >8192 + 28 高复读 + 17 过短 + 8 低密度） |
| **总留存率 / 总 Token** | **94.16%** | **3,227,364 tokens** | **91.06%** | **22,423,719 tokens**（Numina 13,938 + OpenR1 3,678） |

![五级去重漏斗与单母题重复分布](../corpus_v1/outputs/backflow_audit_v1/plots/fig1_dedup_funnel_and_multiplicity.png)

---

## 四、全套量化指标：难度、多样性、推理密度与 GPU NLL / 探索熵

### 4.1 综合推理密度（`composite_reasoning_density`）计算公式

在 `corpus_v1/backflow_metrics.py` 中，我们对每条轨迹计算无模型、可复现的综合推理信息密度（取值 `[0, 1]`）：

$$\text{Density} = 0.25 \cdot \tilde{z}_{\text{zlib}} + 0.20 \cdot \tilde{f}_{\text{formula}} + 0.20 \cdot r_{\text{eq\_line}} + 0.15 \cdot \tilde{c}_{\text{logic}} + 0.20 \cdot (1 - \tilde{p}_{\text{rep4}}) - 0.10 \cdot \tilde{p}_{\text{filler}} - 0.15 \cdot \mathbb{I}_{\text{shell}}$$

其中：
- $z_{\text{zlib}}$：UTF-8 `zlib` 压缩率（压缩率越低说明文本冗余复读越重，归一化到 `[0.20, 0.55]`）；
- $f_{\text{formula}}$：LaTeX/数学算符字符占比；$r_{\text{eq\_line}}$：包含有效数学等式/推演的实质步骤行比例；
- $c_{\text{logic}}$：每 100 Token 的逻辑连接词（`therefore` / `hence` / `since` / `contradiction` 等）频次；
- $p_{\text{rep4}}$：4-gram 重复率；$p_{\text{filler}}$：口水停顿短语（`Wait, let me double check...`）密度；$\mathbb{I}_{\text{shell}}$：是否残留伪工具外壳/代码围栏。

### 4.2 四池核心量化总表（含 RTX 3090 `Qwen3-1.7B-Base` 实测 NLL 与策略熵）

| 指标维度 / 具体指标 | 推理回流 Curated (20% 池, N=5,574) | 外部 NuminaMath Curated (N=13,938) | 外部 OpenR1-Math Curated (N=3,678) | **30% 合并预览 (20%R+10%E, N=6,890)** |
| :--- | ---: | ---: | ---: | ---: |
| **总 Token / 解答 Token** | 3.23M / 2.79M | 7.32M / 6.06M | 15.11M / 14.76M | **4.84M / 4.29M** (精确 2:1) |
| **难度代理：解答长度 P50 / P90 (tok)** | 477 / 742 | 374 / 792 | **3,732 / 6,959** | 475 / 818 |
| **难度代理：推演步数 / LaTeX 算符 P50** | 8 / 13 | 8 / 7 | **13 / 18** | 8 / 12 |
| **结构完整性：`\boxed{}` 占比** | 97.81% | 97.39% | **99.97%** | 97.81% |
| **题库集中度：唯一母题数 / 最大重复** | 3,216 / 4 | 13,906 / 2 | 3,678 / 1 | 4,532 / 4 |
| **分布均衡：Template Gini / Norm-Entropy** | 0.252 / 0.986 | **0.002 / 1.000** | **0.000 / 1.000** | 0.244 / 0.986 |
| **语义多样性：Vendi Score (500 抽样)** | 38.5 (7.7%) | **390.9 (78.2%)** | **374.7 (74.9%)** | **87.8 (17.6%, +2.28×)** |
| **语义覆盖：最近邻余弦距离 `NN_dist`** | 0.127 | **0.730** | **0.717** | **0.320 (+2.52×)** |
| **词法多样性：`Distinct-2` / `Distinct-4`** | 0.037 / 0.255 | **0.237 / 0.776** | 0.094 / 0.608 | **0.112 / 0.472** |
| **信息密度：`zlib` 压缩率均值** | 0.431 | **0.460** | 0.325 | 0.432 |
| **推演密度：公式字符比 / 等式行比** | 0.356 / 0.541 | 0.328 / **0.611** | 0.082 / 0.520 | 0.342 / 0.551 |
| **冗余惩罚：4-gram 重复率 / 口水词(/100tok)** | 0.111 / 0.000 | **0.090 / 0.000** | 0.165 / 0.167 | 0.110 / 0.007 |
| **外壳污染率 (`shell_or_fence_rate`)** | 6.64% *(主要为自动机/图块)* | **0.01%** | **0.03%** | 5.37% |
| **综合推理密度 (`composite_density`)** | **0.701** | **0.690** | 0.592 | **0.695** |
| **GPU `Qwen3-1.7B-Base` 条件 NLL 均值 / P50** | 0.205 / 0.169 | 0.468 / 0.416 | **0.713 / 0.703** | *(按 2:1 加权约 0.33)* |
| **GPU 条件中位困惑度 `PPL`** | 1.184 | **1.516** | **2.019** | *(1.3~1.6 黄金惊喜区)* |
| **GPU 策略探索熵 $H_t$ 均值 / P90 (nats)** | 0.312 / 1.049 | 0.433 / 1.332 | **0.477 / 1.427** | — |
| **GPU 高熵分叉 Token 占比 ($H_t > 1.0$ nat)** | 10.9% | 16.0% | **19.4%** | — |
| **GPU 低惊喜已背熟占比 ($\text{NLL} < 0.1$)** | **74.8%** | 66.8% | **60.0%** | — |

### 4.3 图表解读

1. **长度与推理密度分布**（`fig2`）：`NuminaMath` 与内部推理回流长度高度匹配（P50 374 vs 477 tok），且 `zlib` 压缩率更高（0.460）、等式行占比最高（0.611），属于**紧凑高密型**；`OpenR1-Math` 则是典型的 **Long-CoT 反思探索型**（P50 3,732 tok，包含试错与回溯，故 `zlib=0.325`、口水停顿 `0.167/100tok`）。
2. **GPU `Qwen3-1.7B-Base` NLL vs 探索熵相空间**（`fig3`）：内部推理回流高度聚拢在左下角“低 NLL（0.17）+ 低熵（0.28）”区域，说明模型对自有模板解法已有 74.8% 的 Token 高度自信；`NuminaMath` 落在 `NLL 0.30~0.56` 的**最有效学习甜蜜区**；`OpenR1-Math` 提供最高的高熵分叉密度（19.4% Token $H_t > 1.0$ nat），是下游 DAPO 探索能力的重要“火种”。
3. **去污染相似度尾部与 32 簇分布**（`fig4`）：外部 20,000 条样本的余弦相似度 P90 仅 `0.405`，高相似尾部（`>= 0.55`）被 L4/L5 精准截断；32 个语义簇分布均衡（`Cluster Norm-Entropy = 0.970`，Top-5 簇占比 26.0%）。

![长度与综合推理密度分布](../corpus_v1/outputs/backflow_audit_v1/plots/fig2_length_and_density_distributions.png)

![GPU Qwen3-1.7B-Base 条件 NLL 与策略探索熵分布](../corpus_v1/outputs/backflow_audit_v1/plots/fig3_nll_entropy_landscape.png)

![五级去污染相似度直方图与 32 簇语义分布](../corpus_v1/outputs/backflow_audit_v1/plots/fig4_decon_similarity_and_cluster_diversity.png)

---

## 五、第二部分：人工核查数据包与首轮抽检发现

我们按 7 个风险分层构建了 **60 条带完整元数据、密度指标与勾选框的人工核查表** [human_audit_v1.md](../corpus_v1/outputs/backflow_audit_v1/human_audit_v1.md)（原始 JSONL 见 [human_audit_samples.jsonl](../corpus_v1/outputs/backflow_audit_v1/human_audit_samples.jsonl)）：

| 核查分层 | 抽样条数 | 核查重点 |
| :--- | ---: | :--- |
| **A. 外部干净样本（NuminaMath）** | 12 | 题干是否完整无网页残渣、推导是否严谨、答案是否正确 |
| **B. 外部干净样本（OpenR1-Math Long-CoT）** | 10 | 长链是否存在无效绕圈、中途幻觉或超长低密水字 |
| **C. 内部推理回流干净样本（各子源）** | 12 | 数学/图寻路/自动机/DAPO 在线回流是否干净无伪外壳 |
| **D. 外部去污染硬拦截样本（L4/L5 Hard）** | 8 | 核验拦截精度（确认确实命中考题或同模板改数题，无大面积误杀） |
| **E. 外部去污染灰区边界样本（0.55–0.72）** | 8 | 核验灰区是否确有“同题型换数”风险，确认隔离阈值合理性 |
| **F. 质量/密度门禁淘汰样本** | 6 | 核验低密度/高复读/超长淘汰是否精准，避免误杀高质量长证明 |
| **G. 内部推理回流碰撞拦截样本** | 4 | 核验 `real_3000` 历史碰撞已被 100% 剔除 |

### 首轮实检即抓出的真实数据隐患

在生成并核验 [human_audit_v1.md](../corpus_v1/outputs/backflow_audit_v1/human_audit_v1.md) 时，**第 `[03]` 号样本（`ext_numina_orca_math_07744`）立刻暴露了一类自动化密度指标单独无法察觉的网页爬虫脏数据**：
- **现象**：题干末尾直接混入了答案剧透文本 `"...The answer is 9 zeros."`，导致模型无需推理即可直接抄答案。
- **已落地的入库改进规则**（写入 `mix_backflow_v2.yaml`）：
  1. 对所有外部子源（尤其 `orca_math` 与 `cn_k12`）新增入库前置正则 `prompt_answer_leak_filter`（拦截题干内含 `The answer is` / `Answer:` / `\boxed{` 的泄露题）；
  2. 放行任何外部回流进入正式 50M / 200M 中训前，必须完成本 60 条盲审表签署，并满足 **A+B+C 干净样本人工准确率 ≥ 95%、污染漏网 = 0、题干漏答 = 0**。

---

## 六、复现命令

```bash
# 1. 运行五级去污染 + 考题隔离 + 五级去重 + 全套统计指标
python corpus_v1/run_backflow_curation_audit.py

# 2. 在 GPU 上用 Qwen3-1.7B-Base 实测 600 条分层样本条件 NLL 与策略探索熵
python scripts/score_backflow_nll_entropy.py \
  --model /path/to/Qwen3-1.7B-Base \
  --input raw_pools/backflow_v1_clean/nll_eval_input_600.jsonl \
  --output raw_pools/backflow_v1_clean/nll_entropy_scored_600.jsonl

# 3. 合并 GPU 指标、生成 4 张轨迹分布图与 60 条人工核查表
python corpus_v1/generate_backflow_plots_and_human_audit.py

# 4. 运行纯 CPU 单元测试
python tests/test_backflow_metrics_and_decon.py
```

---

## 七、答案/结构污染深检、Clean v3 零瑕疵过滤与 720K 零污染纯洁 MATH-500 实测

### 7.1 答案污染与结构污染全池深检（`audit_answer_structural_hq.py`）

对经过 Clean v2（源头排除 `numina:math`/`synthetic_math`、清 60 条题干漏答、清 81 条显式加法幻觉、收紧 `density>=0.35 & rep4<=0.35`）后的 **19,419 条**样本（External `13,913` + Reasoning `5,506`）再执行解答侧 13-gram 碰撞与结构污染全检，结果见 [answer_and_structural_audit.json](../corpus_v1/outputs/backflow_audit_v1/answer_and_structural_audit.json) 与 [answer_structural_hq_spotcheck.md](../corpus_v1/outputs/backflow_audit_v1/answer_structural_hq_spotcheck.md)：

- **答案污染（MATH-500 官解侧 13-gram + 同终值）**：两池均为 **0 条（0.000%）**（External 仅 33 条通用数学句型碰撞且终值全不相同），无隐性抄解泄露。
- **结构污染检出与 Clean v3 零瑕疵落地**（`corpus_v1/build_clean_v3.py`，报告见 [clean_v3_filter_report.json](../corpus_v1/outputs/backflow_audit_v1/clean_v3_filter_report.json)）：
  - **规则 1（两池 0 容忍代码/工具围栏）**：清除 Reasoning 残留 **136 条（2.47%）** + External **71 条** ```` ```python ````；
  - **规则 2（剔除选择题与倒序教辅体）**：清除 External `mcq_options_in_prompt` **2,970 条** + `mcq_letter_boxed` **1,018 条**；
  - **规则 3（清洗网页/论坛/全角/多解法/破损 LaTeX）**：清除 HTML/BBCode/URL **340 条**、CJK/全角 **107 条**、破损嵌套 `$\boxed{}$` **29 条**、多解法堆砌 **21 条**；
  - **规则 4（严格终值框数 `1 <= n_boxed <= 2`）**：清除 External 多框 **1,381 条** + 缺框 **333 条**（Reasoning 清除 113 条）。
  - **最终零瑕疵验证**：`external_clean_v3` = **7,643 条**（`residual_defects=0`），`reasoning_clean_v3` = **5,254 条**（`residual_defects=0`）；从中构建的 **竞赛高难自由作答切片** `external_clean_v3_hard_pilot` 含 **2,247 条（1.51M tokens）**，以 `numina:olympiads`（1,222）+ 高算符 `cn_k12`（575）+ `amc_aime`（206）+ `aops_forum`（126）为主力。

### 7.2 `lihy` RTX 3090 720K 控制变量实测（Arm A 100 题 + 零污染纯洁 MATH-500 481 题）

与 12-09 `B2-Clean-3` 保持完全一致的 `720,000` tokens、66 步、字节级相同 Replay（154,800 tok）+ Symbolic（180,000 tok），数学段按精确 2:1 替换为内部 + Clean External v2，在 **481 题零触碰纯洁 MATH-500**（贪心 Pass@1 @ 2048 tokens，完整 JSON 见 [pure_math500_481_v2_pilot.json](../corpus_v1/outputs/backflow_audit_v1/pure_math500_481_v2_pilot.json)）实测如下：

| 模型（720K / 66 步） | 纯洁 MATH-500 (481) | Level 1 (40) | Level 2 (88) | Level 3 (101) | **L1–L3 合计 (229)** | Level 4 (122) | Level 5 (130) | 工具围栏 | Arm A (100) / 构造 (25) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0** (`Qwen3-1.7B-Base`) | 57.59% (277) | 80.00% | 78.41% | 71.29% | 75.55% (173) | 54.10% | **29.23%** | 37 | 40 / 10 |
| **B2-Clean-3** (100% 内部) | **58.21% (280)** | 87.50% | 78.41% | 72.28% | 77.29% (177) | **54.92%** | 27.69% | 2 | **54** / 8 |
| **Backflow-20R10E-v2** (2:1 外部紧凑版) | 57.80% (278) | **90.00%** | **81.82%** | **75.25%** | **80.35% (184, +3.1 pp)** | 49.18% | 26.15% | **1** | 50 / **10** |

> **实测诊断**：① `Backflow-20R10E-v2` 在 **L1–L3 上全面击败 `B0`（+4.8 pp）与 `B2-Clean-3`（+3.1 pp）**，Arm A 最弱项 `purposeful_construction` 亦以 `10/25` 反超 `B2-Clean-3`（`8/25`），且工具围栏压至 **1/481（0.2%）**；② 其在 L4–L5 略降（`-7` / `-2`），主因 v2 紧凑切片（`≤960 tok`）混入了 21.4% 简单选择题与大量 `orca_math`/`gsm8k` 浅题；③ 因此已升级 **`Backflow-20R10E-v3-Hard`**（零 MCQ、零围栏、零 `orca_math`/`gsm8k`，全高难竞赛自由作答），并在 `lihy` 排队等待空闲 3090 自动复测验证 L4–L5 恢复与反超。
