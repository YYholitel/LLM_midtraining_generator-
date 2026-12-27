# A100 一整天（24h）满血实验交接指南（`reasoning_control_bench_v3_fullday_a100_pack.zip`）

本压缩包**自带全部冻结数据（2,028 条探针 + SHA-256 校验）、历史 14 模型基线与 5 阶段一键脚本**，完全离线运行，**支持 `--resume` 断点续跑，且每完成一个阶段自动更新打包 `a100_return_results.tar.gz`**（即使中途停机也不会丢任何已跑完结果）。

---

## 一、5 个阶段的实验设计（按论文含金量从高到低自动串行，总计约 8–18 小时）

| 阶段 | 脚本 | 预计耗时（A100 80GB） | 产出与论文对应章节（直接冲 ICML/NeurIPS Accept） |
|---|---|---:|---|
| **Stage 1** | `run_eval.py` | ~20–40 min | **主表（诊断 + ICC 方差分解）**：全模型 × 2,028 探针 × `bare_logit / chat_logit / chat_cot`，输出 `Rank / AUROC / Indep@0 / Calib@b* / 5-Fold CV / Irreducible Drift / ICC(mu)` 与跨套件阈值迁移 |
| **Stage 2** | `mitigation_eval.py` | ~30–60 min | **核心方法表（零训练校准缓解）**：对比 Raw vs. **问题条件零锚点相减 $s(x_i,y)-s(x_i,y_\varnothing)$** vs. 4-Shot 平衡 ICL vs. 去位置偏置两两比较（AB/BA） vs. 0–100 口述置信度 |
| **Stage 3** | `layer_probe.py` | ~15–25 min | **机理图（逐层表征几何）**：单次前向提取 `L0..L_max` 残差流，5 折成对分组 CV 绘制逐层 `Diff-Rank` vs. `Global-Indep` vs. `ICC(mu)` vs. `Cos(W_yes - W_no)` 曲线 |
| **Stage 4** | `cot_and_sc_eval.py` | ~2–5 h | **硬核消融（全量 CoT + SC-8 自洽投票）**：在全部 1,704 条文本探针跑满贪心 CoT，并在 `original_step + multistep_sixdomain` 上跑 `k=8, T=0.7` 自洽投票，直接检验“多采样 CoT 投票能否消除跨题漂移” |
| **Stage 5** | `live_allocation_eval.py` | ~3–6 h | **端到端闭环（非 Qwen 实跑测试时算力分配）**：在 120 道六域竞赛真题上实采 `N=8` 解、精确有理数判分、模型自打分，直接跑等预算分配（`Uniform` vs `Abs-Verifier` vs `Within-Problem Margin` vs `Adaptive`）与 6 域 LOFO 跨未知域重试 |

---

## 二、建议跑的模型清单（写入 `models_a100.json`，有哪个填哪个，缺的自动跳过）

1. **P0 · 非 Qwen 跨家族强模型（最优先，彻底堵死“仅 Qwen 单家族”质疑）**
   - `Llama-3.1-8B-Base`、`Llama-3.1-8B-Instruct`
   - `Mistral-7B-Instruct-v0.3` / `Gemma-2-9B-it`（机上有哪个装哪个）
2. **P0 · 推理蒸馏 & 数学强模型（验证长 CoT 蒸馏 / 更大尺度是否消除 $\mu(x_i)$）**
   - `DeepSeek-R1-Distill-Qwen-7B`、`DeepSeek-R1-Distill-Llama-8B`（以及 `14B` / `32B` 若有）
   - `Qwen2.5-Math-7B-Instruct`
   - `Qwen3-8B` / `Qwen3-14B` 官方后训练版
3. **P1 · 尺度与中训节点补全**
   - `Qwen3-4B-Base`、`Qwen3-4B-Midtrain-*`、`Qwen3-8B-Base`、`Qwen3-14B-Base`（Stage 1–3 仅几十秒/模型）

---

## 三、一键运行命令（直接后台挂一天）

```bash
unzip reasoning_control_bench_v3_fullday_a100_pack.zip
cd reasoning_control_bench_v3

# 方式 A（推荐）：把 models_a100.json 里的 /path/to/... 改成 A100 本地真实路径（不存在的会自动跳过）
nohup bash run_a100_fullday.sh --config models_a100.json > fullday.log 2>&1 &
tail -f fullday.log

# 方式 B：如果所有权重都在同一个根目录（如 /data/models），直接自动扫描跑全 5 阶段
nohup bash run_a100_fullday.sh --auto-discover /data/models > fullday.log 2>&1 &

# 可选参数：
# 1) 测 14B/32B 显存不够时，把 Stage 1-3 也切 bf16：
#    DTYPE_LOGIT=bf16 bash run_a100_fullday.sh --config models_a100.json
# 2) 只跑前 3 阶段（约 1 小时出全部主表+缓解表+逐层机理图）：
#    STAGES="1 2 3" bash run_a100_fullday.sh --config models_a100.json
```

---

## 四、跑完发回什么？

每完成一个 Stage，脚本会自动刷新打包 **`a100_return_results.tar.gz`**（全 5 阶段跑完也只有约 10–50 MB，含全部 `leaderboard.md / .csv / .tex`、`layer_probe_curves.csv`、`summary.json` 与逐题 `raw/` 日志）。直接把 **`a100_return_results.tar.gz`** 发回即可。
