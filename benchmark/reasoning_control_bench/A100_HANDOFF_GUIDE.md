# A100（1–2 天）完整 6 阶段实验交接指南（`reasoning_control_bench_v4_2day_a100_pack.zip`）

**SSH 接棒请先用 [SSH_HANDOFF.md](SSH_HANDOFF.md) 的五行命令。** 下文第二、三节仅用于手工运行 Bash 脚本。两种入口选其一即可。SSH 模式会自动扫描、冒烟、后台运行并核验回传包。

本压缩包**自带全部冻结评测数据（2,028 条探针）+ 我们清洗/去污/人工核查好的核心训练语料 `Backflow-v3-Clean`（12,897 条数学轨迹）+ 历史 14 模型基线 + 6 阶段一键脚本**。全程完全离线，**支持 `--resume` 断点续跑**，每完成一个阶段自动更新打包 **`a100_return_results.tar.gz` 和 `a100_return_results.zip`**（自动排除数 GB 模型权重，回传包保持轻量）。

---

## 一、6 阶段运行顺序（先稳评保底，后用我们的语料训模型对照）

| 阶段 | 脚本 | 预计耗时（单卡 A100） | 内容与产出 |
|---|---|---:|---|
| **Stage 1** | `run_eval.py` | ~20–40 min | 全模型 2,028 探针主表 + `ICC(mu)` 跨题方差分解 + 跨套件阈值迁移 |
| **Stage 2** | `mitigation_eval.py` | ~30–60 min | 零训练缓解对比：Raw vs. **问题条件零锚点相减** vs. 4-Shot ICL vs. AB/BA 两两比较 vs. 0–100 口述置信度 |
| **Stage 3** | `layer_probe.py` | ~15–25 min | 逐层 `L0..L_max` 残差流 5 折成对几何探针 + `ICC(mu)` + `Cos(Unembed)` |
| **Stage 4** | `cot_and_sc_eval.py` | ~2–5 h | 全量 1,704 条贪心 CoT + `SC-8`（$k=8, T=0.7$）自洽投票校准分解 |
| **Stage 5** | `live_allocation_eval.py` | ~3–6 h | 120 道六域真题实采 `N=8` 精确有理数判分 + 512 排列等预算分配 + 6 域 LOFO 重试 |
| **Stage 6** | `stage6_backflow_sft.py` | ~2–6 h | **使用我们自带的 `backflow_v3_clean`（12,897 条）单卡纯 PyTorch 训练**（≤4.5B 全参 BF16；>4.5B 纯 PyTorch rank-32 LoRA 自动合并回标准 HF 权重，零 peft/FSDP 依赖），自动选最多 2 个 Base 模型（优先 1 个 Qwen Base + 1 个 Llama Base），训完自动跑 Stage 1–3 输出 `stage6_before_after.md`！ |

---

## 二、一键运行命令

```bash
unzip reasoning_control_bench_v4_2day_a100_pack.zip
cd reasoning_control_bench_v4

# 方式 A（推荐）：把 models_a100.json 里的 /path/to/... 改成 A100 本地真实路径后启动
nohup bash run_a100_fullday.sh --config models_a100.json > fullday.log 2>&1 &
tail -f fullday.log

# 方式 B：如果所有权重都在同一个目录（如 /data/models），直接自动扫描跑全部 6 阶段
nohup bash run_a100_fullday.sh --auto-discover /data/models > fullday.log 2>&1 &

# 可选：如果只想单独先跑 Stage 6 训练对照：
STAGES="6" bash run_a100_fullday.sh --config models_a100.json
```

---

## 三、跑完发回什么？

直接把脚本自动生成的 **`a100_return_results.zip`**（或 `a100_return_results.tar.gz`，两者内容完全一致，约 10–50 MB，不含大模型权重文件）发回即可。训练好的新模型权重保留在 A100 本机 `results_a100/stage6_backflow_sft/runs/*/checkpoint/` 供后续按需评测。
