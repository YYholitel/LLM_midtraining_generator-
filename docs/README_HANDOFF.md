# GPU 协作交付说明（2026-12-11）

## 1. GitHub 代码仓库（执行人直接登录拉取）
- 仓库：`https://github.com/YYholitel/LLM_midtraining_generator-`
- 分支：`main`（推荐检出最新提交）
- 仓库内已包含：
  - 完整执行指令：[docs/RUNNER_PROMPT.md](RUNNER_PROMPT.md)
  - 标准 Agent Skill：[../.agents/skills/remote-gpu-runner/SKILL.md](../.agents/skills/remote-gpu-runner/SKILL.md)

## 2. 配套离线权重与数据包目录结构（由项目方另行发送）
```text
LLM_midtraining_handoff_20261211/
├── RUNNER_PROMPT.md                    # 完整中文执行指令（与 GitHub 同步）
├── SKILL.md                            # 标准 Agent Skill（与 GitHub 同步）
├── README_HANDOFF.md                   # 本说明文件
├── SHA256SUMS.txt                      # 包内所有文件的 SHA-256 校验清单
├── checkpoints/
│   ├── B2_50M/                         # 已有 B2 @ 50M HF 权重（~3.22 GiB，已剔除优化器状态）
│   └── B2_DAPO_150/                    # 已有 B2 + DAPO @ 150 HF 权重（~7.58 GiB）
└── data/
    ├── ordered_rl_prompts.jsonl        # 24,597 题对齐 RL 题池（前 32 题为固定探针）
    ├── rl_prompts_pool.jsonl           # 原始 24,597 题 RL 题池
    ├── dapo_step_logs_B2.jsonl         # B2 + DAPO 150 步历史逐步遥测
    ├── dapo_telemetry_B2.json          # B2 + DAPO 150 步汇总遥测
    └── backflow_v1_clean/              # 已通过 L1-L5 五级去污染的洁净回流初版池
        ├── reasoning_backflow_curated.jsonl
        ├── external_backflow_curated.jsonl
        └── combined_30pct_20R_10E_preview.jsonl
```

## 3. 未打入离线包、请用命令直接拉取的公开模型与语料
- 基座模型 `Qwen3-1.7B-Base`：`python scripts/download_models.py --models qwen3-1.7b-base`
- 外部同量级参考模型：`Qwen/Qwen2.5-Math-1.5B`、`Qwen/Qwen3-1.7B`
- 通用 Replay 与公开外部语料：`FineWeb-Edu` / `Dolmino`、`AI-MO/NuminaMath-CoT`、`open-r1/OpenR1-Math-220k`

## 4. 离线包解压与完整性校验
```bash
unzip LLM_midtraining_handoff_20261211.zip
cd LLM_midtraining_handoff_20261211
sha256sum -c SHA256SUMS.txt
```
