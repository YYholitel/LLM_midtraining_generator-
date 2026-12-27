# A100 SSH 交接 · v4

## 给执行 Agent 的五行命令

在 Linux 已分配的 A100 节点登录 SSH，进入 ZIP 所在目录。请用新的解压目录，避免和旧版混用。默认执行 1–6 阶段，**第六阶段包含真实训练**。

```bash
set -e
unzip -q reasoning_control_bench_v4_2day_a100_pack.zip
cd reasoning_control_bench_v4
python3 -B a100_ssh.py verify && python3 -B a100_ssh.py scan
python3 -B a100_ssh.py start
```

- 前提为 Bash、unzip、nvidia-smi、Python 3.10+、支持 CUDA 的 PyTorch、支持相应模型的 Transformers（建议 4.57.x）、safetensors、sentencepiece 和 protobuf。程序离线运行，包中没有模型权重和 Python 环境。确保调度器允许后台进程持续运行，至少留出两个训练后模型的存储空间。1–2 天是预估，受模型数和显存影响。
- 运行前按调度器分配限定可见 GPU。默认只选一张当前可见、无计算进程、显存空闲超过 95% 的 A100。优先使用 80GB。若受显存限制，可在首次启动前设置 `export DTYPE_LOGIT=bf16` 和 `export BATCH_GEN=4`，恢复时保持相同设置。
- 仅使用可信的本地 HF 权重，原脚本使用 `trust_remote_code=True`。至少需要一个 7B/8B 冒烟模型、一个有 chat_cot 的对话模型和一个可训练 Base，可以由两个模型满足。例为 Llama-3.1-8B 和 Llama-3.1-8B-Instruct。默认扫描 /data、/models、/root、用户目录和 Hugging Face 缓存。自定义模型目录时在首次 scan 后加 `--root /data/models`，可重复。不会下载模型。
- scan 打印模型路径和拟训练名单。核对后将清单发回负责人。扫描结果保存在 `$HOME/rcbench_a100_v4/models_a100.json`，可在首次 start 前修订。包内同名文件是手工配置示例。已有运行目录会复用清单。改用新目录时给 scan、start、status、pack 都加相同的 `--work /新目录`。只评测 1–5 时给这四个命令都加 `--eval-only`，默认使用独立的 `$HOME/rcbench_a100_v4_eval`。
- 如果已在解压目录，从第四行开始。若要检查整个离线包，执行 `sha256sum -c SHA256SUMS`。历史 3090 结果位于 `results/` 与 `outputs/l2_math_1227/`，不参与本次运行。

## 运行、恢复与交回

start 会打印 PID、GPU 和日志位置。先对一个 7B/8B 运行 Stage 1 冒烟，通过后自动运行全套。Stage 6 在 bare_logit 的 Base 候选中优先各取一个 Qwen 和非 Qwen，最多两个。请把非标准基座命名为以 -Base 结尾的名称。训练 1 轮，≤4.5B 全参，较大模型 LoRA。保存后自动复测 Stage 1、2、3，输出 `stage6_backflow_sft/stage6_before_after.md`。

```bash
tail -n 50 "$HOME/rcbench_a100_v4/fullday.log"
python3 -B a100_ssh.py status
```

中断后在同一目录重新执行 start。按上游完成标记复用已完成的模型和阶段，Stage 6 训练中断会从该模型起点重训，无法按优化器步恢复。不要在运行中变动代码、权重或配置。进程停止且需提前收回结果时执行 `python3 -B a100_ssh.py pack`。部分完成时退出码为 2。

每阶段后刷新运行目录的 `a100_return_results.tar.gz`、`a100_return_results.zip` 和 `receipts.json`。请回传这三个文件和六阶段摘要，注明运行路径、大小和 SHA-256。以 `coverage.json` 的 COMPLETE 为准，PARTIAL 要附缺项和错误日志。结果包含运行路径和日志，仅交给项目负责人。权重保留在运行目录 `results/stage6_backflow_sft/runs/*/checkpoint/`，不进入回传包。
