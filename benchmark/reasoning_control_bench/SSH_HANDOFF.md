# A100 评测交接

在已分配 A100 的 Linux 环境中使用已安装 PyTorch、Transformers 和对应 tokenizer 依赖的 Python 3.10+。只需在自己的 SSH 终端执行，保留自己的账号和密钥。仅加载可信的本地模型，原评测器会使用 `trust_remote_code=True`。本次没有训练。

## 1. 准备并回传清单

```bash
(
  set -e
  cd "$HOME"
  repo=LLM_midtraining_generator-
  if [ -d "$repo/.git" ]; then
    git -C "$repo" pull --ff-only origin main
  else
    git clone --depth 1 --branch main https://github.com/YYholitel/LLM_midtraining_generator-.git "$repo"
  fi
  cd "$repo/benchmark/reasoning_control_bench"
  git rev-parse HEAD
  python3 -B a100_ssh.py scan
)
```

如已有最新离线副本，直接在 `benchmark/reasoning_control_bench` 下运行最后两行。扫描前按集群要求限定 `CUDA_VISIBLE_DEVICES`。请发回打印的模型清单。运行目录默认为 `$HOME/rcbench_a100_024cca0`，里面的 `models_a100.json` 可以在首次开跑前调整。仓库中的同名文件是模板。若需在自定义位置扫描，请在首次扫描时追加一个或多个 `--root /可信模型路径`。已有配置自动沿用，如需重新扫描，给所有命令加相同的新 `--work /新的绝对路径`。

默认按常见名称扫描 /data、/models、/root、用户主目录及 Hugging Face 缓存。不会下载模型。优先选择原生 HF CausalLM 检查点，跳过自定义架构、量化权重和缺分片模型。请核对非标准目录名、HF 多个快照和中训节点。Base 用 bare_logit，Chat 额外用 chat_logit 和 chat_cot。Stage 4 和 5 沿用上游的 Chat 筛选，缺少对话模型会标为不完整。

## 2. 开跑和恢复

```bash
cd "$HOME/LLM_midtraining_generator-/benchmark/reasoning_control_bench" &&
python3 -B a100_ssh.py start
```

默认选一张当前可见、无计算进程、显存空闲超过 95% 的 A100，需要运行环境提供 CUDA 设备 UUID。若要统一 BF16，在首次 start 命令前设置 `export DTYPE_LOGIT=bf16` 并在恢复时保持相同配置。启动器会打印 PID，任务在独立会话中运行。调度器分配到期或主机回收仍会终止任务。不要在运行期间改动代码或权重。

启动器先用一个 7B 或 8B 模型按其配置跑 Stage 1，检查 GPU 记录和原始行数，通过后按顺序调用原版 `run_a100_fullday.sh`。每阶段启用上游 `--resume`，按已有完成标记复用结果。不同阶段缓存粒度不同，未完成的计算可能重跑。中断后在同一环境重新执行 start。输入、权重文件元数据或配置发生变化时应改用新目录。

## 3. 观察和交回

```bash
cd "$HOME/LLM_midtraining_generator-/benchmark/reasoning_control_bench"
tail -n 40 "$HOME/rcbench_a100_024cca0/fullday.log"
python3 -B a100_ssh.py status
```

每阶段后刷新两种包，`receipts.json` 包含最近快照的绝对路径、字节数和 SHA-256。`coverage.json` 记录缺失模型、协议或文件。只有完整性检查通过才标记 COMPLETE。中途截止且进程已停止时，执行 `python3 -B a100_ssh.py pack` 收取部分结果。PARTIAL 返回退出码 2，须连同缺项说明交回。包中包含本机路径和运行日志，请仅交给项目负责人。

请回传运行目录下的 `a100_return_results.tar.gz`、`a100_return_results.zip` 和 `receipts.json`，并汇报 5 份 Markdown 表的主要结果。ZIP 禁用 ZIP64，超过标准格式上限将明确报错。不要把 engine 目录下的中间 tar 当作最终交付。
