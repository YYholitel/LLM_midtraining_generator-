# RL 高质量回流、双轨改写与四重防污染协议（`rl_backflow_v1`）

对应实现：
- 回流与双轨改写引擎：[corpus_v1/rl_backflow.py](../corpus_v1/rl_backflow.py)
- 4 层风险盲审与 95% 门禁：[corpus_v1/audit_backflow.py](../corpus_v1/audit_backflow.py)
- 分支预设配置：[corpus_v1/configs/mix_v1.yaml](../corpus_v1/configs/mix_v1.yaml)（`mode_presets.backflow_rewrite_v2`）

---

## 1. 动机：替代伪 `branch_env`

50M 实测取证表明，旧版 `branch_env` 在答案后附加工具/验证围栏会导致闭卷评测时围栏率翻倍并拉低 MATH-500 与 120 题高难诊断分数；同时 682 母题重复采样（单题高达 192 条）触发 OOD 过拟合。

`backflow_rewrite_v2` 用两条干净、可验证、防污染的新物理分支取代旧 `branch_env`：
- **轨 A（`branch_backflow_clean`）**：从 RL 甜区题组中筛选高信息密度正确轨迹，题干不可变，经去噪精炼、去壳和确定性复验后入库。
- **轨 B（`branch_rewrite_verified`）**：从 RL 难题（`pass_rate <= 4/8`）出发改写造新题，必须附带纯 SymPy/Python 验算代码并在隔离沙箱（`python -I` + AST 静态安全白名单）中实跑通过且与 `\boxed{...}` 符号等价，才允许剥壳入库。

---

## 2. 四道自动质量漏斗

1. **甜区难度过滤**：按 `prompt_id` 统计 `group_pass_rate`；`8/8` 全对题直接丢弃；`2/8 ~ 6/8` 进轨 A 候选；`1/8` 高风险默认不直入轨 A（防蒙对）；`0/8 ~ 4/8` 进轨 B 改写种子池。
2. **轨迹健康硬门禁**：要求 `stop_reason == "stop"`、响应长度 `150 ~ 1,400 tokens`、零 N-gram 死循环、零 ` ```python / ```output / Action: verify / <think> ` 残留。
3. **过程一致性与终值复验**：过滤掉无推导直接猜 `\boxed{}` 的轨迹；改写精炼后重跑冻结 `MathVerifier`（或符号等价检查）。
4. **单母题封顶与解法去重**：每道母题最多入库 **3 条**轨迹，且同题轨迹间 5-gram Jaccard **< 0.70**。

---

## 3. 四重防污染机制

| 层级 | 防护对象 | 强制实现 |
| :--- | :--- | :--- |
| **层 1：改写前阻断（Pre-Rewrite Gate）** | 241 数学、500 跨域、MATH-500、AIME24、GSM8K、16 状态开发集 | 原始母题过 `template_hash` + 13-gram 倒排索引 + LaTeX 数学规范式指纹，命中立即丢弃，**严禁拿考场题去改写**。 |
| **层 2：RL 世代物理隔离（Generation Split）** | 防止第 1 轮 RL 题回流进第 2 轮中训后又进入第 2 轮 RL 探针/评测 | 拒绝已消费或预留给 `Pool_RL_Fresh` 的题；每次运行输出 `consumed_by_midtrain_hashes.json`，永久加入下一轮 RL 排除名单。 |
| **层 3：改写后复检（Post-Rewrite Gate）** | 防止强模型改写后字面变化但语义/数学结构撞车公开考场 | 新题干与新轨迹重跑 `Decontaminator` + **5-gram MinHash/Jaccard（≥ 0.65 硬拦截，≥ 0.50 标入人工高风险层）** + 规范数学式指纹。 |
| **层 4：风格与防坍缩守卫** | 防止聊天外壳污染和自我退化（Model Collapse） | 剥离聊天开场白与 `<think>`；单母题 ≤ 3 条；打包阶段强制保持 **≥ 30% 通用 Replay**。 |

---

## 4. 4 层风险抽检人工核查与 95% 门禁

```bash
# 1. 运行回流与双轨改写（纯 CPU 冒烟加 --mock；正式运行传 --api_base 与 --model_name）
python -m corpus_v1.rl_backflow \
  --rollouts /path/to/rollout_examples.jsonl \
  --output_dir /path/to/backflow_out \
  --fresh_rl_pool /path/to/pool_rl_fresh.jsonl \
  --extra_blacklist /path/to/math500_test.jsonl \
  --api_base http://127.0.0.1:8000/v1 --model_name Qwen3-32B

# 2. 导出 80 条 4 层风险盲审包（30% 低通过/近邻告警 + 30% 轨 B 新题 + 20% 长/自检 + 20% 轨 A 基线）
python -m corpus_v1.audit_backflow export \
  --input /path/to/backflow_out/branch_backflow_clean/clean_pool.jsonl \
  --input /path/to/backflow_out/branch_rewrite_verified/clean_pool.jsonl \
  --output_dir /path/to/backflow_audit \
  --sample_size 80

# 3. 回填 4 项 0/1 人工打分后执行 95% 门禁判定（Precision >= 95% 且疑似污染 == 0 方可放行）
python -m corpus_v1.audit_backflow score \
  --judgments /path/to/backflow_audit/audit_packet_scored.jsonl \
  --key /path/to/backflow_audit/audit_key.json \
  --output_dir /path/to/backflow_audit
```
