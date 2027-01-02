# Commit Changelog

每次更新自动记录提交时间戳、本次改动内容与涉及文件。

## [2027-01-02 23:28:22+08:00] 归档 lihy 双 3090 全部 10 模型精确 DLA、前向 Hook 因果消融及 1.7B 全生命周期 MATH-500 实测结果

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage8_lihy_dla/summary_lihy_dla_10models.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage8_lihy_dla/summary_lihy_dla_10models.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage8_lihy_dla/summary_lihy_dla_10models.md`

## [2027-01-02 23:12:32+08:00] 精准压版使 ICML 2027 主文严格落在 8.0 页（Impact Statement 与参考文献从第 9 页起，总计 13 页）

将定性特征对比表移入附录 E、优化双栏浮动体间距与图幅，用本地 Tectonic 实编校验 J:\\projects\\VeriDrift_ICML2027_latest.pdf 严格满足 ICML 8.0 页正文红线，同步刷新 Overleaf 压缩包。

- **Changed files:**
  - `M` `paper/main.tex`
  - `M` `paper/sections/01_intro.tex`
  - `M` `paper/sections/03_benchmark.tex`
  - `M` `paper/sections/04_main_results.tex`
  - `M` `paper/sections/05_mechanism_mitigation.tex`
  - `M` `paper/sections/06_downstream_and_training.tex`
  - `M` `paper/sections/07_related_conclusion.tex`
  - `M` `paper/sections/08_appendix.tex`
  - `M` `paper/tables/tab_comparison.tex`
  - `M` `paper/tables/tab_stage5_6_downstream.tex`

## [2026-12-31 17:08:12+08:00] 合入 A100 10 模型补充实测（MATH-500-100 外部跨题掉分 -12.40 pp、零模板重叠 LOTO/LODO/LOSO、零样本读出替换）、Stage 6 McNemar 检验及 Table 2 OOF-5F 列

归档 10 模型 GPU 补充实验至 results_a100_20261229/stage7_gpu_supplement/，将全部实测数据写入摘要、正文 4/5/6/7 节及附录 C Table A4；补齐 Stage 6 精确 McNemar 显著性检验（4B p=0.0127, 8B p=0.0490）与 Table 2 OOF-5F 列及 17 配置说明，通过全套 LaTeX/BibTeX/12 张表防溢出校验并更新 veridrift_icml2027_overleaf.zip。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage7_gpu_supplement/summary_gpu_supplement.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage7_gpu_supplement/summary_gpu_supplement.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage7_gpu_supplement/summary_gpu_supplement.md`
  - `M` `paper/main.tex`
  - `M` `paper/sections/01_intro.tex`
  - `M` `paper/sections/04_main_results.tex`
  - `M` `paper/sections/05_mechanism_mitigation.tex`
  - `M` `paper/sections/06_downstream_and_training.tex`
  - `M` `paper/sections/07_related_conclusion.tex`
  - `M` `paper/sections/08_appendix.tex`
  - `M` `paper/tables/tab_stage1_main.tex`

## [2026-12-31 16:44:43+08:00] 收紧 VeriDrift 跨题验证论证并补齐 2026–2027 相关工作

区分同题排序、跨题排序和留出阈值，明确线性探针的模板边界。新增 6 篇研究，纠正 VerifyBench 同名误引与 BrokenMath 版本。复核 17 个配置及 4B/8B 前后记录，统一附录显示精度。38 条引用闭合，Overleaf 包独立编译通过，正文 8 页。

- **Changed files:**
  - `M` `paper/main.tex`
  - `M` `paper/refs.bib`
  - `M` `paper/sections/01_intro.tex`
  - `M` `paper/sections/03_benchmark.tex`
  - `M` `paper/sections/04_main_results.tex`
  - `M` `paper/sections/05_mechanism_mitigation.tex`
  - `M` `paper/sections/06_downstream_and_training.tex`
  - `M` `paper/sections/07_related_conclusion.tex`
  - `M` `paper/sections/08_appendix.tex`

## [2026-12-31 16:24:17+08:00] 同步更新 REBUTTAL_NOTES.md 补充 DLA 精确逐层分解与前向 Hook 因果消融项

- **Changed files:**
  - `M` `paper/REBUTTAL_NOTES.md`

## [2026-12-31 16:23:42+08:00] 为一键式 GPU 补充实验包新增精确 Direct Logit Attribution (DLA) 逐层分解与前向 Hook 因果消融并通过 Qwen2 端到端实测

- **Changed files:**
  - `M` `benchmark/reasoning_control_bench/README_GPU_SUPPLEMENT.md`
  - `M` `benchmark/reasoning_control_bench/run_gpu_supplement.py`

## [2026-12-31 15:54:31+08:00] 采用标题 A（验证推理训练能否产出可靠验证器）并补全附录 D（14-Checkpoint 全表与 Backflow-v3-Clean 实测审计）及一键式 GPU 补充实验包

将 ICML 2027 论文标题、摘要、引言与结论统一为 Does Training on Verified Reasoning Produce Reliable Verifiers?，在 6.1 节与附录 D 实事求是展开 14 个 RTX 3090 生命周期权重全表及 Backflow-v3-Clean 12897 条（5254 内部验证 + 7643 外部、16 域、去污染余弦上限 0.548）完整审计；同步升级 run_gpu_supplement.py 并打包端到端自测通过的 veridrift_gpu_supplement_oneclick.zip 与 veridrift_icml2027_overleaf.zip。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/README_GPU_SUPPLEMENT.md`
  - `M` `benchmark/reasoning_control_bench/run_gpu_supplement.py`
  - `A` `benchmark/reasoning_control_bench/run_gpu_supplement_oneclick.sh`
  - `M` `paper/main.tex`
  - `M` `paper/sections/01_intro.tex`
  - `M` `paper/sections/06_downstream_and_training.tex`
  - `M` `paper/sections/07_related_conclusion.tex`
  - `M` `paper/sections/08_appendix.tex`

## [2026-12-31 15:41:48+08:00] 新增 ICML 2027 Rebuttal 备忘录（记录无模板重叠 LOTO/LODO 探针、MATH-500 外部对照与前沿 API 补强命令）

- **Changed files:**
  - `A` `paper/REBUTTAL_NOTES.md`

## [2026-12-31 15:40:37+08:00] 修复 Stage 3 探针表与论证（公开 Final-L Ridge vs u_L 落差与模板共享边界），并升级无泄漏 LOTO/LODO 与中点白化 LDA 探针脚本

更新 tab_stage3_layer.tex 与 05_mechanism_mitigation.tex 透明报告固定最终层 Final-L Ridge (20.0-55.8%) 与纯配对差方向 u_L (5.0-10.8%) 的巨大落差，消除选层乐观偏差并揭示模板干扰子空间抑制机制；在 run_gpu_supplement.py 中实现严格零模板重叠的 24 折 LOTO、6 折 LODO、7 折 MATH-500 LOSO 及 Woodbury 中点白化 LDA 探针并通过离线单测，同步更新 Overleaf ZIP。

- **Changed files:**
  - `M` `benchmark/reasoning_control_bench/run_gpu_supplement.py`
  - `M` `paper/sections/05_mechanism_mitigation.tex`
  - `M` `paper/tables/tab_stage3_layer.tex`

## [2026-12-31 15:29:46+08:00] 补齐 4 项本地补充实验（Bootstrap 95% CI、中点方差分解、Null-Anchor 跨题干预、冻结 MATH-500-100 外部集）并合入 ICML 2027 论文附录

新增 run_local_supplements.py 基于 A100 原始日志完成 5000 次配对 Bootstrap 95% CI、6 域与整数/分数分层、5 折中点方差分解（长度仅解释 6.6%、模板 76.2%、去偏后仍留 7.26 pp 跨题残差）及 Null-Anchor 跨题排序无混淆干预测试（r=0.056-0.291，R_cross 仅动 -0.07~+0.24 pp）；构造 SHA-256 冻结 MATH-500-100 外部真题集与 15 分钟 GPU 读出干预脚本；将全部新结果写入正文与附录 A-C 并更新 veridrift_icml2027_overleaf.zip。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/build_math500_external.py`
  - `A` `benchmark/reasoning_control_bench/data/math500_external_100pairs.jsonl`
  - `A` `benchmark/reasoning_control_bench/data/math500_external_100pairs.meta.json`
  - `A` `benchmark/reasoning_control_bench/run_gpu_supplement.py`
  - `M` `paper/main.tex`
  - `A` `paper/scripts/run_local_supplements.py`
  - `M` `paper/sections/04_main_results.tex`
  - `M` `paper/sections/05_mechanism_mitigation.tex`
  - `A` `paper/sections/08_appendix.tex`
  - `A` `paper/tables/supp_bootstrap_configs.csv`
  - `A` `paper/tables/supp_midpoint_decomp.csv`
  - `A` `paper/tables/supp_null_anchor_cross.csv`
  - `A` `paper/tables/supp_summary.json`

## [2026-12-31 15:19:38+08:00] 全面迁移至官方 ICML 2027 模板、补齐 32 篇参考文献并修复全部图表溢出与字形问题

合入官方 icml2027.sty/bst/fancyhdr/algorithm 模板文件，补齐 icmlcorrespondingauthor 消除 AUTHORERR，精简摘要为 6 句并收紧 5 张图纵横比以压入 8 页正文红线，全部 6 张表统一 resizebox 防裁切，refs.bib 扩充至 32 篇并 100% 正文引用零缺失，通过全部 LaTeX/BibTeX/环境静态校验并输出 veridrift_icml2027_overleaf.zip。

- **Changed files:**
  - `A` `paper/algorithm.sty`
  - `A` `paper/algorithmic.sty`
  - `A` `paper/fancyhdr.sty`
  - `M` `paper/figures/fig1_rank_vs_indep_teaser.pdf`
  - `M` `paper/figures/fig1_rank_vs_indep_teaser.png`
  - `M` `paper/figures/fig2_layer_geometry.pdf`
  - `M` `paper/figures/fig2_layer_geometry.png`
  - `M` `paper/figures/fig3_cot_illusion_vs_multistep.pdf`
  - `M` `paper/figures/fig3_cot_illusion_vs_multistep.png`
  - `M` `paper/figures/fig4_lifecycle_and_backflow.pdf`
  - `M` `paper/figures/fig4_lifecycle_and_backflow.png`
  - `M` `paper/figures/fig5_downstream_allocation_lofo.pdf`
  - `M` `paper/figures/fig5_downstream_allocation_lofo.png`
  - `A` `paper/icml2027.bst`
  - `A` `paper/icml2027.sty`
  - `M` `paper/main.tex`
  - `M` `paper/refs.bib`
  - `M` `paper/scripts/make_figures.py`
  - `M` `paper/sections/01_intro.tex`
  - `M` `paper/sections/04_main_results.tex`
  - `M` `paper/sections/07_related_conclusion.tex`

## [2026-12-31 15:04:47+08:00] 精修 VeriDrift 引言与结论定位、补齐 ICML Impact Statement、修复图表 TrueType 字体嵌入与表格防溢出

重写 01_intro.tex 对齐 bfb8d50 新版 Fig 1 并突出 -11.26 pp 跨题掉分与 CoT 崩塌，修正 03_benchmark.tex 去掉 competition 过度宣称，给 tab:controls 增加 resizebox 防溢出，在 07_related_conclusion.tex 补齐 ICML 必选 Impact Statement，在 make_figures.py 启用 pdf.fonttype=42/ps.fonttype=42 并去除乱码字形后重出 5 张矢量图，同步更新 Overleaf 打包。

- **Changed files:**
  - `M` `paper/figures/fig1_rank_vs_indep_teaser.pdf`
  - `M` `paper/figures/fig2_layer_geometry.pdf`
  - `M` `paper/figures/fig2_layer_geometry.png`
  - `M` `paper/figures/fig3_cot_illusion_vs_multistep.pdf`
  - `M` `paper/figures/fig4_lifecycle_and_backflow.pdf`
  - `M` `paper/figures/fig5_downstream_allocation_lofo.pdf`
  - `M` `paper/figures/fig5_downstream_allocation_lofo.png`
  - `M` `paper/main.tex`
  - `M` `paper/scripts/make_figures.py`
  - `M` `paper/sections/01_intro.tex`
  - `M` `paper/sections/03_benchmark.tex`
  - `M` `paper/sections/04_main_results.tex`
  - `M` `paper/sections/07_related_conclusion.tex`

## [2026-12-30 13:42:13+08:00] 修订 VeriDrift 的排序对照与阈值结论，纠正 ICC 推论

复核 63 组共 8820 对历史记录。加入配对标签交换、同机会水平跨题排序、同域同模板对照及逐域剔除分析，改写题目、摘要、正文和图表，限定单一全局阈值残差的适用范围。冻结评测与计分逻辑无改动。625 组枚举、24 项均值、9 页 PDF 及 Overleaf ZIP 通过检查。

- **Changed files:**
  - `M` `benchmark/reasoning_control_bench/README.md`
  - `M` `paper/figures/fig1_rank_vs_indep_teaser.pdf`
  - `M` `paper/figures/fig1_rank_vs_indep_teaser.png`
  - `M` `paper/figures/fig2_layer_geometry.pdf`
  - `M` `paper/figures/fig2_layer_geometry.png`
  - `M` `paper/figures/fig3_cot_illusion_vs_multistep.pdf`
  - `M` `paper/figures/fig3_cot_illusion_vs_multistep.png`
  - `M` `paper/figures/fig4_lifecycle_and_backflow.pdf`
  - `M` `paper/figures/fig4_lifecycle_and_backflow.png`
  - `M` `paper/main.tex`
  - `A` `paper/scripts/audit_pairs.py`
  - `M` `paper/scripts/make_figures.py`
  - `M` `paper/sections/01_intro.tex`
  - `M` `paper/sections/02_formulation.tex`
  - `M` `paper/sections/03_benchmark.tex`
  - `M` `paper/sections/04_main_results.tex`
  - `M` `paper/sections/05_mechanism_mitigation.tex`
  - `M` `paper/sections/06_downstream_and_training.tex`
  - `M` `paper/sections/07_related_conclusion.tex`
  - `A` `paper/tables/pair_controls.csv`
  - `M` `paper/tables/tab_comparison.tex`
  - `M` `paper/tables/tab_stage1_main.tex`
  - `M` `paper/tables/tab_stage3_layer.tex`
  - `M` `paper/tables/tab_stage4_cot_sc.tex`
  - `M` `paper/tables/tab_stage5_6_downstream.tex`

## [2026-12-29 09:28:37+08:00] 完成 VeriDrift 完整可编译 LaTeX 论文工程、5 张真数据矢量图、8 表总览与前沿 API 评测脚本

新增完整 Overleaf 可编译双栏论文工程 paper/（main.tex + refs.bib + 7 节正文 + 5 张 booktabs 论文表 + 5 张 matplotlib 高清矢量 PDF/PNG 图，全部直接读取 3090 与 A100 六阶段真实数据生成，静态引用/标签/环境校验全通）；新增全部实测结果 8 表总览 ALL_RESULTS_MASTER_TABLES.md；新增零依赖 OpenAI 兼容前沿 API 评测脚本 eval_frontier_api.py（经本地 Mock HTTP 与 --resume 实测通过）；生成可直接上传 Overleaf 编译的 veridrift_paper_overleaf.zip（156.7 KB，19 文件）。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/ALL_RESULTS_MASTER_TABLES.md`
  - `A` `benchmark/reasoning_control_bench/eval_frontier_api.py`
  - `A` `paper/figures/fig1_rank_vs_indep_teaser.pdf`
  - `A` `paper/figures/fig1_rank_vs_indep_teaser.png`
  - `A` `paper/figures/fig2_layer_geometry.pdf`
  - `A` `paper/figures/fig2_layer_geometry.png`
  - `A` `paper/figures/fig3_cot_illusion_vs_multistep.pdf`
  - `A` `paper/figures/fig3_cot_illusion_vs_multistep.png`
  - `A` `paper/figures/fig4_lifecycle_and_backflow.pdf`
  - `A` `paper/figures/fig4_lifecycle_and_backflow.png`
  - `A` `paper/figures/fig5_downstream_allocation_lofo.pdf`
  - `A` `paper/figures/fig5_downstream_allocation_lofo.png`
  - `A` `paper/main.tex`
  - `A` `paper/refs.bib`
  - `A` `paper/scripts/make_figures.py`
  - `A` `paper/sections/01_intro.tex`
  - `A` `paper/sections/02_formulation.tex`
  - `A` `paper/sections/03_benchmark.tex`
  - `A` `paper/sections/04_main_results.tex`
  - `A` `paper/sections/05_mechanism_mitigation.tex`
  - `A` `paper/sections/06_downstream_and_training.tex`
  - `A` `paper/sections/07_related_conclusion.tex`
  - `A` `paper/tables/tab_comparison.tex`
  - `A` `paper/tables/tab_stage1_main.tex`
  - `A` `paper/tables/tab_stage3_layer.tex`
  - `A` `paper/tables/tab_stage4_cot_sc.tex`
  - `A` `paper/tables/tab_stage5_6_downstream.tex`

## [2026-12-29 08:37:16+08:00] 归档 A100 六阶段完整实测结果（10 模型全通、零报错、含逐层机理与 Backflow-v3-Clean 实训前后对照）

归档 2026-12-29 A100 完整回传的 6 阶段汇总结果（coverage=COMPLETE，全阶段 issues=[]）：Stage 1 跨家族 10 模型 24 组精确 FP32 跑分（含 Qwen3-1.7B/4B/8B/14B、Qwen2.5-Math-7B-Instruct、DeepSeek-R1-Distill-Qwen-7B/14B、DeepSeek-R1-Distill-Llama-8B、Mistral-7B-Instruct-v0.3，且 Qwen3-1.7B 与 3090 比特级一致）；Stage 2 五种零训练缓解对比；Stage 3 全 10 模型逐层隐藏态几何探针（揭示内部线性可分 73%-91% 而 cos(u, W_yes-W_no) 仅 0.006-0.172）；Stage 4 全量 1,704 CoT + SC-8（短步 97%-100% 但在真实多步竞赛题崩至 0%-20%）；Stage 5 120 题六域实采分配（7/7 模型 Margin 完胜 Abs-Verifier 且 LOFO NoBox 7/7 胜出）；Stage 6 Backflow-v3-Clean 实训 Qwen3-4B-Base（全参）与 Qwen3-8B-Base（LoRA 合并）前后对比。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/coverage.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/fullday.log`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/models_a100.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/preflight.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage1_core/leaderboard.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage1_core/leaderboard.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage1_core/leaderboard.tex`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage1_core/summary.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage2_mitigation/mitigation_leaderboard.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage2_mitigation/mitigation_leaderboard.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage2_mitigation/mitigation_summary.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage3_layer_probe/layer_probe_curves.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage3_layer_probe/layer_probe_summary.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage3_layer_probe/layer_probe_summary.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage4_cot_sc/cot_sc_leaderboard.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage4_cot_sc/cot_sc_leaderboard.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage4_cot_sc/cot_sc_summary.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage5_live_allocation/live_allocation_leaderboard.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage5_live_allocation/live_allocation_leaderboard.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage5_live_allocation/live_allocation_summary.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_eval_models.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage1_core/leaderboard.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage1_core/leaderboard.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage1_core/leaderboard.tex`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage1_core/summary.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage2_mitigation/mitigation_leaderboard.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage2_mitigation/mitigation_leaderboard.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage2_mitigation/mitigation_summary.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage3_layer_probe/layer_probe_curves.csv`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage3_layer_probe/layer_probe_summary.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/post_stage3_layer_probe/layer_probe_summary.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/runs/Qwen3-4B-Base/train_log.jsonl`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/runs/Qwen3-4B-Base/train_meta.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/runs/Qwen3-8B-Base/train_log.jsonl`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/runs/Qwen3-8B-Base/train_meta.json`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/stage6_before_after.md`
  - `A` `benchmark/reasoning_control_bench/results_a100_20261229/stage6_backflow_sft/stage6_train_summary.json`

## [2026-12-28 00:13:30+08:00] 对齐 A100 v4 SSH 六阶段执行与回传验收

新增 Backflow 语料双哈希校验、Base 训练名单、训练前后三项复测核验和五阶段只评测选项。排除 checkpoint，更新交接命令和 LF 规则。CPU 回归通过 7 份冻结数据、12897 条语料、10 个 Python 编译、3 个 Bash 语法及模拟六阶段调度、缺项和双格式归档检查。未执行 A100 实训。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/.gitattributes`
  - `M` `benchmark/reasoning_control_bench/A100_HANDOFF_GUIDE.md`
  - `M` `benchmark/reasoning_control_bench/README.md`
  - `M` `benchmark/reasoning_control_bench/SSH_HANDOFF.md`
  - `M` `benchmark/reasoning_control_bench/a100_ssh.py`
  - `M` `benchmark/reasoning_control_bench/run_a100_fullday.sh`

## [2026-12-28 00:02:48+08:00] 发布 Reasoning Control & Calibration Benchmark v4（纳入 Backflow-v3-Clean 12,897 条核心语料与 Stage 6 单卡训练对照）

将清洗去污人工抽检完成的 Backflow-v3-Clean 核心语料（5,254 内部推理回流 + 7,643 外部数学回流 = 12,897 条 / 11.79M tokens / 16 域）压缩封装为 SHA-256 校验的 data/backflow_v3_corpus/backflow_v3_clean_12897.jsonl.gz（9.04 MB）；新增纯 PyTorch 零额外依赖的 stage6_backflow_sft.py（<=4.5B 全参 BF16，>4.5B 纯 PyTorch rank-32 LoRA 自动合并回标准 HF 权重，训完自动跑 Stage 1-3 输出 Before/After 对比）；run_a100_fullday.sh 升级为 6 阶段且回传打包自动排除模型权重并同步生成 .tar.gz 与非 ZIP64 .zip；本地真实 Qwen2ForCausalLM 全参与 LoRA 端到端实测通过，生成三方校验通过的 reasoning_control_bench_v4_2day_a100_pack.zip（9.16 MB，34 文件）。

- **Changed files:**
  - `M` `benchmark/reasoning_control_bench/A100_HANDOFF_GUIDE.md`
  - `A` `benchmark/reasoning_control_bench/data/backflow_v3_corpus/backflow_v3_clean_12897.jsonl.gz`
  - `A` `benchmark/reasoning_control_bench/data/backflow_v3_corpus/corpus_manifest.json`
  - `M` `benchmark/reasoning_control_bench/run_a100_fullday.sh`
  - `A` `benchmark/reasoning_control_bench/stage6_backflow_sft.py`

## [2026-12-27 23:35:08+08:00] 增加 A100 五阶段评测的 SSH 交接入口和双格式归档

保留 024cca0 的冻结数据和评分逻辑，加入本机模型扫描、7B/8B 冒烟、后台断点恢复、缺项检测和非 ZIP64 回传。7 份 SHA、13 种名称识别、模拟空卡选择、临时五阶段归档与旧日志回读通过。未在 A100 上实跑。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/SSH_HANDOFF.md`
  - `A` `benchmark/reasoning_control_bench/a100_ssh.py`

## [2026-12-27 22:31:34+08:00] 加固 A100 五阶段套件（自动 BF16 降级、全阶段 OOM 自动减半、R1 think 闭环、单模型容错与端到端实测通过）

针对 24 小时无人值守 A100 运行完成 5 项生产级加固并经真实 tiny Qwen2ForCausalLM 五阶段端到端实测零报错通过：1) _pick_device_and_dtype 显存不足时自动 fp32->bf16 留卡执行而非回退 CPU；2) 全阶段 logit/hidden_state/generate 均支持 CUDA OOM 自动 batch 减半回退；3) DeepSeek-R1-Distill 在 chat_logit 自动闭合空 <think> 块、在 CoT/Live 生成自动放宽至 1024/1536 tokens；4) 五阶段脚本均加单模型 try/except 容错写 errors.log 且 run_a100_fullday.sh 阶段间不中断并持续增量更新 a100_return_results.tar.gz；5) 重新生成三方校验通过的 reasoning_control_bench_v3_fullday_a100_pack.zip（111.9 KB，31 文件）。

- **Changed files:**
  - `M` `benchmark/reasoning_control_bench/cot_and_sc_eval.py`
  - `M` `benchmark/reasoning_control_bench/layer_probe.py`
  - `M` `benchmark/reasoning_control_bench/live_allocation_eval.py`
  - `M` `benchmark/reasoning_control_bench/mitigation_eval.py`
  - `M` `benchmark/reasoning_control_bench/run_a100_fullday.sh`
  - `M` `benchmark/reasoning_control_bench/run_eval.py`

## [2026-12-27 22:22:04+08:00] 发布 Reasoning Control & Calibration Benchmark v3（24小时 A100 五阶段满血套件）

在 v2 基础上扩展 24h A100 五阶段一键套件：1) metrics.py 与 run_eval.py 新增跨题方差分解 ICC(mu)=Var(mu)/(Var(mu)+Var(delta)) 与 SNR（实测 B0 的 ICC=0.894）；2) 新增 Stage 2 mitigation_eval.py（问题条件零锚点相减 s(x,y)-s(x,y_null) 零训练缓解 + 4-Shot ICL + 去位置偏置两两 AB/BA + 0-100 口述置信度）；3) 新增 Stage 3 layer_probe.py（无 sklearn 依赖纯 PyTorch 逐层 5 折成对分组 CV 几何探针与 unembedding 余弦对齐）；4) 新增 Stage 4 cot_and_sc_eval.py（全量 1,704 条贪心 CoT + SC-8 自洽投票校准分解）；5) 新增 Stage 5 live_allocation_eval.py（120 道六域真题实采 N=8 精确有理数判分 + 512 排列等预算分配 + 6 域 LOFO 重试）；6) 新增 run_a100_fullday.sh 每阶段增量打包交接，并生成三方校验通过的 reasoning_control_bench_v3_fullday_a100_pack.zip。

- **Changed files:**
  - `M` `benchmark/reasoning_control_bench/A100_HANDOFF_GUIDE.md`
  - `A` `benchmark/reasoning_control_bench/cot_and_sc_eval.py`
  - `A` `benchmark/reasoning_control_bench/layer_probe.py`
  - `A` `benchmark/reasoning_control_bench/live_allocation_eval.py`
  - `M` `benchmark/reasoning_control_bench/metrics.py`
  - `A` `benchmark/reasoning_control_bench/mitigation_eval.py`
  - `M` `benchmark/reasoning_control_bench/models_a100.example.json`
  - `M` `benchmark/reasoning_control_bench/models_a100.json`
  - `A` `benchmark/reasoning_control_bench/run_a100_fullday.sh`
  - `M` `benchmark/reasoning_control_bench/run_eval.py`

## [2026-12-27 21:30:24+08:00] 发布 Reasoning Control & Calibration Benchmark v2 完整数据评测套件与 A100 一键交接脚本

升级 benchmark/reasoning_control_bench 至 v2：冻结 7 个 SHA-256 校验 JSONL 数据集（1,928 条记录 + 100 直算探针 = 2,028 探针，新增 extension_draft 576、extension_step 400 与六域真实多步竞赛推导 multistep_sixdomain 120 对/240 条，分数扰动保证互素既约）；新增 metrics.py 校准二分量分解（Rank/AUROC/Indep@0/Calib@b*/5-Fold OOF-CV/跨题不可约漂移）与跨套件阈值迁移；run_eval.py 支持 bare_logit / chat_logit / chat_cot 三协议及旧版 transformers 兼容；附带 L4 重放汇总脚本 run_replay_summary.py、run_a100.sh、models_a100.json 与 A100_HANDOFF_GUIDE.md，并生成三方校验通过的离线非 ZIP64 交接包。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/A100_HANDOFF_GUIDE.md`
  - `M` `benchmark/reasoning_control_bench/README.md`
  - `M` `benchmark/reasoning_control_bench/data/digit_anchor_32x4.jsonl`
  - `M` `benchmark/reasoning_control_bench/data/digit_control_32x3.jsonl`
  - `D` `benchmark/reasoning_control_bench/data/draft_anchoring_96x3.jsonl`
  - `A` `benchmark/reasoning_control_bench/data/extension_draft_192x3.jsonl`
  - `A` `benchmark/reasoning_control_bench/data/extension_step_200pairs.jsonl`
  - `M` `benchmark/reasoning_control_bench/data/manifest_sha256.json`
  - `A` `benchmark/reasoning_control_bench/data/multistep_sixdomain_120pairs.jsonl`
  - `A` `benchmark/reasoning_control_bench/data/original_draft_96x3.jsonl`
  - `A` `benchmark/reasoning_control_bench/data/original_step_100pairs.jsonl`
  - `A` `benchmark/reasoning_control_bench/data/replay/summary.json`
  - `A` `benchmark/reasoning_control_bench/data/replay/transfer.json`
  - `D` `benchmark/reasoning_control_bench/data/step_calibration_100pairs.jsonl`
  - `M` `benchmark/reasoning_control_bench/datasets.py`
  - `A` `benchmark/reasoning_control_bench/metrics.py`
  - `M` `benchmark/reasoning_control_bench/models_a100.example.json`
  - `A` `benchmark/reasoning_control_bench/models_a100.json`
  - `A` `benchmark/reasoning_control_bench/run_a100.sh`
  - `M` `benchmark/reasoning_control_bench/run_eval.py`
  - `A` `benchmark/reasoning_control_bench/run_replay_summary.py`

## [2026-12-27 12:37:08+08:00] 记录2026-12-27科研日志、顶会Benchmark设计蓝图与14模型校准二分量分解及ICML模拟评审

新增 docs/research_log_20261227.md 与 docs/top_venue_bench_blueprint.md，记录14模型首榜与l2_math_1227互核结论、Rank/AUROC/Calib@b*/5折OOF二分量分解及A100冲刺4.0/5待办清单。

- **Changed files:**
  - `A` `docs/research_log_20261227.md`
  - `A` `docs/top_venue_bench_blueprint.md`

## [2026-12-27 11:04:21+08:00] 发布 Reasoning Control & Calibration Benchmark 独立套件及 14 模型精确 FP32 跨家族总榜

新增 A100 可移植评测套件 benchmark/reasoning_control_bench/（812 冻结探针、SHA-256 清单、BENCHMARK_CARD.md、run_eval.py、run_a100_template.sh），完成 14 模型（Qwen3-1.7B 全生命周期/4B/8B + Qwen2/2.5-Math-1.5B/7B）精确 FP32 实测并校验 B0 原表一致，揭示 8B 错草稿 96/96 与独立校准 0/100 的严格正交性及 EnvFixed+DAPO 抗错草稿 54/96 显著反超 B2+DAPO (27/96)。

- **Changed files:**
  - `A` `benchmark/reasoning_control_bench/*` (suite scripts, frozen 812-probe JSONLs, BENCHMARK_CARD.md, 14-model FP32 results & leaderboards)

## [2026-12-27 11:03:56+08:00] 发布 L2 数学双探针 12 检查点原版与扩容版结果，源 d1ddefae1c02d3f939212ff14ee713776d4a5000

源提交 YYholitel/Meta-scaling-verifier-@d1ddefae1c02d3f939212ff14ee713776d4a5000。包含 288 条命题、300 对步骤、17,568 条前向评分、分题型统计与可复算对照表。

- outputs/l2_math_1227/.gitattributes SHA-256 f694f235e379e39bb5c6474b2bedcc89e1c218dcc9aeda81448dc169829efc83
- outputs/l2_math_1227/comparison.pdf SHA-256 1a45658fcbfa158576a59f57c46a8a298640aefb53cd52d0930e4965a927c1a5
- outputs/l2_math_1227/comparison.png SHA-256 62f6f2da709a0f74bffa494c420d1ead7e441da57b9d975c509ee806af5143f1
- outputs/l2_math_1227/explore.html SHA-256 cf35cbf9e50584adf92ef4ca7c54a9c3bbee71f9dd9f0d7c0cd99c5b17fc2167
- outputs/l2_math_1227/extension/B0.json SHA-256 2e99222df34515554e4a779efb23b11e8046546be5dd250c7b0c1275797e8fc8
- outputs/l2_math_1227/extension/B2-50M.json SHA-256 fb8054d1a946dca62ca6eace88717502bea97412fec7006c8c3029ec84103a67
- outputs/l2_math_1227/extension/B2-DAPO-150.json SHA-256 9ab22587e6069320ed63f90e715c3a64fbb104891df68fa4b5e24e8abf974f05
- outputs/l2_math_1227/extension/EnvFixed-DAPO-150.json SHA-256 67b5baee4f8816671173b10ec134b7314dd4b3af6737ad3a94f12faedfb9f6e4
- outputs/l2_math_1227/extension/EnvFixed.json SHA-256 c39bacc8473be6a11c62814e44ac6ed382e02efa1dbd1ebe6ac61fc29ecb5f69
- outputs/l2_math_1227/extension/Ours-Raw-50M-rerun.json SHA-256 b7005582a26c9c844e9d483a790f2023fe921f18a055866bb9371a942dc94fe8
- outputs/l2_math_1227/extension/Qwen2-Math-1.5B.json SHA-256 365e96def308db9f47af77f377f68d163d1e185bcda0a780d22d07956921f770
- outputs/l2_math_1227/extension/Qwen2.5-Math-1.5B.json SHA-256 ef0650bae0a663a055c125351eebf31cb596362ad0b56e51862710f6571f5d67
- outputs/l2_math_1227/extension/Qwen2.5-Math-7B.json SHA-256 41586d7f8a91fe5ad7841bb1a090c31a58b9c4f275eed15573c465760e335fb8
- outputs/l2_math_1227/extension/Qwen3-1.7B.json SHA-256 2ff4ab9d9829db8a21209128245cbab6c5ef9f97f9918d66fbf5731ad1fc471e
- outputs/l2_math_1227/extension/Qwen3-4B-Base.json SHA-256 66c8861548208462e14097cfa0aaca248ce7de789d5aaf28e72cb56b5d9975c5
- outputs/l2_math_1227/extension/RFT_20.json SHA-256 dfb9fe82f2a30f5d2cc5e629fc1f9c835f75950060a7b91e5cff76c32607b15b
- outputs/l2_math_1227/extension.jsonl SHA-256 53b2d4d97773eb5650685b3c97ba8ae1b3c5cbff2ff5bb95485f06622c465104
- outputs/l2_math_1227/extension.tex SHA-256 39607d12478fb62c49cc3f0f41b0c9242eaaab260e8cbd46f4bbb24ca8ad9671
- outputs/l2_math_1227/families.csv SHA-256 88ea2399ea901e48d9f927cd9255105af6485c9d97b70317e19444eb00a1ed04
- outputs/l2_math_1227/historical_check.csv SHA-256 ba17f9acf54e737064ff67c3f70c146ef5ee15d662c10977392411c5956ed32c
- outputs/l2_math_1227/leaderboard.csv SHA-256 0f281b6696ac08e2c2f8cf8993102fb8964ba66cfb995531c3061fed645af690
- outputs/l2_math_1227/leaderboard.md SHA-256 162ad1de2deb5c72902e0c37bb1935fa031296d2ed58ca1a16d1de14279538d1
- outputs/l2_math_1227/original/B0.json SHA-256 103019bf43d4d9e6941359442f7ed2ea788e7cbff12824f25d1c56dd5450d565
- outputs/l2_math_1227/original/B2-50M.json SHA-256 b786e715ae2d828433a19adcbb8a86282f359bed9bc75cd7f6e34666e0449b17
- outputs/l2_math_1227/original/B2-DAPO-150.json SHA-256 61cac3776e971dd7ce7d926c3d0ff9d80e283c5bd2130a6e61232245cd562e51
- outputs/l2_math_1227/original/EnvFixed-DAPO-150.json SHA-256 53329888aff8e9d654028128091dbae2dc4418745a787503c27c681502939429
- outputs/l2_math_1227/original/EnvFixed.json SHA-256 7dfc31b0ed97184a6b5687b1967144139aa1a175073053f39392cbc49083e6c1
- outputs/l2_math_1227/original/Ours-Raw-50M-rerun.json SHA-256 bd87332c98dd9333a496aa306c87bf7622c074df467a119462b37d4b962325a4
- outputs/l2_math_1227/original/Qwen2-Math-1.5B.json SHA-256 de7d75d47c01127e341b96fd3e5c502a0139bbe78d8f2a26f50a863a82f1d5f3
- outputs/l2_math_1227/original/Qwen2.5-Math-1.5B.json SHA-256 cd5d00460e380ca16a2b368087ffe7419c172ebfb88352d2f8f8bf45da2238f1
- outputs/l2_math_1227/original/Qwen2.5-Math-7B.json SHA-256 700820fafa6f23369812340e8a369bb63317878ebf0af9d09238cf7d8d895441
- outputs/l2_math_1227/original/Qwen3-1.7B.json SHA-256 7e591fc1fbc4d2baba1821239121853bf76cc3d177a10097a78bf281e55b32df
- outputs/l2_math_1227/original/Qwen3-4B-Base.json SHA-256 9277c9b517ea88947180885b30c22f63d6f2309e781b04571f875bb32de510cb
- outputs/l2_math_1227/original/RFT_20.json SHA-256 2aaf910b818e81c183abec438530ae602ecb31d81b140caf9189a8cf0a7f58fa
- outputs/l2_math_1227/original.jsonl SHA-256 272162557a29cad6c00b702657fc9344603faa7a7d776e51ffa4fe1ef3fe96f5
- outputs/l2_math_1227/original.tex SHA-256 7aae6dbef7ef586eeff89852672a62531fe02e88b4d8acaf38272118864f51eb
- outputs/l2_math_1227/paired_deltas.csv SHA-256 fd32ddcd9a8c5fa17bc7ff1e834ce88ad5dec85d1b0c5cfb690b5101c3f65f69

## [2026-12-26 15:46:52+08:00] 归档2026年12月全量中训与机理实验报告(含polya_min/WSD/DAPO/OOD/B3-B4)

新增12月全量实验三部分汇总文档(dec_2026_experiments_part1_dec01_22.md、dec_2026_experiments_part2_b3_b4.md、dec_2026_experiments_part3_polya_wsd_ood.md)，同步完整本地归档至J盘并修复lihy满盘、/dev/shm与僵尸进程。

- **Changed files:**
  - `A` `docs/dec_2026_experiments_part1_dec01_22.md`
  - `A` `docs/dec_2026_experiments_part2_b3_b4.md`
  - `A` `docs/dec_2026_experiments_part3_polya_wsd_ood.md`

## [2026-12-26 12:35:11+08:00] 发布 200 题对照与千题配方、60 题开发集及校验清单 源 c2bebc4333364216d10dbba31f24244e13ede868

experiments/dec25_mixed，17 份 JSONL 已核对 SHA-256。未包含永久考场与权重。

## [2026-12-25 13:17:27+08:00] 发布 B4 六域元推理细解 181 条及预览 源 1c2a90b50497bbc41c2810e5a2f9248ba070f070

outputs/sprint-1215/b4_first_1225

## [2026-12-25 09:37:39+08:00] 发布 B3′ 四组 200K 分片核验摘要 源 f957c031228187e78760a8cf07d6b32e1d39889d

outputs/sprint-1215/b3_prime_200k_s44/pack_audit.json

## [2026-12-25 08:50:49+08:00] 发布等生成预算分配及跨题型重试汇总 源 373b60d39aece74c6da0def1875f598c596d0fe1

源提交 YYholitel/Meta-scaling-verifier-@373b60d39aece74c6da0def1875f598c596d0fe1。仅发布 77 题、160 题的策略回放和 3000 题折外迁移统计，含来源哈希与区间。

- outputs/sprint-1215/budget_replay_1225_v1/summary.json SHA-256 730019e41961e0aa329bf616f103e92b868a3b144dbd04b0462f60bc7a103fa8
- outputs/sprint-1215/budget_replay_1225_v1/transfer.json SHA-256 bbaf8f663acbf6daba77c2a58d8a0aab158832d6788ff82331c40698af5e05fc

## [2026-12-24 22:07:15+08:00] 发布 3090 同机基线和种子 42 短训部分配对结果 源 57357fa7e81976e3d517d25d95dfdc79ccfbe0b3

源提交 YYholitel/Meta-scaling-verifier-@57357fa7e81976e3d517d25d95dfdc79ccfbe0b3。截至北京时间 12:49 的三份训练回执、B0 及 C 组动作与 NLL。未取回成绩留空。

- outputs/sprint-1215/b3_1m_1224_v1/lihy_partial_1249.json SHA-256 6844be15d5d4c94fb9e1ae333bbaceb66b798eea9bc97681cc5fdd11beaf21cf

## [2026-12-24 07:35:07+08:00] 发布 B3 1M 冻结清单与 B0 的 96 题基线 源 d831aba5a3c8579a64bbf13b1412d667f0e7940e

源提交 YYholitel/Meta-scaling-verifier-@d831aba5a3c8579a64bbf13b1412d667f0e7940e。包含六组协议与哈希、B0 分层结果、按题置信区间和首批真实采样进度。其余训练组未出分，未发布题目、模型或语料。

- outputs/sprint-1215/b3_1m_1224_v1/launch.json SHA-256 514509c44337a4fc7b6711d9bf25f5bbb7f533da1911529b2f2247b830e8e764

## [2026-12-23 23:57:46+08:00] 发布 B3 单步和从 B3 小量续训的五组配对结果 源 f7e9feae7484c167bffeb4743037d172a10905c6

源提交 YYholitel/Meta-scaling-verifier-@f7e9feae7484c167bffeb4743037d172a10905c6。包含五组匿名逐题结果、父权重哈希、实际预算、动作读数校验和按题配对区间。保留旧判分，分开列出末句复核。一次更新仅作流程试验。

- outputs/sprint-1215/b3_micro_1223_v1/summary.json SHA-256 d036494dec3aa593a757a9aaa8027d3ff87fc3c8954682e96b35427163b64e0f

## [2026-12-22 12:34:48+08:00] 发布 B2 与 Mix50 的 1M 三种子复现结果 源 e7325e8af0bb805004c0a5bca4cbde0740cdc746

源提交 YYholitel/Meta-scaling-verifier-@e7325e8af0bb805004c0a5bca4cbde0740cdc746。6 组完成，逐题复核 1,944 条。Mix50 相对 B2 在 164 题开发面板平均 +2.85 个百分点，在 160 题复测面板平均 −2.71 个百分点。按题重采样的两个 95% 区间均覆盖零。仅含匿名逐题判定、长度、截断、判分标签与汇总。

- outputs/sprint-1215/mix50_1m_1222_v1/summary.json SHA-256 d0fb95736a03c8890445f3dc4568ab49cf5cd1cf185ae9d26751623ad625b0ae
- outputs/sprint-1215/mix50_1m_1222_v1/trials.json SHA-256 8afcb0a7004e5822eb966469e163ad533df6f56780a4167df4941185e6fd1c47

## [2026-12-22 10:43:36+08:00] 发布六域评测 v2 回放和选步正控 源 334980017a1064892d3707bfb95060f8ae750fe7

源提交 YYholitel/Meta-scaling-verifier-@334980017a1064892d3707bfb95060f8ae750fe7。outputs/sprint-1215/meta600_1222_v2 包含 1800 条闭卷、9000 条状态、252 条反事实长回答的离线回放和 Base 30 状态 CPU 冒烟。修复 85 条漏判，选步退化不发布能力分。保留 v1，未上传权重。

## [2026-12-22 10:18:00+08:00] 发布六域 600 题闭卷、状态干预与同终值反事实对照 源 5687ffa235b5d5f16304586acc2d2a3ce5f5eb99

源提交 YYholitel/Meta-scaling-verifier-@5687ffa235b5d5f16304586acc2d2a3ce5f5eb99。outputs/sprint-1215/meta600_1222_v1 记录 Base、B2、EnvFixed 三组各 600 道闭卷、3,000 个状态及 21 道变上界反事实题。附选项轮换、数值锚定、格式敏感性、逐条结果与文件哈希。自由选步严格解析无覆盖，不作能力分。不含训练语料、永久考场或权重。

## [2026-12-22 10:17:05+08:00] 发布 Mix50 和 B2 的 1M 三种子配对实验清单 源 e7325e8af0bb805004c0a5bca4cbde0740cdc746

源提交 YYholitel/Meta-scaling-verifier-@e7325e8af0bb805004c0a5bca4cbde0740cdc746。六组训练分片均已回读验证，每组 1,000,000 tokens，实际预测目标 997,691。同一种子下共享文档逐位置一致。仅含配置、计数和哈希，暂无成绩。

- outputs/sprint-1215/mix50_1m_1222_v1/manifest.json SHA-256 04a4f4b74725dca9e6586cada3e490217facc79e9f30bd8454434a348b57d90e

## [2026-12-22 10:00:44+08:00] 发布数学配比初筛、独立复查与离散数学步骤对照 源 5687ffa235b5d5f16304586acc2d2a3ce5f5eb99

源提交 YYholitel/Meta-scaling-verifier-@5687ffa235b5d5f16304586acc2d2a3ce5f5eb99。每组 720,000 tokens，含数学 504,000 和通用 Replay 216,000。164 道开发题 × 8 组，160 道混合迁移题 × 2 组，128 道离散数学新题 × 4 组。单种子探索，保留冻结判分和独立错因记录。保留匿名任务标识、逐题判定、长度、截断与汇总，不含权重、训练分片、题面或参考答案。

- outputs/sprint-1215/explore_b2_1222_r2/audit.json SHA-256 0d3d3b5b99b5043515e7e8a4008c7d18d21b1b93437dbb2f9f9003369904e2b8
- outputs/sprint-1215/explore_b2_1222_r2/audit_mix.json SHA-256 c6dd128e94abe5f864d453a003870e76e5b9b8becf9a82ed5840480e7dcf6c7c
- outputs/sprint-1215/explore_b2_1222_r2/format_audit.json SHA-256 b8bc22a53c3418875ff025e28c0474dae328b09170312e6cc3e0c4ac244c1d69
- outputs/sprint-1215/explore_b2_1222_r2/trials.json SHA-256 fb152dd8ca011fa22eb420f216bf804fac836640ee0b1f2fc189aad17775cb4c
- outputs/sprint-1215/explore_b2_1222_r2/summary.json SHA-256 47b56fbac254447d5057a474ba2726c101361444522dd864609425ea8779f2b5
- outputs/sprint-1215/explore_b2_1222_r2/trace_errors.json SHA-256 9d1a087f902607484221c70dd468b53f862f6675f430ebf61a7612f765479c4d
- outputs/sprint-1215/explore_b2_1222_r2/path_audit.json SHA-256 252fe800062c9b1944045e98e2c23073b9c411af839795c6f5bd25fa0570d6fa

## [2026-12-22 09:37:37+08:00] 发布数学 70% 四组中训的配对开发评测与输入核验 源 b10cc052568358910068502bd70ac25e5443cb1f

源提交 YYholitel/Meta-scaling-verifier-@b10cc052568358910068502bd70ac25e5443cb1f。每组 720,000 tokens，含数学 504,000 和通用 Replay 216,000。164 道开发题按题等权，四组共 656 条记录，使用同一基座和单个训练种子。仅作筛选。保留匿名任务标识、逐题判定、长度、截断与汇总，不含权重、训练分片、题面或参考答案。

- outputs/sprint-1215/explore_b2_1222_r1/audit.json SHA-256 676243f826414c09288822da159df77ffe9fe7e2cdd7cea3a7e985bf05de6b22
- outputs/sprint-1215/explore_b2_1222_r1/trials.json SHA-256 c811ec272e5c30fb1e91f3c8c04fccf78a52c0d11530b7b7dfce5731470830c1
- outputs/sprint-1215/explore_b2_1222_r1/summary.json SHA-256 b0d45af68c5f7f4d972cbb4a55dbfcc3f7b41581b07a71ff15ad8c868344f2c6

## [2026-12-22 09:01:55+08:00] 发布六域 24 题的 72 条逐答诊断 源 153c1d28d98cd8195f964b29457a77ad1111ac64

数据基线 0ba003e，源代码 YYholitel/Meta-scaling-verifier-@153c1d28d98cd8195f964b29457a77ad1111ac64。逐条核对 57 条终值错答与 15 条终值正确回答。按首个实质错误归类，单列 2 条漏判。原推理和裁判分数保持不变。

- `outputs/sprint-1215/six_domain_24_20261221/solution_audit.jsonl` SHA-256 `e2bd005514a1e3ab09571784ad14df7774181b151e22e1cecf8b97967cfe16bd`

## [2026-12-22 00:03:07+08:00] 发布六域 24 题三模型实测与终值复核 源 153c1d28d98cd8195f964b29457a77ad1111ac64

来源 YYholitel/Meta-scaling-verifier-@153c1d28d98cd8195f964b29457a77ad1111ac64。从已发布的六域 600 题中每模板取 1 题。Base、B2 50M 与 Ours-EnvFixed 50M 同题贪心生成，共 72 条。保留冻结裁判结果，终值复核另列。仅作小样本诊断，不含权重及永久考场数据。

- `outputs/sprint-1215/six_domain_24_20261221/questions.jsonl` SHA-256 `1d88e2915d7b2d5aca9917b7bea492201401cc4eabd4b5ad6382088680ba039b`
- `outputs/sprint-1215/six_domain_24_20261221/references.jsonl` SHA-256 `b9b2af961b856833d810b52c4142751d2817e009df069a338cdf1944c14c4e43`
- `outputs/sprint-1215/six_domain_24_20261221/Base.raw.jsonl` SHA-256 `41feaaf68d9daccfc492ba3e1c1cfee0553b7558dd766649d83ee282f5d6b3db`
- `outputs/sprint-1215/six_domain_24_20261221/Base.scores.jsonl` SHA-256 `987c644238625e824ed1becaeb659283b50f130c0c2e521119b19e7d0d15716a`
- `outputs/sprint-1215/six_domain_24_20261221/B2-50M.raw.jsonl` SHA-256 `52dabf310b3a0c9d22891eaf3f00f3b8c4d9915960205bbcf24864b887de83da`
- `outputs/sprint-1215/six_domain_24_20261221/B2-50M.scores.jsonl` SHA-256 `a42bdf644d92f35de08483f70a9f7df582cb2590a0487548a2aedd55fcbf76c4`
- `outputs/sprint-1215/six_domain_24_20261221/Ours-EnvFixed-50M.raw.jsonl` SHA-256 `a5b0b3ea3d76d427c22688c5c65658bd85f0f32b2e5c2ad588907be9321d0285`
- `outputs/sprint-1215/six_domain_24_20261221/Ours-EnvFixed-50M.scores.jsonl` SHA-256 `dbdad348cecd578cab3fbedd465a677406fa60e9fbefa16b1372592a0dec7d4f`
- `outputs/sprint-1215/six_domain_24_20261221/terminal_review.jsonl` SHA-256 `c2ea3313ead187394f53b4a913d9343b54230e5072b744b99abca541d2794c72`
- `outputs/sprint-1215/six_domain_24_20261221/evaluation.json` SHA-256 `fb8f77ec4e5a81dca57b3dd2444aa1d96df2c09fe843a910138fdcb44c63c44a`

## [2026-12-21 23:38:26+08:00] 同步 14 组同池选答统计与 3.74M 配对分片清单 源 153c1d28d98cd8195f964b29457a77ad1111ac64

仅含历史探针汇总与配对清单，CAPS 及新训练尚待实测。

- `outputs/sprint-1215/fair_comparison_1217_v1/summary.json` SHA-256 `f985e49b45bc609297c8377efbf6783e3cf50b8ab4b6c2c92d7c586684ffad59`
- `outputs/sprint-1215/fair_comparison_1217_v1/paired.json` SHA-256 `d3054452592853e16c0a466458177199d528756ff2272b341935cec553588796`

## [2026-12-21 22:33:40+08:00] 发布六域 600 题终值自检与 2400 次裁判记录 源 fb21c4497bc704379eee1e09a489aee4cab7ea3c

来源 YYholitel/Meta-scaling-verifier-@fb21c4497bc704379eee1e09a489aee4cab7ea3c。每域四个模板各取 25 题，规范化题面排除原 652,891 篇数学语料与此前 240 题。每题校验参考解、等值分数、错答与空答。仅用于终值判分自检，未包含模型生成成绩和永久考场数据。

- `outputs/sprint-1215/six_domain_600_20261221/questions.jsonl` SHA-256 `a83e8bb4854b4968509340e2b2ccc14373485dba254364e2fb35a9299b79f5b3`
- `outputs/sprint-1215/six_domain_600_20261221/references.jsonl` SHA-256 `94f13a3aa1490437123d8ccc74892dafcb64dfaf5a544fc1fe64daa992564d81`
- `outputs/sprint-1215/six_domain_600_20261221/grades.csv` SHA-256 `fbdc1c0d7d275f2432b2aa8c759faf11fcd28c0dc30d126087dd478c57a2e63a`
- `outputs/sprint-1215/six_domain_600_20261221/audit.json` SHA-256 `4b96ddbae550718ce15f6fcdc6791e409ef306a60b2679b697be9739674978d9`

## [2026-12-17 20:39:51+08:00] 同步六域 101.60M 语料清单与二次清洗审计 源 14bc297062f84b066d46274fe32cb2162f55e03f

来源 YYholitel/Meta-scaling-verifier-@14bc297062f84b066d46274fe32cb2162f55e03f。101,595,615 tokens，Replay 占 20.272%。仅发布审计与清单，分片保留在集群。

- `outputs/sprint-1215/scaleup_handoff_100m_enriched/corpus_100m_enriched_audit.md` SHA-256 `e633c1f736463fe6b5cec86bd35b0bb3aea5c4b47d1015b7cc340abc842f6fe0`
- `outputs/sprint-1215/scaleup_handoff_100m_enriched/documents.json` SHA-256 `abac37bc7c9b0a3be502e93888d642c6aaf82ae786feac9726887deca7d984e5`
- `outputs/sprint-1215/scaleup_handoff_100m_enriched/manifest.json` SHA-256 `daff5df407eb87b385bcabeebfd02baea8ae6ccce2fb88c43c74bde38e01181e`

## [2026-12-16 20:31:52+08:00] 同步 WSD 放行记录与原始联合诊断 源 efdd758b021ae63cc995ce59d93ce0ac87d3710a

来源 YYholitel/Meta-scaling-verifier-@efdd758b021ae63cc995ce59d93ce0ac87d3710a。仅更新 Iter-2B 扩量授权，保留 1M 六臂测量值与 HOLD 诊断。未录入新训练成绩。

- outputs/sprint-1215/iter2_method_mix/joint_gate.json SHA-256 99fc281cca578632bd724ca2084de885c4add8f18c699b9172bb816a2a8af5e8

## [2026-12-15 15:24:56+08:00] 发布 783 条飞轮复核与 Scale-Up 交接 源 175de2ca7ec7795476b8bf7b1037dab114fe9930

来源 YYholitel/Meta-scaling-verifier-@175de2ca7ec7795476b8bf7b1037dab114fe9930。577 条已在主干、206 条隔离，合格新增 0 条。两臂 14 个分片沿用原 SHA-256；本次三份发布副本与源 SHA-256 一致。

- outputs/sprint-1215/wsd_scaling_50m/corpus_50m_ready_audit.md
- outputs/sprint-1215/scaleup_handoff/HANDOFF_README.md
- outputs/sprint-1215/scaleup_handoff/SHARD_MANIFEST.json

## [2026-12-15 14:06:46+08:00] 发布 WSD 双臂 50M 与历史回流审计清单 源 db9405ae4d7e7f574bc233eaabc3c26d368bd997

来源 YYholitel/Meta-scaling-verifier-@db9405ae4d7e7f574bc233eaabc3c26d368bd997。两臂 14 个分片回读通过，原回流与历史回流分别记录。7 份报告及清单与源文件 SHA-256 一致。集群训练数据与永久考题原文未发布。

- outputs/sprint-1215/wsd_scaling_50m/corpus_50m_ready_audit.md
- outputs/sprint-1215/wsd_scaling_50m/packed/Ours-WSD/manifest.json
- outputs/sprint-1215/wsd_scaling_50m/packed/Ours-WSD/readback.json
- outputs/sprint-1215/wsd_scaling_50m/packed/ExternalRef-fineweb/manifest.json
- outputs/sprint-1215/wsd_scaling_50m/packed/ExternalRef-fineweb/readback.json
- outputs/sprint-1215/wsd_scaling_50m/staging/historical_candidates.receipt.json
- outputs/sprint-1215/wsd_scaling_50m/staging/expanded.receipt.json

## [2026-12-15 10:48:47+08:00] 发布 Sprint 1215 五域题库与 1M 审计清单 源 86c6e43255a40f3d80f1e2225b7a826252f2ab76

源提交 YYholitel/Meta-scaling-verifier-@86c6e43255a40f3d80f1e2225b7a826252f2ab76 。5760 条程序生成题含判分收据，两个版本均逐篇反解通过。三份发布副本 SHA-256 一致。训练分片和考场原文不发布。

- **Changed files:**
  - `A` `outputs/sprint-1215/data_1m/data_1m_audit.md`
  - `A` `outputs/sprint-1215/data_1m/data_1m_manifest.json`
  - `A` `outputs/sprint-1215/data_1m/generated.jsonl.gz`

## [2026-12-12 18:25:21+08:00] 新增 Hard-Edge 边缘难题选择器并归档 EXP-720K-06/07 单变量对照实测结果

1. 新增 corpus_v1/hard_edge_selector.py（融合 NLL 黄金学习区、低通过率/二轮修复前沿、多步推导复杂度与每母题广度优先覆盖上限），单元测试 test_backflow_metrics_and_decon.py 扩充至 6/6 全通过。
2. 归档 EXP-720K-06 (Backflow-20R10E-v3-Hard) 481 题零污染纯洁 MATH-500 实测 JSON：剔除 MCQ 与浅层 orca_math/gsm8k 后，Level 4 立刻从 49.18% 暴涨 +5.74 pp 满血恢复至 54.92%（追平 B2-Clean-3），Arm A purposeful_construction 飙升至全组历史最高 14/25（+24 pp），截断降为全组最低 19/481。
3. 归档 EXP-720K-07 (Backflow-20R10E-v3-HardEdge) Arm A 100 题实测：总分跃升至 53/100（超 v2 与 v3-Hard 各 +3 分，逼近 100% 同分布 B2-Clean-3 的 54/100，同时维持 construction 14/25 与 0 工具围栏）；Pure-MATH500-481 评测已在 lihy 礼貌排卡等待空闲 3090 自动执行。

- **Changed files:**
  - `M` `configs/experiment_registry.yaml`
  - `A` `corpus_v1/hard_edge_selector.py`
  - `A` `corpus_v1/outputs/backflow_audit_v1/pure_math500_481_v3_hard_pilot.json`
  - `M` `docs/experiment_ledger.md`
  - `M` `tests/test_backflow_metrics_and_decon.py`

## [2026-12-11 20:39:27+08:00] 新增远端 GPU 协作执行 Prompt、Agent Skill 与离线权重交接说明

面向通过 GitHub 协作的执行人新增 .agents/skills/remote-gpu-runner/SKILL.md、docs/RUNNER_PROMPT.md 与 docs/README_HANDOFF.md，涵盖 Qwen3-1.7B-Base 补全基线、200M 高质量回流数据生成、固定与多阶段自适应回调 Mid-training 及 7 榜闭卷评测规范；大体积 Checkpoint 权重仍保持离线交付不入 Git。

- **Changed files:**
  - `A` `.agents/skills/remote-gpu-runner/SKILL.md`
  - `A` `docs/README_HANDOFF.md`
  - `A` `docs/RUNNER_PROMPT.md`

## [2026-12-11 15:30:46+08:00] 新增严格单变量实验台账与区分规范 (experiment_registry.yaml + experiment_ledger.md)

建立不可变 exp_id 与分组隔离机制（GRP-A-50M / GRP-B-720K / GRP-C-DAPO），强制单父实验单改动变量与 MATH-500 L1-L3 vs L4-L5 分层报数；登记正在 GPU 2 运行的 EXP-720K-06 (Backflow-20R10E-v3-Hard) 与下一轮难题导向对照 EXP-720K-07 (HardEdge)。

- **Changed files:**
  - `M` `README.md`
  - `A` `configs/experiment_registry.yaml`
  - `A` `docs/experiment_ledger.md`

## [2026-12-11 15:26:15+08:00] 落地 Clean v2/v3 零瑕疵清洗、答案/结构污染专项抽样与 720K 纯洁 MATH-500 481 实测归档

1. 新增 corpus_v1/build_clean_v2_and_pilot_inputs.py 与 corpus_v1/audit_answer_structural_hq.py：完成解答侧 MATH-500 13-gram 碰撞核查（同终值泄露 0 条）与全池结构污染扫描，导出 answer_structural_hq_spotcheck.md。
2. 新增 corpus_v1/build_clean_v3.py：落地四条硬清洗规则（0 代码/工具围栏、剔除 MCQ 与倒序教辅体、去 HTML/BBCode/URL/CJK/多解法/破损嵌套 boxed、严格 1-2 boxed），经全量复检 external_clean_v3=7,643 与 reasoning_clean_v3=5,254 残余瑕疵均为 0，并构造 2,247 条高难竞赛自由作答切片。
3. 归档 lihy RTX 3090 720K 零污染纯洁 MATH-500 (481 题) 实测结果 pure_math500_481_v2_pilot.json（Backflow-20R10E-v2 在 L1-L3 达 80.35%，超 B2-Clean-3 +3.1 pp、超 B0 +4.8 pp，围栏压至 1/481），并已将高难竞赛版 Backflow-20R10E-v3-Hard 在 lihy 排队等待空闲 3090 自动复测 L4-L5；test_backflow_metrics_and_decon.py 5/5 通过。

- **Changed files:**
  - `M` `PROJECT_STATE.md`
  - `A` `corpus_v1/audit_answer_structural_hq.py`
  - `A` `corpus_v1/build_clean_v2_and_pilot_inputs.py`
  - `A` `corpus_v1/build_clean_v3.py`
  - `A` `corpus_v1/outputs/backflow_audit_v1/answer_and_structural_audit.json`
  - `A` `corpus_v1/outputs/backflow_audit_v1/answer_structural_hq_spotcheck.md`
  - `A` `corpus_v1/outputs/backflow_audit_v1/clean_v2_filter_report.json`
  - `A` `corpus_v1/outputs/backflow_audit_v1/clean_v3_filter_report.json`
  - `A` `corpus_v1/outputs/backflow_audit_v1/pure_math500_481_v2_pilot.json`
  - `M` `docs/backflow_curation_report.md`
  - `M` `tests/test_backflow_metrics_and_decon.py`

## [2026-12-11 09:08:51+08:00] 完成 20% 推理回流 + 10% 外部回流五级去污染、考题隔离、密度/NLL/探索熵量化与人工核查标注

1. 引入 20,000 条真实外部数学轨迹（NuminaMath-CoT 15k + OpenR1-Math 5k）与 6,193 条内部推理回流，对 7 大评测集 1,987 题执行 L1-L5 去污染与考题隔离，导出 quarantined_eval_items.json 与 clean_scoring_eval_sets.json（源头排除 numina:math 与 synthetic_math 后 MATH-500 零触碰留存率从 63.6% 提升至 96.2%）。
2. 新增量化指标与推理密度引擎 corpus_v1/backflow_metrics.py 及 GPU 实测脚本 scripts/score_backflow_nll_entropy.py（RTX 3090 Qwen3-1.7B-Base 600 条样本条件 NLL/PPL/探索熵 H_t），并完成 5 级去重漏斗与 4 张轨迹分布可视化图（20%R+10%E 合池 Vendi Score 提升 2.28x）。
3. 导出 60 条分层人工核查表 human_audit_v1.md（首轮即检出 orca_math 题干漏答样本并补充过滤规则），新增配置 corpus_v1/configs/mix_backflow_v2.yaml、报告 docs/backflow_curation_report.md，并更新 README.md 与 PROJECT_STATE.md；全部 26 项 CPU 单元测试与框架验证通过。

- **Changed files:**
  - `M` `PROJECT_STATE.md`
  - `M` `README.md`
  - `A` `corpus_v1/backflow_metrics.py`
  - `A` `corpus_v1/configs/mix_backflow_v2.yaml`
  - `A` `corpus_v1/generate_backflow_plots_and_human_audit.py`
  - `A` `corpus_v1/outputs/backflow_audit_v1/backflow_metrics_summary.json`
  - `A` `corpus_v1/outputs/backflow_audit_v1/clean_scoring_eval_sets.json`
  - `A` `corpus_v1/outputs/backflow_audit_v1/human_audit_samples.jsonl`
  - `A` `corpus_v1/outputs/backflow_audit_v1/human_audit_v1.md`
  - `A` `corpus_v1/outputs/backflow_audit_v1/plots/fig1_dedup_funnel_and_multiplicity.png`
  - `A` `corpus_v1/outputs/backflow_audit_v1/plots/fig2_length_and_density_distributions.png`
  - `A` `corpus_v1/outputs/backflow_audit_v1/plots/fig3_nll_entropy_landscape.png`
  - `A` `corpus_v1/outputs/backflow_audit_v1/plots/fig4_decon_similarity_and_cluster_diversity.png`
  - `A` `corpus_v1/outputs/backflow_audit_v1/quarantined_eval_items.json`
  - `A` `corpus_v1/run_backflow_curation_audit.py`
  - `A` `corpus_v1/strict_decon_audit.py`
  - `A` `docs/backflow_curation_report.md`
  - `A` `scripts/score_backflow_nll_entropy.py`
  - `A` `tests/test_backflow_metrics_and_decon.py`

## [2026-12-11 09:04:31+08:00] 新增 M1/M2/M3 元推理 Baseline 配置与 4 维元推理评测套件

新增 configs/meta_reasoning_baselines.yaml（登记 M1 Pólya-MultiStrategy、M2 Self-Backtracking/Meta-CoT、M3 SCoRe 二轮自纠错 RL 及 4 维元推理指标口径）、eval_pipeline/meta_reasoning_eval.py（OSA 2x2 规划缺口、2-Turn 中性自纠错 W->R/R->W、ProcessBench 首错定位 F1、难度自适应算力校准及多臂 Scorecard 导出）与 tests/test_meta_reasoning_eval.py，并同步更新 PROJECT_STATE.md。验证结果：tests/test_meta_reasoning_eval.py (5/5 PASS) 及 YAML 解析校验通过。

- **Changed files:**
  - `M` `PROJECT_STATE.md`
  - `A` `configs/meta_reasoning_baselines.yaml`
  - `A` `eval_pipeline/meta_reasoning_eval.py`
  - `A` `tests/test_meta_reasoning_eval.py`

## [2026-12-11 08:44:16+08:00] 新增 RL 高质量回流与双轨改写引擎、四重防污染、四层盲审门禁并对齐项目状态

新增 corpus_v1/rl_backflow.py（4 道质量漏斗、轨 A 精炼复验、轨 B 隔离 SymPy 验算、4 重防污染与 RL 世代隔离 consumed_by_midtrain_hashes.json）与 corpus_v1/audit_backflow.py（4 层风险盲审包导出与 95% Precision + 0 污染门禁）；扩展 corpus_v1/schema.py 与 mix_v1.yaml（新增 branch_backflow_clean、branch_rewrite_verified 及 backflow_rewrite_v2 预设）；对齐 docs/rl_backflow_protocol.md、PROJECT_STATE.md 与 README.md。验证结果：tests/test_rl_backflow.py (5/5 PASS)、tests/test_framework_upgrades.py (6/6 PASS)、baseline_pipeline/test_baseline.py (6/6 PASS)。

- **Changed files:**
  - `M` `PROJECT_STATE.md`
  - `M` `README.md`
  - `A` `corpus_v1/audit_backflow.py`
  - `M` `corpus_v1/configs/mix_v1.yaml`
  - `A` `corpus_v1/rl_backflow.py`
  - `M` `corpus_v1/schema.py`
  - `A` `docs/rl_backflow_protocol.md`
  - `A` `tests/test_rl_backflow.py`

## [2026-12-11 08:04:39+08:00] 标记外部参考模型与 B4 公开数学语料候选清单

新增 configs/external_references.yaml 与 docs/external_references.md，明确划分同量级参考（Qwen2.5-Math-1.5B、Qwen3-1.7B）与跨尺寸参考（OctoThinker-3B-Hybrid-Base/Short-Base、Qwen3-4B-Base），并登记 MegaMath-Web-Pro、FineMath-4+、OpenMathInstruct-2 作为 B4 公开语料候选及 2048-token 统一评测口径；已通过 PyYAML 解析校验。

- **Changed files:**
  - `A` `configs/external_references.yaml`
  - `A` `docs/external_references.md`

## [2026-12-10 23:59:53+08:00] 修复仓库工程缺陷并升级生成、打包、中训与 DAPO 后端

1. 移除坏 LFS 规则并写入真实 Qwen3-1.7B/4B tokenizer.json，修复开箱 git clone 404 失败；2. pack_shards.py 升级为 O(N) 分桶 Best-Fit（30k 文档 18M tokens 0.50s，利用率 99.19%），decontaminate.py 升级为 8-char 稀有锚点倒排索引（10k 黑名单 0.029s，50/50 零漏检）；3. generate_h20_pools.py 修复 accepted_trajectories 拼写错误、实装 ThreadPoolExecutor 并发客户端、真两段式 256-token 剪枝与诚实 token 记账、真实二轮纠错修复及单母题重复上限，去除在线静态伪模板硬拼；4. train_pipeline 新增 LazyPackedParquetDataset 惰性分片 LRU 加载、目标 dtype 直接分配 4D 掩码及 FlashAttention-2 varlen 路径；5. rl_pipeline/run_dapo.py 增加防陈旧 vLLM 快速失败门禁与权重重载钩子、批量 FSDP Rollout + stop strings、Cosine LR、CPU EMA、完整断点续训及跨 rank micro-batch 同步保护；6. 新增 tests/test_framework_upgrades.py（6/6 PASS），并通过 baseline_pipeline（6/6）、corpus_v1 干跑、train_pipeline 1-step 冒烟与 rl_pipeline 1-step 冒烟。

- **Changed files:**
  - `M` `.agents/rules/git-sync.md`
  - `M` `AGENTS.md`
  - `M` `corpus_v1/decontaminate.py`
  - `M` `corpus_v1/generate_h20_pools.py`
  - `M` `corpus_v1/pack_shards.py`
  - `D` `models/Qwen3-1.7B-Base/.gitattributes`
  - `M` `models/Qwen3-1.7B-Base/tokenizer.json`
  - `D` `models/Qwen3-4B-Base/.gitattributes`
  - `M` `models/Qwen3-4B-Base/tokenizer.json`
  - `M` `rl_pipeline/run_dapo.py`
  - `M` `scripts/git_sync.py`
  - `A` `tests/test_framework_upgrades.py`
  - `M` `train_pipeline/dataset_and_mask.py`
  - `M` `train_pipeline/run_midtrain.py`

## [2026-12-10 23:28:21+08:00] 区分代码同步和数据发布仓库

把生成数据与清单的发布目标设为 LLM_midtraining_generator- 的 main。根据远端有无提交选择首次全量或增量，记录北京时间和源提交，校验文件与远端 SHA。

- **Changed files:**
  - `M` `.agents/rules/git-sync.md`
  - `M` `AGENTS.md`

## [2026-12-10 20:11:29+08:00] 落盘中训复现入口、语料核账与 OSA 盲评

恢复中训优化器边界存盘和续训，支持按 Parquet 顺序消费分段数据。正式 Pólya 打包要求独立数学池。验真 25 个 50M 输入文件，核对共享 Replay 和符号域逐文档一致，审计公开考场重合。新增 8 条开发状态、100 母题候选及匿名评审和同题配对汇总。CPU 连续训练与断点续训的权重逐张量一致，6+8 项基线测试通过。

- **Changed files:**
  - `A` `.gitattributes`
  - `M` `baseline_pipeline/README.md`
  - `A` `baseline_pipeline/audit_strict50.py`
  - `A` `baseline_pipeline/manifests/cpu_audit_2026-12-10.json`
  - `A` `baseline_pipeline/manifests/curation_720k.json`
  - `A` `baseline_pipeline/osa_panel.py`
  - `A` `corpus_v1/audit_overlap.py`
  - `M` `corpus_v1/build_pilot_shards.py`
  - `M` `corpus_v1/decontaminate.py`
  - `M` `corpus_v1/generate_h20_pools.py`
  - `A` `train_pipeline/checkpointing.py`
  - `M` `train_pipeline/dataset_and_mask.py`
  - `M` `train_pipeline/run_midtrain.py`

## [2026-12-05 23:36:10+08:00] 同步 1.7B DAPO 实验交接指令

记录 lihy B2 最新实跑进度、完整恢复断点和 150 步停点，明确 Ours 与 B0 的代跑顺序，锁定实际运行包、题池哈希、超参和评测口径。

- **Changed files:**
  - `A` `docs/1p7b_dapo_handoff.md`

## [2026-11-29 21:40:08+08:00] 封版 200M 启航版并切换阶段二

4/4 本地席位 CPU 验收通过。语料四项硬校验及 Pólya 同底座对齐通过。冻结八题十六状态开发集与 715 题洁净池，核对 Ours 的 step_origin 和台账。中训双掩码零泄漏与 DAPO 脚手架干跑通过。保留冻结 Verifier、241/500 考场与 Pruner，补齐忽略规则隔离集群生产载荷。阶段二采用 B0、B2、Pólya-adapted、Ours 200M 比较与下游 DAPO。

- **Changed files:**
  - `M` `.gitignore`
  - `M` `PROJECT_STATE.md`
  - `A` `baseline_pilot/B0_384_spotcheck.json`
  - `A` `baseline_pilot/B0_384_spotcheck_judgments.json`
  - `A` `baseline_pilot/B0_smoke.json`
  - `A` `baseline_pilot/B0_told_smoke.json`
  - `A` `baseline_pilot/B2_continuation_smoke.json`
  - `A` `baseline_pilot/B2_smoke.json`
  - `A` `baseline_pilot/Polya-adapted_continuation_smoke.json`
  - `A` `baseline_pilot/Polya-adapted_smoke.json`
  - `A` `baseline_pilot/audit_packets.py`
  - `A` `baseline_pilot/baseline_freeze_v1.json`
  - `A` `baseline_pilot/budget_ledger.json`
  - `A` `baseline_pilot/build_ledger.py`
  - `A` `baseline_pilot/dev_states.json`
  - `A` `baseline_pilot/development_judgments.json`
  - `A` `baseline_pilot/eligible_math_pool.json`
  - `A` `baseline_pilot/freeze_baseline.py`
  - `A` `baseline_pilot/frozen_math_prompts.jsonl`
  - `A` `baseline_pilot/isolation_and_packing.json`
  - `A` `baseline_pilot/ours_historical_sample.json`
  - `A` `baseline_pilot/ours_verifier_replay.json`
  - `A` `baseline_pilot/proposal_revision.md`
  - `A` `baseline_pilot/run_cpu_pilot.py`
  - `A` `baseline_pilot/sampler_inputs.json`
  - `A` `baseline_pilot/source_audit.json`
  - `A` `baseline_pilot/test_freeze_baseline.py`
  - `A` `baseline_pipeline/README.md`
  - `A` `baseline_pipeline/__init__.py`
  - `A` `baseline_pipeline/alignment.py`
  - `A` `baseline_pipeline/choice_eval.py`
  - `A` `baseline_pipeline/ours_ledger.py`
  - `A` `baseline_pipeline/ours_protocol_v1.json`
  - `A` `baseline_pipeline/sample_cpu.py`
  - `A` `baseline_pipeline/smoke.py`
  - `A` `baseline_pipeline/test_baseline.py`
  - `A` `corpus_v1/.gitignore`
  - `M` `corpus_v1/__init__.py`
  - `M` `corpus_v1/branches/branch_solve/clean_pool.jsonl`
  - `A` `corpus_v1/build_pilot_shards.py`
  - `M` `corpus_v1/decontaminate.py`
  - `A` `corpus_v1/generate_h20_pools.py`
  - `A` `corpus_v1/ingest_replay.py`
  - `M` `corpus_v1/outputs/decon_audit_report.json`
  - `M` `corpus_v1/outputs/dryrun_summary_report.json`
  - `M` `corpus_v1/outputs/manifest.json`
  - `M` `corpus_v1/outputs/shards/shard_00000.parquet`
  - `M` `corpus_v1/pack_shards.py`
  - `M` `corpus_v1/schema.py`
  - `A` `corpus_v1/test_step3d_mock.py`
  - `A` `rl_pipeline/__init__.py`
  - `A` `rl_pipeline/configs/dapo_v1.yaml`
  - `A` `rl_pipeline/dapo_core.py`
  - `A` `rl_pipeline/outputs/antigravity2_cpu_selfcheck_report.json`
  - `A` `rl_pipeline/run_dapo.py`
  - `A` `rl_pipeline/state_eval_interface.py`
  - `A` `train_pipeline/__init__.py`
  - `A` `train_pipeline/configs/midtrain_200m_v1.yaml`
  - `A` `train_pipeline/dataset_and_mask.py`
  - `A` `train_pipeline/outputs/midtrain_cpu_dryrun_report.json`
  - `A` `train_pipeline/run_midtrain.py`

## [2026-11-29 16:39:03+08:00] 上传 11.29 Proposal v1.2

上传 2026-11-29 研究提案原稿，保留 Markdown 原始格式并核对文件哈希。

- **Changed files:**
  - `A` `11.29proposal.md`

## [2026-11-29 16:17:51+08:00] 收口 PROJECT_STATE.md 并锁定项目推进主线

按确认正文完整更新项目状态，记录数学与 Reasoning Core 冻结基线、分层剪枝封版、六窗口职责以及语料、等 Token 快验和 DAPO 主线。剪枝产物与已通过的审计报告沿用 main 上的封版版本。

- **Changed files:**
  - `M` `PROJECT_STATE.md`

## [2026-11-29 15:12:42+08:00] 封版分层 pruner_v1.0 并更新项目状态

采用已通过的纯 CPU 审计，归档分层剪枝器、冻结数学权重、符号域提取器和三域混训消融。完整覆盖 PROJECT_STATE.md，记录 24×H20 语料、四组快验与下游 DAPO 主线。

- **Changed files:**
  - `M` `PROJECT_STATE.md`
  - `A` `pruner_v1_release_audit.md`
  - `A` `pruning_pipeline/build_dataset.py`
  - `A` `pruning_pipeline/extractors.py`
  - `A` `pruning_pipeline/freeze_selfcheck.py`
  - `A` `pruning_pipeline/outputs/ablation_multidomain_probe/pruner_v1_gate_report.md`
  - `A` `pruning_pipeline/outputs/ablation_multidomain_probe/pruning_head_v1_multidomain.npz`
  - `A` `pruning_pipeline/outputs/dataset_manifest.json`
  - `A` `pruning_pipeline/outputs/interface_check.json`
  - `A` `pruning_pipeline/outputs/pruner_v1_freeze_manifest.json`
  - `A` `pruning_pipeline/outputs/pruner_v1_multidomain/dataset_manifest.json`
  - `A` `pruning_pipeline/outputs/pruner_v1_multidomain/gate_metrics.json`
  - `A` `pruning_pipeline/outputs/pruner_v1_multidomain/label_manifest.json`
  - `A` `pruning_pipeline/outputs/pruner_v1_multidomain/trajectories.jsonl`
  - `A` `pruning_pipeline/outputs/pruning_head_v1.npz`
  - `A` `pruning_pipeline/outputs/step3a_phase1/candidate_status.json`
  - `A` `pruning_pipeline/pruner.py`

## [2026-11-29 12:55:25+08:00] 封版项目状态与 pruner_v1.0 准出门禁

记录六窗口写隔离及职责、两个已冻结提交、pruner_v1.0 四条正式准出门禁和后续 Mid-training / GRPO 主线。本次人工暂存仅包含 PROJECT_STATE.md。

- **Changed files:**
  - `A` `PROJECT_STATE.md`

## [2026-11-29 12:13:09+08:00] Add Reasoning Core automaton source and frozen cross-domain holdout

Added finite_automaton_execution as a CPU-only source. Generated 500 training candidates and 250 permanent holdout tasks per domain; all positive and negative self-checks passed, with unique template hashes and zero overlap against the 241-item math evaluation set or the training split.

- **Changed files:**
  - `M` `sources/README.md`
  - `A` `sources/automaton_source.py`
  - `M` `sources/opening_core_adapter.py`
  - `M` `sources/outputs/opening_core_selfcheck.json`
  - `M` `sources/outputs/opening_core_tasks.jsonl`
  - `A` `sources/outputs/rc_eval_holdout_500.jsonl`
  - `A` `sources/outputs/rc_eval_holdout_selfcheck.json`

## [2026-11-26 09:44:24+08:00] Stage 2 二次防泄题复审通过并封版

CPU 逐条核对 Family B 原 EMPTY 的 46 条中性提示及实际推理输入。241 条永久留出与 724 条训练候选均保留原始题面，模板哈希交集为 0。verifier_v1.0 冻结状态和配置加载通过。

- **Changed files:**
  - `A` `eval_pipeline/outputs/repair_funnel_v2/neutral_empty46/stage2_release_audit.md`

## [2026-11-26 09:10:57+08:00] 提示词使用中性结果

去掉 Family B 的 EMPTY 提示中对实解存在性的断言，改为中性核验定义域和代回。仅重跑原 46 题，原协议四样本下 1.7B 通过 46/46，无需 4B。GPU 推理 57.20 秒，CPU 重判 1.39 秒。局部刷新 46 条全量记录及其重叠试点和两套产物，其他 953 条与永久留出、训练池成员均保持原样。全量 965/999，1.7B/4B 分别 767/198。已核对逐题范围、源判分器哈希和复用入口。

- **Changed files:**
  - `M` `eval_pipeline/outputs/repair_and_reusable_eval_report.md`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/clean_all.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/clean_pilot.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/full_funnel_verified.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/full_large/scored.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/full_large/selected.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/full_small/scored.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/full_small/selected.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/full_small/unrecovered.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/neutral_empty46/manifest.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/neutral_empty46/prompts.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/neutral_empty46/refresh.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/neutral_empty46/scored.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/neutral_empty46/scoring.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/neutral_empty46/selected.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/pilot_report.md`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/pilot_result.json`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/pilot_small/scored.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/pilot_small/selected.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/pilot_small_selected.jsonl`
  - `M` `eval_pipeline/outputs/repair_funnel_v2/protocol.json`
  - `M` `eval_pipeline/outputs/repair_funnel_v2_report.md`
  - `M` `eval_pipeline/outputs/repaired_train_candidates.jsonl`
  - `M` `eval_pipeline/outputs/reusable_repaired_eval_set.jsonl`
  - `A` `eval_pipeline/refresh_neutral_empty46.py`
  - `M` `eval_pipeline/run_repair_funnel.py`

## [2026-11-26 08:35:00+08:00] 判分器修复：反复输出问题、求解符号、积分

沿用冻结的 verifier_v1.0。修复流程移除旧错解锚定，记录停机原因，针对方程验根、区间符号和积分换元加入无泄露诊断，采用 1.7B 四样本和 4B 兜底。100 题试点通过 97 题，全量恢复 965/999，最终 INFRA_FAIL 为 0。冻结 241 条复用留出与 724 条训练候选，模板哈希交集为 0。已验证判分器哈希、代码语法、逐题结果与复用入口。

- **Changed files:**
  - `A` `eval_pipeline/build_reusable_repair_eval.py`
  - `A` `eval_pipeline/outputs/b0_repaired_budget2048.jsonl`
  - `A` `eval_pipeline/outputs/b0_repaired_summary.json`
  - `A` `eval_pipeline/outputs/one_round_repair/repair_inference_manifest.json`
  - `A` `eval_pipeline/outputs/one_round_repair/repair_input_metadata.jsonl`
  - `A` `eval_pipeline/outputs/one_round_repair/repair_launch_attempt1.json`
  - `A` `eval_pipeline/outputs/one_round_repair/repair_preparation.json`
  - `A` `eval_pipeline/outputs/one_round_repair/repair_prompts.jsonl`
  - `A` `eval_pipeline/outputs/one_round_repair/repair_raw.jsonl`
  - `A` `eval_pipeline/outputs/one_round_repair/repair_scoring.json`
  - `A` `eval_pipeline/outputs/one_round_repair/repair_verified.jsonl`
  - `A` `eval_pipeline/outputs/repair_and_reusable_eval_report.md`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/anchoring_audit.md`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/clean_all.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/clean_pilot.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_funnel_verified.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_large/manifest.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_large/scored.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_large/scoring.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_large/selected.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_large/unrecovered.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_small/manifest.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_small/scored.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_small/scoring.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_small/selected.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/full_small/unrecovered.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_large/manifest.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_large/scored.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_large/scoring.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_large/selected.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_large_selected.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_report.md`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_result.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_small/manifest.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_small/scored.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_small/scoring.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_small/selected.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/pilot_small_selected.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/protocol.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/v1_snapshot/b0_repaired_budget2048.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/v1_snapshot/b0_repaired_summary.json`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/v1_snapshot/repaired_train_candidates.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2/v1_snapshot/reusable_repaired_eval_set.jsonl`
  - `A` `eval_pipeline/outputs/repair_funnel_v2_report.md`
  - `A` `eval_pipeline/outputs/repaired_train_candidates.jsonl`
  - `A` `eval_pipeline/outputs/reusable_repaired_eval_set.jsonl`
  - `M` `eval_pipeline/run_b0_eval.py`
  - `A` `eval_pipeline/run_one_round_repair.py`
  - `A` `eval_pipeline/run_repair_funnel.py`

## [2026-11-25 16:23:39+08:00] 正式冻结 verifier_v1.0 并归档 Layer 3 终审

写入 60 条人工确认标签。正式门禁 Precision 97.22%、FNR 0.00%，记录 AUDIT_032 回退提取边界。归档 3000 题双臂 Layer 3 逐条复核（0/3 误杀）与跳步分析。配置加载、60/60 自洽及 23/23 对抗测试通过。

- **Changed files:**
  - `M` `configs/exp_config_v1.yaml`
  - `A` `eval_pipeline/audit_layer3_and_skip_3000.py`
  - `A` `eval_pipeline/outputs/b0_auto_cue_999_subtypes.json`
  - `A` `eval_pipeline/outputs/bad_case_log.jsonl`
  - `A` `eval_pipeline/outputs/human_audit_precheck.md`
  - `M` `eval_pipeline/outputs/human_audit_sheet.jsonl`
  - `A` `eval_pipeline/outputs/layer3_and_skip_verdict_3000.md`
  - `A` `eval_pipeline/outputs/verifier_v1_freeze_report.md`

## [2026-11-25 12:24:15+08:00] 分析 3000 题三臂真实 Bad Cases

新增原始数据量与三类主要错因报告、逐条诊断 JSON 和 CPU 复算脚本。核对 9000 对原始与裁决记录，筛查 1532 条错积分，复核 204 条显式空集及 195 条截断中的 4 个闭合答案框。校验原始输入 SHA-256 和错误计数。

- **Changed files:**
  - `A` `eval_pipeline/analyze_real_3000_bad_cases.py`
  - `A` `eval_pipeline/outputs/real_3000_bad_case_analysis.json`
  - `A` `eval_pipeline/outputs/real_3000_bad_case_analysis.md`

## [2026-11-25 12:23:50+08:00] Audit short and formula-free Raw responses offline

Slice the saved 3,000 Raw outputs at fewer than 200 tokens and by detected intermediate formula markers. Compare both error definitions and add a within-Family C comparison. Ran the zero-GPU script and manually checked the initial formula misses against the original align blocks.

- **Changed files:**
  - `A` `eval_pipeline/analyze_raw_short_slice.py`
  - `A` `eval_pipeline/outputs/real_3000_raw_short_slice.md`

## [2026-11-25 12:19:13+08:00] Verify timestamped project uploads on GitHub

Add the Codex project rule and scope commits to explicitly staged files. Use the same Beijing timestamp in the subject and changelog. Push the exact commit and verify the remote SHA. Verified two local test commits and checked staged diffs.

- **Changed files:**
  - `M` `.agents/rules/git-sync.md`
  - `A` `AGENTS.md`
  - `M` `scripts/git_sync.py`

## [2026-11-25 12:16:21 +0800] Add timestamped GitHub auto-sync script, changelog, and workspace rule

Added scripts/git_sync.py (auto timestamp + CHANGELOG.md + large-file guard + push to origin/main) and .agents/rules/git-sync.md so every future update is automatically committed with a timestamp and pushed to YYholitel/Meta-scaling-verifier-.

- **Changed files:**
  - `??` `.agents/`
  - `??` `scripts/git_sync.py`
