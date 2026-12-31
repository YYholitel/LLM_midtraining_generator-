# VeriDrift 一键式 GPU 补充实验包（3090 / A100，预计 15–25 分钟跑完）

## 这个包跑什么？（零训练、纯前向特征提取）
1. **外部真实公开题交叉验证（`MATH-500-100`）**：100 对真实 `MATH-500` 人类解答（覆盖 7 学科 × Level 1–4，SHA-256 冻结），测原生 Logit 的 `R_same` vs `R_cross`（同 50% 机会基线）、`J@0` 和 `C@b*`。
2. **严格零模板重叠探针（彻底封死模板泄漏质疑）**：
   - `MultiStep-120` **24 折 LOTO**（Leave-One-Template-Out，零模板重叠）与 **6 折 LODO**（Leave-One-Domain-Out）；
   - `MATH-500-100` **7 折 LOSO**（Leave-One-Subject-Out）；
   - 同台对比三种探针：`Mass-Mean (u)`、`Dual-Ridge`、以及针对中点漂移的 **Woodbury 中点白化 LDA** $w_{\text{mid}} = (\Sigma_{\text{mid}} + \lambda I)^{-1}u$。
3. **跨套件零样本因果读出替换**：只在 `Original-100` 上拟合 1 维读出方向，**零样本替换** $W_{\text{yes}} - W_{\text{no}}$，测 `Extension-200`、`MultiStep-120`、`MATH-500-100` 的 `R_cross` 和 `J@0`。

## 一键运行方法（解压后只需一行命令）

```bash
unzip veridrift_gpu_supplement_oneclick.zip -d veridrift_supp
cd veridrift_supp

# 方式 A：直接指向存放模型权重的根目录（自动发现目录下所有 HF 模型）
bash run_oneclick.sh /path/to/your/models_dir

# 方式 B：如果你已有上次跑 A100 的 models_a100.json 清单
MODELS_JSON=/path/to/models_a100.json bash run_oneclick.sh
```

- 支持 `--resume` 断点续跑、OOM 自动减半 batch、单模型报错隔离不中断；
- 单卡 A100 上用 `bfloat16`（默认）约 **2 分钟/模型**（10 个模型合计 ~20 分钟）；如需 `float32` 只需传第 3 参数：`bash run_oneclick.sh /path/to/models_dir ./results float32`。
- 跑完会自动打包 **`gpu_supplement_return.tar.gz`**（体积 < 5 MB），直接把这一个文件传回即可！
