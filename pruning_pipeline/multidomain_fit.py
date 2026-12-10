"""Fit and audit the Step 3A three-domain frozen-backbone linear candidate."""

from __future__ import annotations

import argparse
import importlib.abc
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .build_dataset import OUT, SEED, VERIFIER_SHA, read_jsonl, sha, write_json, write_jsonl
from .fit_and_report import full_metrics, load_data, pruning_metrics, read_json
from .pruner import MULTIDOMAIN_HEAD, Pruner, linear_probabilities

DOMAINS = ("math", "graph_pathfinding", "finite_automaton_execution")
NODE = 256
FIT_FPR = .05
FPR_LIMIT = .10
MATH_ORACLE = .1565
MIN_MATH_SHARE = .55
EDGE_MIN_SAVINGS = .30
OFFICIAL = "110d92d3"


def load_blocks(out, math_out):
    math_rows, math_features, math_lengths, _, _, _ = load_data(math_out)
    math_ids = np.asarray([r["split"] != "calibration" for r in math_rows])
    for row in math_rows:
        row["domain"] = "math"
        row["parsed"] = row["parse_mode"] in {"strict", "fallback_warn"}
    cross_rows = read_jsonl(out / "trajectories.jsonl")
    labels = read_json(out / "label_manifest.json")
    feature = read_json(out / "multidomain_feature_manifest.json")
    generation = read_json(out / "generation_manifest.json")
    if (not 1 <= len(feature["gpus"]) <= 4 or any(feature["worker_exit_codes"])
            or feature["slots"] != ["full", NODE] or labels["trajectory_sha256"] != sha(out / "trajectories.jsonl")
            or feature["generation_sha256"] != labels["generation_sha256"]
            or feature["tasks_sha256"] != sha(out / "tasks.jsonl")
            or {g["id"] for g in feature["gpus"]} - {g["id"] for g in generation["gpus"]}):
        raise ValueError("Inconsistent feature and generation provenance")
    num_shards = len(feature["gpus"])
    cross = np.empty((len(cross_rows), 2, math_features.shape[-1]), dtype=np.float16)
    retokenized = np.zeros(len(cross_rows), dtype=bool)
    for i in range(num_shards):
        with np.load(out / f"multidomain_features_{i}.npz", allow_pickle=False) as block:
            if block["example_ids"].tolist() != [row["example_id"] for row in cross_rows[i::num_shards]]:
                raise ValueError(f"Feature assignment mismatch in shard {i}")
            cross[i::num_shards] = block["features"]
            retokenized[i::num_shards] = block["prefix_retokenized"]
    rows = [r for r, include in zip(math_rows, math_ids, strict=True) if include] + cross_rows
    features = np.concatenate([math_features[math_ids, :2], cross])
    lengths = np.concatenate([math_lengths[math_ids], [r["logged_gen_tokens"] for r in cross_rows]])
    mismatch = np.concatenate([np.zeros(int(math_ids.sum()), dtype=bool), retokenized])
    return rows, features, lengths, mismatch, generation, feature


def masks_and_leakage(rows, project):
    fit = np.asarray([r["split"] == "fit" for r in rows])
    val = np.asarray([r["split"] == "validation" for r in rows])
    domain = np.asarray([r["domain"] for r in rows])
    rc = {r["template_hash"] for r in read_jsonl(project / "sources/outputs/rc_eval_holdout_500.jsonl")}
    math = {r["template_hash"] for r in read_jsonl(project / "eval_pipeline/outputs/reusable_repaired_eval_set.jsonl")}
    fit_hashes = {r["template_hash"] for r in rows if r["split"] == "fit"}
    val_hashes = {r["template_hash"] for r in rows if r["split"] == "validation"}
    active = fit_hashes | val_hashes
    if (not (fit | val).all() or len(rc) != 500 or len(math) != 241 or fit_hashes & val_hashes
            or active & (rc | math)):
        raise ValueError("Permanent holdout or fit/validation isolation violation")
    for name in DOMAINS[1:]:
        if (int((fit & (domain == name)).sum()), int((val & (domain == name)).sum())) != (400, 200):
            raise ValueError(f"Incorrect domain split for {name}")
    return fit, val, domain, {"fit_val_overlap": 0, "rc_holdout_overlap": 0, "math_holdout_overlap": 0}


def choose_prune_threshold(y, scores, lengths):
    positive_scores = np.sort(scores[(lengths > NODE) & y])
    if not len(positive_scores):
        raise ValueError("Cannot calibrate false-prune rate without eligible positives")
    max_errors = int(np.floor(FIT_FPR * len(positive_scores)))
    # The boundary and any ties are retained by the strict score < threshold rule.
    return float(positive_scores[max_errors])


def choose_full_threshold(y, scores, min_precision=0.0):
    if not y.any() or y.all():
        raise ValueError("Both labels required for grading calibration")
    best = []
    for threshold in np.union1d(np.arange(.025, 1., .025), scores):
        pos = scores >= threshold
        tp = int((pos & y).sum())
        fp = int((pos & ~y).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        if precision >= min_precision:
            balanced = (tp / y.sum() + (len(y) - y.sum() - fp) / (~y).sum()) / 2
            best.append((balanced, precision, -abs(threshold - .5), float(threshold)))
    if not best and min_precision:
        return choose_full_threshold(y, scores)
    return max(best)[-1]


def evaluate(y, scores, lengths, parsed, mismatch, prune_at, full_at):
    grading = full_metrics(y, scores[:, 0], full_at)
    pruning = pruning_metrics(y, scores[:, 1], lengths, NODE, prune_at)
    oracle_tokens = int(np.maximum(lengths[~y] - NODE, 0).sum())
    oracle_rate = oracle_tokens / pruning["tokens_total"]
    return {
        **grading, **pruning, "parsed": int(parsed.sum()), "parse_rate": float(parsed.mean()),
        "pass_rate": float(y.mean()), "full_threshold": full_at, "oracle_tokens": oracle_tokens,
        "oracle_rate": oracle_rate,
        "oracle_share": pruning["token_savings_rate"] / oracle_rate if oracle_rate else None,
        "fixed_math_oracle_share": pruning["token_savings_rate"] / MATH_ORACLE,
        "prefix_retokenized": int(mismatch.sum()),
    }


def fit_and_score(project, out, weights_path):
    if weights_path.resolve() == MULTIDOMAIN_HEAD.resolve():
        raise ValueError("The archived multidomain probe is read-only")
    started = time.monotonic()
    rows, features, lengths, mismatch, generation, extraction = load_blocks(out, project / "pruning_pipeline/outputs")
    fit, val, domain, leakage = masks_and_leakage(rows, project)
    y = np.asarray([r["accept"] for r in rows], dtype=bool)
    parsed = np.asarray([r["parsed"] for r in rows], dtype=bool)
    eligible = np.column_stack((np.ones(len(rows), dtype=bool), lengths > NODE))
    if not np.isfinite(features[eligible]).all():
        raise ValueError("Non-finite eligible feature")
    fit_eligible = eligible & fit[:, None]
    trajectory_weight = np.zeros(len(rows))
    for name in DOMAINS:
        member = fit & (domain == name)
        trajectory_weight[member] = fit.sum() / (len(DOMAINS) * member.sum())
    repetition, _ = np.where(fit_eligible)
    sample_weight = trajectory_weight[repetition] / eligible.sum(axis=1)[repetition]
    x_fit = features[fit_eligible].astype(np.float32)
    scaler = StandardScaler()
    x_fit_scaled = scaler.fit(x_fit, sample_weight=sample_weight).transform(x_fit)
    model = LogisticRegression(C=.05, solver="liblinear", max_iter=1000, random_state=SEED)
    model.fit(x_fit_scaled, y[repetition], sample_weight=sample_weight)
    arrays = (scaler.mean_, scaler.scale_, model.coef_[0], model.intercept_[0])
    scores = np.full(eligible.shape, np.nan)
    scores[eligible] = linear_probabilities(features[eligible].astype(np.float32), *arrays)
    prune, full, metrics = {}, {}, {}
    for name in DOMAINS:
        train = fit & (domain == name)
        valid = val & (domain == name)
        prune[name] = choose_prune_threshold(y[train], scores[train, 1], lengths[train])
        full[name] = choose_full_threshold(y[train], scores[train, 0], .90 if name == "math" else 0.)
        metrics[name] = {
            "fit": evaluate(y[train], scores[train], lengths[train], parsed[train], mismatch[train], prune[name], full[name]),
            "validation": evaluate(y[valid], scores[valid], lengths[valid], parsed[valid], mismatch[valid], prune[name], full[name]),
        }
        if metrics[name]["fit"]["false_prune_rate"] > FIT_FPR:
            raise ValueError(f"Fit calibration overshot 5% on {name}")
    default_full = choose_full_threshold(y[fit], scores[fit, 0])
    npz_temp = weights_path.with_suffix(".tmp.npz")
    np.savez(npz_temp, mean=arrays[0], scale=arrays[1], weights=arrays[2], bias=arrays[3],
             prune_threshold=min(prune.values()), prune_node=NODE, full_threshold=default_full,
             domains=np.asarray(DOMAINS), domain_prune_thresholds=np.asarray(list(prune.values())),
             domain_full_thresholds=np.asarray(list(full.values())), verifier_sha=np.asarray(VERIFIER_SHA),
             seed=SEED, state_sha=np.asarray(OFFICIAL))
    npz_temp.replace(weights_path)
    cross = val & (domain != "math")
    write_jsonl(out / "validation_predictions.jsonl", (
        {"example_id": row["example_id"], "domain": row["domain"], "template_hash": row["template_hash"],
         "accept": row["accept"], "parsed": row["parsed"], "tokens": int(lengths[i]),
         "full_score": float(scores[i, 0]), "prefix_score": float(scores[i, 1]) if eligible[i, 1] else None,
         "pruned": bool(eligible[i, 1] and scores[i, 1] < prune[row["domain"]])}
        for i, row in enumerate(rows) if val[i]
    ))
    write_json(out / "gate_metrics.json", {
        "project_state": OFFICIAL, "metrics": metrics, "leakage": leakage, "weights_sha256": sha(weights_path),
        "cross_pooled_auroc": full_metrics(y[cross], scores[cross, 0], default_full)["auroc"],
        "generation": generation, "extraction": extraction, "fit_sec": time.monotonic()-started,
        "default_prune_threshold": min(prune.values()), "default_full_threshold": default_full,
    })
    for name in DOMAINS:
        m = metrics[name]["validation"]
        print(name, *(m[key] for key in ("n", "parse_rate", "pass_rate", "auroc", "precision",
                                        "false_prune_rate", "token_savings_rate", "oracle_rate")), flush=True)


class SolverImportGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"sources", "menv_v2", "eval_pipeline", "reasoning_core"}:
            raise ImportError(f"Unexpected solver import: {fullname}")
        return None


def check_interface(model, weights, out, device):
    import inspect
    import torch

    if str(device).startswith("cuda"):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.isdecimal() or torch.cuda.device_count() != 1:
            raise RuntimeError("One pinned physical GPU required for interface self-test")
        actual = str(getattr(torch.cuda.get_device_properties(0), "uuid", "")).removeprefix("GPU-")
        if actual and actual != os.environ["PRUNING_GPU_UUID"].removeprefix("GPU-"):
            raise RuntimeError("Interface CUDA UUID mismatch")
    count = 0
    guard = SolverImportGuard()
    sys.meta_path.insert(0, guard)
    try:
        if tuple(inspect.signature(Pruner.__call__).parameters) != ("self", "prompt", "partial_or_full_text", "domain"):
            raise ValueError("Unexpected text interface signature")
        scorer = Pruner(model, head_path=weights, device=device)
        if any(param.requires_grad for param in scorer.model.parameters()):
            raise ValueError("Backbone parameters are not frozen")
        if set(scorer.domain_prune_thresholds) != set(DOMAINS):
            raise ValueError("Candidate domain calibration missing")
        inputs = [
            ("Simplify the expression x+x.", "Combining the two equal terms gives 2x."),
            ("List a route from node 3 to node 7.", "I start at node 3 and follow the edge to"),
            ("Give the final state of the machine.", "After the last symbol the final state is 2."),
        ]
        for prompt, text in inputs:
            base = scorer(prompt, text)
            for domain in (None, *DOMAINS, "unconfigured_domain"):
                result = scorer(prompt, text, domain=domain)
                expected = "prune" if result["score"] < scorer.threshold_for(domain) else "keep"
                if (set(result) != {"decision", "score"} or result["decision"] != expected
                        or not 0 <= result["score"] <= 1 or result["score"] != base["score"]):
                    raise ValueError(f"Invalid text-API result for domain={domain}")
                count += 1
            if scorer.threshold_for("unconfigured_domain") != scorer.threshold_for():
                raise ValueError("Unknown domain should use the default threshold")
    finally:
        sys.meta_path.remove(guard)
    write_json(out / "interface_check.json", {"pass": True, "calls": count, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                                "weights_sha256": sha(weights), "solver_imports_blocked": True})
    print(f"Pure-text interface passed {count} calls.", flush=True)


def render_report(out, report, wall_time):
    data = read_json(out / "gate_metrics.json")
    diagnostic = read_json(out / "automaton_diagnosis.json")
    interface = read_json(out / "interface_check.json")
    if interface["weights_sha256"] != data["weights_sha256"]:
        raise ValueError("Interface self-test used a different head")
    metrics = data["metrics"]
    val = {name: item["validation"] for name, item in metrics.items()}
    status = {
        1: all(m["false_prune_rate"] is not None and m["false_prune_rate"] <= FPR_LIMIT for m in val.values()),
        2: (all(m["false_prune_rate"] is not None and m["false_prune_rate"] <= FPR_LIMIT for m in val.values())
            and val["math"]["token_savings_rate"] >= MATH_ORACLE * MIN_MATH_SHARE
            and all(val[name]["token_savings_rate"] >= EDGE_MIN_SAVINGS for name in DOMAINS[1:])),
        3: (val["math"]["auroc"] is not None and val["math"]["auroc"] >= .85
            and val["math"]["precision"] is not None and val["math"]["precision"] >= .90
            and all(val[name]["auroc"] is not None and val[name]["auroc"] >= .80 for name in DOMAINS[1:])),
        4: interface["pass"],
    }
    predictions = read_jsonl(out / "validation_predictions.jsonl")
    upper_at_limit = {}
    for name in DOMAINS:
        positive_remainders = sorted(
            (r["tokens"] - NODE for r in predictions
             if r["domain"] == name and r["accept"] and r["tokens"] > NODE),
            reverse=True,
        )
        allowed = len(positive_remainders) // 10
        ceiling = val[name]["oracle_tokens"] + sum(positive_remainders[:allowed])
        upper_at_limit[name] = ceiling / val[name]["tokens_total"]
    labels = ("数学", "图寻路", "有限自动机")
    lines = [
        "# Step 3A 三域联合剪枝正式验收", "",
        f"门禁以 PROJECT_STATE.md {OFFICIAL} 为准。总体结论 **{'PASS · 可冻结' if all(status.values()) else 'FAIL · 保留候选'}**。", "",
        "## 未见模板验证集", "",
        "| 域 | N | 可解析率 | 通过率 | 完整 AUROC | Precision | 256-token 误剪 | Token 节省 | 零误剪 Oracle | Oracle 占比 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def pct(number):
        return "无分母" if number is None else f"{number:.2%}"

    def auc(number):
        return "无正负双类" if number is None else f"{number:.4f}"

    for label, name in zip(labels, DOMAINS, strict=True):
        m = val[name]
        lines.append(
            f"| {label} | {m['n']} | {pct(m['parse_rate'])} | {pct(m['pass_rate'])} | {auc(m['auroc'])} | "
            f"{pct(m['precision'])} | {pct(m['false_prune_rate'])} ({m['false_pruned']}/{m['eligible_accepted']}) | "
            f"{pct(m['token_savings_rate'])} | {pct(m['oracle_rate'])} | {pct(m['oracle_share'])} |"
        )
    lines += [
        "", "误剪率分母为通过且达到 256-token 检查点的作答。节省率以完整验证集 token 数为分母。",
        "双域按真实采样 token 记录及其 256-token 文本前缀回放，数学沿用既有缓存的重分词口径。结果衡量 token 数，"
        "未计剪枝推理开销或 GPU 墙钟提速。零误剪 Oracle 仅停止最终失败的、长度超过节点的作答。",
        f"数学准出计算采用固定 Oracle 15.65%，本次节省占该固定基线的 {pct(val['math']['fixed_math_oracle_share'])}。"
        f"双域合并 AUROC 为 {auc(data['cross_pooled_auroc'])}。",
        "Oracle 占比含误剪所省的 token，超过 100% 表示有通过作答被剪。"
        f"仅计失败作答的节省率为数学 {pct(val['math']['safe_token_savings_rate'])}、"
        f"图寻路 {pct(val['graph_pathfinding']['safe_token_savings_rate'])}、"
        f"自动机 {pct(val['finite_automaton_execution']['safe_token_savings_rate'])}。",
        f"自动机即使知道全部真值，在 10% 误剪红线内也最多节省 "
        f"{pct(upper_at_limit['finite_automaton_execution'])}。因此当前验证快照的 256-token 工作点达不到 30%。", "",
        "## 四条正式门禁", "",
        "| 门禁 | 结果 | 依据 |", "| --- | --- | --- |",
        f"| 1. 各域 256-token 误剪率 ≤10% | {'PASS' if status[1] else 'FAIL'} | 各域分子和分母见上表，目标为 ≤5%。 |",
        f"| 2. 数学 ≥55% Oracle，两边缘域各省 ≥30% | {'PASS' if status[2] else 'FAIL'} | 数学按固定 Oracle 核验，双域按真实采样长度回放。 |",
        f"| 3. 数学 AUROC ≥0.85、Precision ≥90%，双域各 AUROC ≥0.80 | {'PASS' if status[3] else 'FAIL'} | 完整轨迹未见模板验证值见上表。 |",
        f"| 4. 冻结骨干、单层头、纯文本接口 | {'PASS' if status[4] else 'FAIL'} | 禁用求解器包导入，{interface['calls']} 次实际调用，包含省略域和未知域。 |",
        "", "## 校准与数据隔离", "",
        "| 域 | fit 作答数 | 256-token 阈值 | fit 误剪率 | 完整判分阈值 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, name in zip(labels, DOMAINS, strict=True):
        m = metrics[name]["fit"]
        lines.append(f"| {label} | {m['n']} | {m['threshold']:.8f} | {pct(m['false_prune_rate'])} | {m['full_threshold']:.8f} |")
    lines += [
        "",
        "冻结 Qwen3-1.7B-Base，对末位隐状态及作答均值做 L2 单层线性拟合。每域等总权重，"
        "单条轨迹的完整和前缀特征平分权重。标准化、拟合及阈值校准仅使用 fit 数据。",
        "校准使用同一 fit 分区的拟合内分数。三个域的 fit 误剪均控制在 5% 内，验证结果显示该阈值无法外推。",
        "两边缘域各 600 道独立难度 0.10 题，各域 400 fit / 200 val。训练侧、验证侧与两套永久留出的模板交集均为 0。",
        "确定性求解器仍负责轨迹入语料 1 前的最终验收。",
        f"无域名时采用全局阈值 {data['default_prune_threshold']:.8f}，可显式传入域名使用分域阈值。",
        "调用方通过 head_path 显式载入 pruning_head_v1_multidomain.npz 候选。", "",
        "## 自动机解析诊断", "",
        f"旧开发集 50 条，可解析从 {diagnostic['prior_parsed']} 提升到 {diagnostic['new_parsed']}。"
        f"兼容提取补回 {diagnostic['natural_conclusion']} 条自然语言结论，"
        f"{diagnostic['token_limit']} 条为 token 上限截断。新验证集可解析率为 "
        f"{pct(val['finite_automaton_execution']['parse_rate'])}。", "",
        "## 运行记录", "",
        f"lihy 采样 GPU {[g['id'] for g in data['generation']['gpus']]}，采样 {data['generation']['elapsed_sec']:.2f} 秒。"
        f"特征用卡 {[g['id'] for g in data['extraction']['gpus']]}，提取 {data['extraction']['elapsed_sec']:.2f} 秒。"
        f"接口自测 GPU {interface['gpu']}，CPU 联合拟合 {data['fit_sec']:.2f} 秒。端到端 {wall_time:.1f} 秒。",
        f"候选权重 SHA-256 为 {data['weights_sha256']}。验收统计与逐条预测见同批次产物目录。", "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")
    write_json(out / "gate_status.json", {"gates": status, "frozen": all(status.values()), "wall_sec": wall_time, "oracle_at_10pct_fpr": upper_at_limit})
    print(status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "interface", "report"))
    parser.add_argument("--project", type=Path, default=OUT.parents[1])
    parser.add_argument("--output", type=Path, default=OUT / "pruner_v1_multidomain")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--wall-sec", type=float)
    args = parser.parse_args()
    if args.command == "fit":
        weights = args.weights or args.output.parent / MULTIDOMAIN_HEAD.name
        fit_and_score(args.project, args.output, weights)
    elif args.command == "interface":
        if args.model is None:
            parser.error("interface requires --model")
        check_interface(args.model, args.weights or MULTIDOMAIN_HEAD, args.output, args.device)
    else:
        if args.wall_sec is None:
            parser.error("report requires --wall-sec")
        render_report(args.output, args.output.parent / "pruner_v1_gate_report.md", args.wall_sec)


if __name__ == "__main__":
    main()
