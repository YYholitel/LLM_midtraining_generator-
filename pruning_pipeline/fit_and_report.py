"""Fit a shared binary head and evaluate automatic grading and early pruning."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .build_dataset import FAMILIES, OUT, SEED, VERIFIER_SHA, index, read_jsonl, sha, write_json, write_jsonl
from .pruner import NODES, SLOTS


PRUNE_GRID = (0, .005, .01, .025, .05, .075, .10, .15, .20, .25, .30, .40, .50, .60, .70, .80, .90)
FALSE_PRUNE_LIMIT = .05


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_data(out):
    dataset = out / "trajectories.jsonl"
    corpus, extraction = (read_json(out / name) for name in ("dataset_manifest.json", "feature_manifest.json"))
    if (tuple(extraction["slots"]) != SLOTS or not 1 <= len(extraction["gpus"]) <= 4
            or extraction["worker_exit_codes"] != [0] * len(extraction["gpus"])
            or sha(dataset) != corpus["trajectory_sha256"] or corpus["trajectory_sha256"] != extraction["trajectory_sha256"]
            or any(corpus[key] for key in ("permanent_intersection", "fit_validation_intersection",
                                           "fit_calibration_intersection"))):
        raise ValueError("Invalid features manifest or template leakage")
    rows = read_jsonl(dataset)
    keys = list(index(rows, "example_id"))
    labels = index(read_jsonl(out / "repair_labels.jsonl"), "example_id")
    if labels.keys() != {r["example_id"] for r in rows if r["source"] == "repair"}:
        raise ValueError("The label ledger does not cover the repaired trajectories")
    for row in rows:
        if row["source"] == "repair":
            score = labels[row["example_id"]]
            if score["accept"] is not row["accept"] or score["verifier_version"] != "verifier_v1.0":
                raise ValueError(f"Invalid frozen repair label: {row['example_id']}")
            row["parse_mode"] = score["parse_mode"]
        if type(row["accept"]) is not bool or row["parse_mode"] is None:
            raise ValueError(f"Incomplete verifier label: {row['example_id']}")
    blocks, lengths, feature_keys = [], [], []
    for shard in range(len(extraction["gpus"])):
        with np.load(out / f"features_{shard}.npz", allow_pickle=False) as block:
            block_ids = block["example_ids"].tolist()
            if block_ids != keys[shard::len(extraction["gpus"])]:
                raise ValueError(f"Unexpected membership of shard {shard}")
            blocks.append(block["features"])
            lengths.append(block["lengths"])
            feature_keys.extend(block_ids)
    where = {key: i for i, key in enumerate(feature_keys)}
    order = [where[key] for key in keys]
    features = np.concatenate(blocks, axis=0)[order]
    lengths = np.concatenate(lengths)[order]
    eligible = np.column_stack((np.ones(len(rows), dtype=bool), *(lengths > n for n in NODES)))
    return rows, features, lengths, eligible, corpus, extraction


def full_metrics(y, scores, threshold):
    predicted = scores >= threshold
    tp = int((predicted & y).sum())
    fp = int((predicted & ~y).sum())
    fn = int((~predicted & y).sum())
    tn = int((~predicted & ~y).sum())
    return {
        "n": len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp/(tp+fp) if tp+fp else None,
        "fnr": fn/(tp+fn) if tp+fn else None,
        "auroc": float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else None,
    }


def select_full_threshold(y, scores):
    def criterion(threshold):
        predictions = scores >= threshold
        balanced = ((predictions & y).sum()/y.sum() + (~predictions & ~y).sum()/(~y).sum()) / 2
        return balanced, -abs(threshold-.5)

    return float(max(np.arange(.05, 1, .025), key=criterion))


def pruning_metrics(y, scores, lengths, node, threshold):
    eligible = lengths > node
    stopped = eligible & (scores < threshold)
    false_pruned = int((stopped & y).sum())
    eligible_accepted = int((eligible & y).sum())
    saved = int((lengths[stopped] - node).sum())
    safe_saved = int((lengths[stopped & ~y] - node).sum())
    total = int(lengths.sum())
    return {
        "node": node, "threshold": threshold, "n_eligible": int(eligible.sum()),
        "n_pruned": int(stopped.sum()), "false_pruned": false_pruned, "eligible_accepted": eligible_accepted,
        "total_accepted": int(y.sum()), "tokens_saved": saved, "tokens_total": total,
        "token_savings_rate": saved / total, "safe_token_savings_rate": safe_saved / total,
        "false_prune_rate": false_pruned / eligible_accepted if eligible_accepted else None,
        "false_prune_rate_all_accepts": false_pruned / int(y.sum()) if y.any() else None,
    }


def render_report(data):
    ds, timing = data["dataset"], data["timing"]
    split, nt = ds["template_counts"], ds["trajectory_counts"]
    card_ids = ", ".join(map(str, timing["gpu_ids"]))
    pos = data["positives"]
    lines = [
        "# Step 3A · 轻量剪枝与自动判分 v1", "",
        f"{timing['host']} 物理 RTX 3090 **{card_ids}**。冻结特征提取 {timing['feature_sec']:.2f} 秒，"
        f"分类头拟合和评测 {timing['fit_eval_sec']:.2f} 秒，端到端墙钟 {timing['wall_sec']:.2f} 秒。", "",
        "## 数据与隔离", "",
        f"按 seed={SEED}、Family 内的 template_hash 切分。永久留出 241 个模板，过滤了 "
        f"{ds['baseline_excluded']} 条基线轨迹。永久留出与任意实验分区交集为 0，"
        "训练侧与验证交集为 0，拟合侧与校准侧交集为 0。", "",
        "| 分区 | 模板数 | 轨迹数 | 完整样本 | 256 样本 | 512 样本 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("fit", "calibration", "validation"):
        counts = data["samples"][name]
        lines.append(f"| {name} | {split[name]} | {nt[name]} | {counts['full']} | {counts['256']} | {counts['512']} |")
    lines.extend([
        "", f"训练侧合计 {split['fit']+split['calibration']} 个模板、{nt['fit']+nt['calibration']} 条轨迹。"
        f"正样本 {pos['all']['n']} 条，其中 strict {pos['all']['strict']} 条（{pos['all']['ratio']:.2%}）。"
        f"基线正样本 strict {pos['baseline']['strict']}/{pos['baseline']['n']}，"
        f"修复正样本 strict {pos['repair']['strict']}/{pos['repair']['n']}。", "",
        "使用原始基线的冻结判分标签，724 条修复作答统一用冻结版本复判。"
        "前缀标签继承完整作答的最终 accept，只有真正超过截断点的作答才提供该点样本。"
        "分类器只接收题面和作答。", "",
        "## 自动判分对齐", "",
        "冻结 Qwen3-1.7B-Base。用因果末位状态和作答状态均值训练一个带 L2 正则的二元分类头。"
        f"完整轨迹阈值 {data['full_threshold']:.3f} 由训练侧校准集最大化平衡准确率选出。", "",
        "| 验证题型 | N | 正例 | Precision | FNR | AUROC | TP / FP / FN / TN |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for family, row in data["full"].items():
        lines.append(
            f"| {family} | {row['n']} | {row['tp']+row['fn']} | {row['precision']:.2%} | {row['fnr']:.2%} | "
            f"{row['auroc']:.4f} | {row['tp']} / {row['fp']} / {row['fn']} / {row['tn']} |"
        )
    lines.extend([
        "", "## 前端剪枝收益", "",
        "每行模拟在指定节点检查一次。误剪率以实际到达该节点的 verifier 正例数为分母。"
        "Token 节省率以验证集全部作答的重分词 token 数为分母。"
        "仅失败轨迹节省一列排除误剪正例带来的节省。", "",
        "| 节点 | 阈值 | 可剪轨迹 | 剪掉 | 误剪 / 可剪正例 | 误剪率 | Token 节省 | 仅失败轨迹节省 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in data["pruning_validation"]:
        lines.append(
            f"| {row['node']} | {row['threshold']:.3f} | {row['n_eligible']} | {row['n_pruned']} | "
            f"{row['false_pruned']}/{row['eligible_accepted']} | {row['false_prune_rate']:.2%} | "
            f"{row['token_savings_rate']:.2%} | {row['safe_token_savings_rate']:.2%} |"
        )
    cal, val = (data["working_point"][key] for key in ("calibration", "validation"))
    limit_status = "达到" if val["false_prune_rate"] <= FALSE_PRUNE_LIMIT else "超过"
    lines.extend([
        "", f"在训练侧校准集采用 ≤{FALSE_PRUNE_LIMIT:.0%} 误剪点估计约束，选择节省最多的一档。"
        f"所选点是 **{val['node']} tokens / 阈值 {val['threshold']:.3f}**。"
        f"校准误剪率 {cal['false_prune_rate']:.2%}，验证误剪率 **{val['false_prune_rate']:.2%}**"
        f"（{val['false_pruned']}/{val['eligible_accepted']}），{limit_status} {FALSE_PRUNE_LIMIT:.0%} 目标线。"
        f"验证 token 节省率 **{val['token_savings_rate']:.2%}**。", "",
        "节省值来自对已生成轨迹的离线回放。独立文本接口需要一次骨干前向，实际推理耗时需在接入生成缓存后单测。"
        "验证集为三个现有题型的未见模板。", "",
    ])
    return "\n".join(lines)


def train(out):
    started = time.monotonic()
    rows, features, lengths, eligible, dataset, extraction = load_data(out)
    label = np.asarray([r["accept"] for r in rows], dtype=bool)
    roles = np.asarray([r["split"] for r in rows])
    family = np.asarray([r["family"] for r in rows])
    fit, cal, val = (roles == name for name in ("fit", "calibration", "validation"))
    fit_eligible = eligible & fit[:, None]
    rfit, _ = np.where(fit_eligible)
    weights = 1.0 / eligible.sum(axis=1)[rfit]
    xfit = features[fit_eligible].astype(np.float32)
    scaler = StandardScaler()
    xfit_scaled = scaler.fit(xfit, sample_weight=weights).transform(xfit)
    model = LogisticRegression(C=.05, solver="liblinear", max_iter=1000, random_state=SEED)
    model.fit(xfit_scaled, label[rfit], sample_weight=weights)
    flat = features[eligible].astype(np.float32)
    scores = np.full(eligible.shape, np.nan)
    scores[eligible] = model.predict_proba(scaler.transform(flat))[:, 1]
    full_threshold = select_full_threshold(label[cal], scores[cal, 0])
    grading = {"总体": full_metrics(label[val], scores[val, 0], full_threshold)}
    for key, family_name in FAMILIES.items():
        subset = val & (family == key)
        grading[family_name] = full_metrics(label[subset], scores[subset, 0], full_threshold)
    pruning_cal, pruning_val = [], []
    for j, node in enumerate(NODES, start=1):
        for threshold in PRUNE_GRID:
            pruning_cal.append(pruning_metrics(label[cal], scores[cal, j], lengths[cal], node, threshold))
            pruning_val.append(pruning_metrics(label[val], scores[val, j], lengths[val], node, threshold))
    feasible = [i for i, r in enumerate(pruning_cal)
                if r["false_prune_rate"] is not None and r["false_prune_rate"] <= FALSE_PRUNE_LIMIT]
    best = max(feasible, key=lambda i: (
        pruning_cal[i]["token_savings_rate"], -pruning_cal[i]["false_prune_rate"], -pruning_cal[i]["threshold"]
    ))
    working = {"calibration": pruning_cal[best], "validation": pruning_val[best]}
    np.savez(
        out / "pruning_head_v1.npz", mean=scaler.mean_, scale=scaler.scale_,
        weights=model.coef_[0], bias=model.intercept_[0], prune_threshold=pruning_cal[best]["threshold"],
        prune_node=pruning_cal[best]["node"], full_threshold=full_threshold,
        verifier_sha=np.asarray(VERIFIER_SHA), seed=SEED,
    )
    samples = {
        name: {str(slot): int((eligible[:, j] & (roles == name)).sum()) for j, slot in enumerate(SLOTS)}
        for name in ("fit", "calibration", "validation")
    }
    positives = {}
    for source in ("all", "baseline", "repair"):
        keep = [r for r in rows if r["accept"] and (source == "all" or r["source"] == source)]
        strict = sum(r["parse_mode"] == "strict" for r in keep)
        positives[source] = {"n": len(keep), "strict": strict, "ratio": strict / len(keep)}
    write_jsonl(out / "sample_index.jsonl", ({
        "example_id": row["example_id"], "split": row["split"], "node": slot, "accept": row["accept"],
        "parse_mode": row["parse_mode"], "output_tokens": int(lengths[i]),
    } for i, row in enumerate(rows) for j, slot in enumerate(SLOTS) if eligible[i, j]))
    write_jsonl(out / "validation_predictions.jsonl", ({
        "example_id": row["example_id"], "family": row["family"], "source": row["source"],
        "template_hash": row["template_hash"], "accept": row["accept"], "output_tokens": int(lengths[i]),
        "logged_gen_tokens": row["logged_gen_tokens"],
        "scores": {str(slot): float(scores[i, j]) for j, slot in enumerate(SLOTS) if eligible[i, j]},
    } for i, row in enumerate(rows) if val[i]))
    metrics = {
        "dataset": dataset, "samples": samples, "positives": positives,
        "full_threshold": full_threshold, "full": grading, "pruning_validation": pruning_val,
        "pruning_calibration": pruning_cal, "working_point": working,
        "timing": {"host": extraction["host"], "gpu_ids": [g["id"] for g in extraction["gpus"]],
                   "feature_sec": extraction["elapsed_sec"], "fit_eval_sec": time.monotonic()-started,
                   "wall_sec": time.time()-dataset["started_unix"]},
    }
    write_json(out / "pruning_metrics.json", metrics)
    (out / "pruning_v1_report.md").write_text(render_report(metrics), encoding="utf-8")
    print(json.dumps({"full": grading, "working_point": working, "timing": metrics["timing"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    train(args.output)


if __name__ == "__main__":
    main()
