"""CPU comparison of frozen linear and two-layer MLP math pruning heads."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from core_phase1 import holdout_hashes, output_json


CAPS = (.05, .10)
SEED = 42


def frontier(y, scores, lengths, node, cap):
    """Retrospective operating curve; equal scores are always handled together."""
    import numpy as np

    eligible = lengths > node
    positive_count = int((eligible & y).sum())
    if not positive_count:
        return None
    cutoff_budget = int(math.floor(cap * positive_count))
    selected = np.flatnonzero(eligible)
    order = selected[np.argsort(scores[selected], kind="stable")]
    fp = saved = safe = n = 0
    threshold = 0.0
    i = 0
    while i < len(order):
        ids = [order[i]]
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            ids.append(order[j])
            j += 1
        if fp + int(y[ids].sum()) > cutoff_budget:
            break
        fp += int(y[ids].sum())
        saved += int((lengths[ids] - node).sum())
        safe += int((lengths[ids][~y[ids]] - node).sum())
        n += j - i
        threshold = float(np.nextafter(scores[order[i]], np.inf))
        i = j
    total = int(lengths.sum())
    return {
        "false_prune_cap": cap, "threshold": threshold, "false_pruned": fp, "eligible_positive": positive_count,
        "false_prune_rate": fp / positive_count, "pruned": n, "saved_tokens": saved,
        "token_savings_rate": saved / total, "safe_token_savings_rate": safe / total,
    }


def evaluate_threshold(y, scores, lengths, node, threshold):
    import numpy as np

    eligible = lengths > node
    stopped = eligible & (scores < threshold)
    positives = int((eligible & y).sum())
    fp = int((stopped & y).sum())
    return {
        "threshold": threshold, "false_pruned": fp, "eligible_positive": positives,
        "false_prune_rate": fp / positives if positives else None,
        "token_savings_rate": float(np.sum(lengths[stopped] - node) / lengths.sum()),
    }


def compare(args):
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score

    sys.path.insert(0, str(args.project))
    from pruning_pipeline.fit_and_report import load_data

    now = time.monotonic()
    path = args.project/"pruning_pipeline/outputs"
    rows, x, lengths, eligible, corpus, features = load_data(path)
    rc, repaired = holdout_hashes(args.project)
    hashes = {r["template_hash"] for r in rows}
    if hashes & (rc | repaired) or tuple(features["slots"]) != ("full", 256, 512):
        raise ValueError("Unexpected feature coverage or overlap with the two permanent holdouts")
    y = np.asarray([r["accept"] for r in rows], dtype=bool)
    split = np.asarray([r["split"] for r in rows])
    fit, cal, validation = (split == role for role in ("fit", "calibration", "validation"))
    fit_ids, _ = np.where(eligible & fit[:, None])
    with np.load(path/"pruning_head_v1.npz", allow_pickle=False) as head:
        mean, scale, w, bias = (head[k] for k in ("mean", "scale", "weights", "bias"))
        old_threshold = float(head["prune_threshold"])
    valid_features = ((x[eligible].astype(np.float32)-mean)/scale).astype(np.float32)
    lin = np.full(eligible.shape, np.nan, dtype=np.float64)
    lin[eligible] = 1 / (1 + np.exp(-np.clip(valid_features @ w + bias.item(), -60, 60)))
    xfit = torch.from_numpy(((x[eligible & fit[:, None]].astype(np.float32)-mean)/scale).astype(np.float32))
    target = torch.from_numpy(y[fit_ids].astype(np.float32))
    weights = torch.from_numpy((1/eligible.sum(axis=1)[fit_ids]).astype(np.float32))
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    mlp = torch.nn.Sequential(torch.nn.Linear(x.shape[-1], 24), torch.nn.ReLU(), torch.nn.Linear(24, 1))
    optimizer = torch.optim.Adam(mlp.parameters(), lr=.001)
    epochs, alpha = 28, .001
    for _ in range(epochs):
        for indices in torch.randperm(len(target)).split(256):
            logits = mlp(xfit[indices]).squeeze(1)
            loss_rows = torch.nn.functional.binary_cross_entropy_with_logits(logits, target[indices], reduction="none")
            l2 = sum(layer.weight.square().sum() for layer in mlp if isinstance(layer, torch.nn.Linear))
            loss = (loss_rows * weights[indices]).sum()/weights[indices].sum() + .5*alpha*l2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    nonlinear = np.full(eligible.shape, np.nan, dtype=np.float64)
    with torch.inference_mode():
        nonlinear[eligible] = torch.sigmoid(mlp(torch.from_numpy(valid_features))).squeeze(1).numpy()
    results = []
    for j, node in enumerate((256, 512), start=1):
        for name, scores in (("linear", lin), ("mlp_24", nonlinear)):
            visible = validation & eligible[:, j]
            auc = float(roc_auc_score(y[visible], scores[visible, j]))
            entry = {"node": node, "head": name, "validation_auc": auc, "eligible": int(visible.sum()),
                     "positive": int((visible & y).sum())}
            entry["retrospective_validation"] = [
                frontier(y[validation], scores[validation, j], lengths[validation], node, cap) for cap in CAPS
            ]
            calibration = [frontier(y[cal], scores[cal, j], lengths[cal], node, cap) for cap in CAPS]
            entry["calibration_fixed_validation"] = [
                evaluate_threshold(y[validation], scores[validation, j], lengths[validation], node, c["threshold"])
                for c in calibration
            ]
            results.append(entry)
    lv, yv = lengths[validation], y[validation]
    ceilings = [{
        "node": node, "eligible": int((lv > node).sum()),
        "eligible_positive": int(((lv > node)&yv).sum()),
        "oracle_safe_savings_ceiling": float(np.maximum(lv[~yv]-node, 0).sum()/lv.sum()),
    } for node in (256, 512, 768)]
    original = evaluate_threshold(yv, lin[validation, 1], lv, 256, old_threshold)
    data = {
        "results": results, "validation_trajectories": int(validation.sum()), "feature_slots": features["slots"],
        "original_cached_linear_working_point": original, "oracle_ceilings": ceilings,
        "node_768_status": "unavailable_no_cached_hidden_state",
        "mlp": {"hidden_width": 24, "epochs": epochs, "l2_alpha": alpha, "seed": SEED},
        "holdout_overlap": {"reasoning_core": 0, "repaired": 0},
        "elapsed_sec": round(time.monotonic()-now, 2),
    }
    output_json(args.output/"math_head_results.json", data)
    for r in results:
        vals = " ".join(f"{k['token_savings_rate']:.2%} (FPR {k['false_prune_rate']:.2%})"
                        for k in r["retrospective_validation"])
        print(f"{r['node']} {r['head']} AUC={r['validation_auc']:.4f}: {vals}", flush=True)
    print("768 prefix features absent from cache; reported only label-based ceilings.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args)


if __name__ == "__main__":
    main()
