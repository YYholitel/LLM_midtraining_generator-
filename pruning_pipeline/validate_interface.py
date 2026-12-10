"""Replay the deployed text API without changing the trained head or thresholds."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from .build_dataset import FAMILIES, OUT, index, read_jsonl, write_json, write_jsonl
from .extract_features import idle_gpus
from .fit_and_report import full_metrics, pruning_metrics, read_json
from .pruner import NODES, Pruner, encode_text


def worker(args):
    import torch

    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal() or torch.cuda.device_count() != 1:
        raise RuntimeError("Text replay worker requires one pinned physical GPU")
    actual = str(getattr(torch.cuda.get_device_properties(0), "uuid", "")).removeprefix("GPU-")
    if actual and actual != os.environ["PRUNING_GPU_UUID"].removeprefix("GPU-"):
        raise RuntimeError("Text replay CUDA UUID does not match reservation")
    rows = index(read_jsonl(args.output / "trajectories.jsonl"), "example_id")
    predictions = read_jsonl(args.output / "validation_predictions.jsonl")[args.shard::args.shards]
    pruner = Pruner(args.model, head_path=args.output / "pruning_head_v1.npz", device="cuda")
    measured = []
    for record in predictions:
        row = rows[record["example_id"]]
        _, tokens = encode_text(pruner.tokenizer, row["prompt"], row["output"])
        if len(tokens) != record["output_tokens"]:
            raise ValueError("Text replay must use the same model tokenizer")
        scores = {"full": pruner(row["prompt"], row["output"])["score"]}
        decisions = {}
        changed = []
        for node in NODES:
            if str(node) not in record["scores"]:
                continue
            prefix = pruner.tokenizer.decode(tokens[:node], skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
            if encode_text(pruner.tokenizer, row["prompt"], prefix)[1] != tokens[:node]:
                changed.append(node)
            result = pruner(row["prompt"], prefix)
            scores[str(node)] = result["score"]
            decisions[str(node)] = result["decision"]
        measured.append({**record, "api_scores": scores, "api_decisions": decisions,
                         "retokenized_prefix_nodes": changed})
        if len(measured) % 50 == 0:
            print(f"{len(measured)}/{len(predictions)}", flush=True)
    write_jsonl(args.output / f"interface_shard_{args.shard}.jsonl", measured)


def launch(args):
    import numpy as np

    started = time.monotonic()
    metrics = read_json(args.output / "pruning_metrics.json")
    original_ids = set(metrics["timing"]["gpu_ids"])
    gpus = [gpu for gpu in idle_gpus() if gpu["id"] in original_ids]
    if not 1 <= len(gpus) <= 4:
        raise RuntimeError("No eligible original RTX 3090 available for text interface replay")
    jobs = []
    for shard, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu["id"]), "PRUNING_GPU_UUID": gpu["uuid"],
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        command = [sys.executable, "-u", "-m", "pruning_pipeline.validate_interface", "worker",
                   "--output", str(args.output), "--model", str(args.model),
                   "--shard", str(shard), "--shards", str(len(gpus))]
        with (args.output / f"interface_gpu_{gpu['id']}.log").open("w", encoding="utf-8") as log:
            jobs.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
    print(f"Text API replay on {[gpu['id'] for gpu in gpus]}", flush=True)
    if any([job.wait() for job in jobs]):
        raise RuntimeError("One or more text replay workers failed")
    merged = index([r for shard in range(len(gpus))
                    for r in read_jsonl(args.output / f"interface_shard_{shard}.jsonl")], "example_id")
    initial = read_jsonl(args.output / "validation_predictions.jsonl")
    rows = [merged[r["example_id"]] for r in initial]
    y = np.asarray([r["accept"] for r in rows], dtype=bool)
    lengths = np.asarray([r["output_tokens"] for r in rows])
    fixed = metrics["working_point"]["validation"]
    slot = str(fixed["node"])
    def scores_for(key):
        return np.asarray([r["api_scores"].get(key, np.nan) for r in rows])
    at_node = scores_for(slot)
    valid = lengths > fixed["node"]
    if any(r["api_decisions"].get(slot) != ("prune" if r["api_scores"][slot] < fixed["threshold"] else "keep")
           for r in rows if slot in r["api_scores"]):
        raise ValueError("Pruner decision must agree with the frozen working point")
    api_full = {"overall": full_metrics(y, scores_for("full"), metrics["full_threshold"])}
    source_families = np.asarray([r["family"] for r in rows])
    for family, letter in FAMILIES.items():
        selected = source_families == family
        api_full[letter] = full_metrics(y[selected], scores_for("full")[selected], metrics["full_threshold"])
    api_prune = pruning_metrics(y, at_node, lengths, fixed["node"], fixed["threshold"])
    report = {
        "gpu_ids": [gpu["id"] for gpu in gpus], "n": len(rows), "elapsed_sec": time.monotonic() - started,
        "full": api_full, "working_point": api_prune,
        "node_decision_changes": int(((at_node < fixed["threshold"]) != np.asarray([
            r["scores"].get(slot, 1) < fixed["threshold"] for r in rows]))[valid].sum()),
        "node_retokenized_rows": sum(fixed["node"] in r["retokenized_prefix_nodes"] for r in rows),
    }
    write_jsonl(args.output / "interface_predictions.jsonl", rows)
    write_json(args.output / "interface_check.json", report)
    append_interface_report(args.output)
    print(report, flush=True)


def append_interface_report(output):
    path = output / "interface_check.json"
    api = read_json(path)
    corpus = read_json(output / "dataset_manifest.json")
    if "end_to_end_sec" not in api:
        api["end_to_end_sec"] = time.time() - corpus["started_unix"]
        write_json(path, api)
    point = api["working_point"]
    section = [
        "## 文本接口复核", "",
        f"用最终接口逐条重放 {api['n']} 条验证轨迹，固定模型、分类头及两个阈值。"
        f"这一步用时 {api['elapsed_sec']:.2f} 秒，包含这一步的总墙钟 {api['end_to_end_sec']:.2f} 秒。", "",
        "| 验证题型 | Precision | FNR | AUROC |",
        "|---|---:|---:|---:|",
    ]
    for label, r in api["full"].items():
        section.append(f"| {'总体' if label == 'overall' else label} | {r['precision']:.2%} | "
                       f"{r['fnr']:.2%} | {r['auroc']:.4f} |")
    section.extend([
        "",
        f"所选 {point['node']} token 工作点在纯文本接口上节省 **{point['token_savings_rate']:.2%}**，"
        f"误剪 **{point['false_prune_rate']:.2%}**（{point['false_pruned']}/{point['eligible_accepted']}）。"
        f"仅失败轨迹节省 {point['safe_token_savings_rate']:.2%}。"
        f"与批量特征回放相比，{api['node_decision_changes']} 条轨迹改变剪枝裁决，"
        f"{api['node_retokenized_rows']} 条前缀在解码重编码后 token 序列变化。", "",
    ])
    report = output / "pruning_v1_report.md"
    base_report = report.read_text(encoding="utf-8").split("## 文本接口复核", 1)[0].rstrip()
    report.write_text(base_report + "\n\n" + "\n".join(section), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "worker", "append-report"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.command == "append-report":
        append_interface_report(args.output)
    else:
        if args.model is None:
            parser.error("--model is required for replay")
        {"launch": launch, "worker": worker}[args.command](args)


if __name__ == "__main__":
    main()
