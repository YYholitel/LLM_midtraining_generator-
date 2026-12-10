"""Extract the frozen backbone's full and 256-token text-interface features."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .build_dataset import index, read_jsonl, sha, write_json
from .extract_features import batches, idle_gpus
from .pruner import encode_text, load_backbone, pool_batch

NODE = 256


def worker(args):
    import numpy as np
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.isdecimal() or torch.cuda.device_count() != 1:
        raise RuntimeError("One pinned physical GPU required")
    actual = str(getattr(torch.cuda.get_device_properties(0), "uuid", "")).removeprefix("GPU-")
    if actual and actual != os.environ["PRUNING_GPU_UUID"].removeprefix("GPU-"):
        raise RuntimeError("CUDA UUID mismatch")
    tasks = read_jsonl(args.root / "tasks.jsonl")[args.shard::args.shards]
    generations = index(read_jsonl(args.root / "generation/generations.jsonl"))
    tokenizer, model = load_backbone(args.model, "cuda")
    encodings, locations, retokenized = [], [], []
    for i, task in enumerate(tasks):
        raw = generations[task["task_id"]]
        length = raw["gen_tokens"]
        if length != len(raw["token_ids"]):
            raise ValueError(f"Invalid token count for {task['task_id']}")
        encodings.append(encode_text(tokenizer, task["prompt"], raw["repaired_output"]))
        locations.append((i, 0))
        mismatched = False
        if length > NODE:
            prefix = encode_text(tokenizer, task["prompt"], raw["prefix256"])
            mismatched = prefix[1] != raw["token_ids"][:NODE]
            encodings.append(prefix)
            locations.append((i, 1))
        retokenized.append(mismatched)
    features = np.full((len(tasks), 2, model.config.hidden_size * 2), np.nan, dtype=np.float16)
    done = 0
    for ids in batches(encodings, 8192):
        vectors = pool_batch(model, tokenizer, [encodings[i] for i in ids], slots=("full",))[:, 0]
        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite frozen features")
        for i, vector in zip(ids, vectors, strict=True):
            row, col = locations[i]
            features[row, col] = vector.astype(np.float16)
        done += len(ids)
        if done % 160 < len(ids) or done == len(encodings):
            print(f"GPU {visible}: {done}/{len(encodings)} full and prefix features", flush=True)
    temporary = args.root / f"multidomain_features_{args.shard}.tmp.npz"
    np.savez(temporary, example_ids=np.asarray([r["task_id"] for r in tasks]), features=features,
             prefix_retokenized=np.asarray(retokenized))
    temporary.replace(args.root / f"multidomain_features_{args.shard}.npz")


def launch(args):
    started = time.monotonic()
    generated = json.loads((args.root / "generation/generation_manifest.json").read_text(encoding="utf-8"))
    if any(generated["worker_exit_codes"]):
        raise ValueError("Incomplete generations")
    allowed = {device["id"] for device in generated["gpus"]}
    gpus = [gpu for gpu in idle_gpus() if gpu["id"] in allowed]
    if not 1 <= len(gpus) <= 4:
        raise RuntimeError("No idle GPU from original generation assignment")
    if (args.root / "multidomain_feature_manifest.json").exists():
        raise FileExistsError("A feature run already owns this output")
    jobs = []
    print(f"Extracting on physical GPUs {[g['id'] for g in gpus]}", flush=True)
    for i, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu["id"]),
               "PRUNING_GPU_UUID": gpu["uuid"], "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1"}
        cmd = [sys.executable, "-u", "-m", "pruning_pipeline.multidomain_features", "worker",
               "--root", str(args.root), "--model", str(args.model), "--shard", str(i), "--shards", str(len(gpus))]
        with (args.root / f"multidomain_features_gpu_{gpu['id']}.log").open("w", encoding="utf-8") as log:
            jobs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    exits = [job.wait() for job in jobs]
    write_json(args.root / "multidomain_feature_manifest.json", {
        "gpus": gpus, "worker_exit_codes": exits, "slots": ["full", NODE],
        "elapsed_sec": time.monotonic()-started, "tasks_sha256": sha(args.root / "tasks.jsonl"),
        "generation_sha256": sha(args.root / "generation/generations.jsonl"),
    })
    if any(exits):
        raise RuntimeError(f"Frozen feature extraction failed: {exits}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "worker"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    {"launch": launch, "worker": worker}[args.command](args)


if __name__ == "__main__":
    main()
