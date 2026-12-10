"""Read full and causal-prefix Qwen features on at most four idle RTX 3090s."""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from .build_dataset import OUT, read_jsonl, sha, write_json
from .pruner import SLOTS, encode_text, load_backbone, pool_batch


def idle_gpus():
    smi = ["nvidia-smi", "--format=csv,noheader,nounits"]
    active = set(subprocess.check_output([*smi, "--query-compute-apps=gpu_uuid"], text=True).split())
    inventory = subprocess.check_output(
        [*smi, "--query-gpu=index,uuid,name,memory.used,utilization.gpu"], text=True
    )
    gpus = []
    for record in csv.reader(inventory.splitlines()):
        index, uuid, name, used, utilization = [value.strip() for value in record]
        if "RTX 3090" in name and uuid not in active and int(used) <= 64 and int(utilization) == 0:
            gpus.append({"id": int(index), "uuid": uuid, "name": name})
    return gpus


def batches(encodings, token_budget):
    ordered = sorted(range(len(encodings)), key=lambda i: -sum(map(len, encodings[i])))
    offset = 0
    while offset < len(ordered):
        width = sum(map(len, encodings[ordered[offset]]))
        if width > token_budget:
            raise ValueError(f"Single example has {width} tokens, above batch token budget {token_budget}")
        count = min(32, token_budget // width)
        yield ordered[offset:offset + count]
        offset += count


def worker(args):
    import numpy as np
    import torch

    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal() or torch.cuda.device_count() != 1:
        raise RuntimeError("Worker requires exactly one pinned physical GPU")
    actual_uuid = str(getattr(torch.cuda.get_device_properties(0), "uuid", "")).removeprefix("GPU-")
    expected_uuid = os.environ["PRUNING_GPU_UUID"].removeprefix("GPU-")
    if actual_uuid and actual_uuid != expected_uuid:
        raise RuntimeError("CUDA UUID differs from the pinned RTX 3090")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    data = read_jsonl(args.output / "trajectories.jsonl")[args.shard::args.shards]
    tokenizer, model = load_backbone(args.model, "cuda")
    encoded = [encode_text(tokenizer, row["prompt"], row["output"]) for row in data]
    lengths = np.array([len(text) for _, text in encoded], dtype=np.int32)
    features = np.empty((len(data), len(SLOTS), model.config.hidden_size * 2), dtype=np.float16)
    count = 0
    for ids in batches(encoded, args.batch_tokens):
        pooled = pool_batch(model, tokenizer, [encoded[i] for i in ids])
        if not np.isfinite(pooled).all():
            raise RuntimeError("Non-finite frozen model features")
        features[ids] = pooled.astype(np.float16)
        count += len(ids)
        if count % 125 < len(ids) or count == len(encoded):
            print(f"GPU {os.environ['CUDA_VISIBLE_DEVICES']}: {count}/{len(encoded)} trajectories", flush=True)
    temporary = args.output / f"features_{args.shard}.tmp.npz"
    np.savez(temporary, example_ids=np.asarray([r["example_id"] for r in data]), features=features, lengths=lengths)
    temporary.replace(args.output / f"features_{args.shard}.npz")


def launch(args):
    if not 1 <= args.max_gpus <= 4:
        raise ValueError("Select 1–4 physical GPUs")
    dataset = args.output / "trajectories.jsonl"
    prepared = json.loads((args.output / "dataset_manifest.json").read_text(encoding="utf-8"))
    if sha(dataset) != prepared["trajectory_sha256"] or prepared["permanent_intersection"] != 0:
        raise ValueError("Unexpected feature dataset or holdout leakage")
    gpus = idle_gpus()[-args.max_gpus:]
    if not gpus:
        raise RuntimeError("No idle RTX 3090 available")
    if (args.output / "feature_manifest.json").exists():
        raise FileExistsError("A feature run already owns this output directory")
    started = time.monotonic()
    manifest = {"host": socket.gethostname(), "gpus": gpus, "trajectory_sha256": sha(dataset),
                "model": str(args.model), "slots": SLOTS, "batch_tokens": args.batch_tokens}
    write_json(args.output / "feature_manifest.json", manifest)
    print(f"Extracting on physical GPUs {[gpu['id'] for gpu in gpus]}", flush=True)
    jobs = []
    for shard, gpu in enumerate(gpus):
        env = {
            **os.environ, "CUDA_VISIBLE_DEVICES": str(gpu["id"]), "PRUNING_GPU_UUID": gpu["uuid"],
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
        }
        cmd = [
            sys.executable, "-u", "-m", "pruning_pipeline.extract_features", "worker", "--output", str(args.output),
            "--model", str(args.model), "--shard", str(shard), "--shards", str(len(gpus)),
            "--batch-tokens", str(args.batch_tokens),
        ]
        with (args.output / f"features_gpu_{gpu['id']}.log").open("w", encoding="utf-8") as log:
            jobs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    manifest["worker_exit_codes"] = [job.wait() for job in jobs]
    manifest["elapsed_sec"] = round(time.monotonic() - started, 2)
    write_json(args.output / "feature_manifest.json", manifest)
    if any(manifest["worker_exit_codes"]):
        raise RuntimeError(f"Feature worker failed: {manifest['worker_exit_codes']}")
    print(f"Frozen feature extraction complete in {manifest['elapsed_sec']} seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "worker"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    args = parser.parse_args()
    {"launch": launch, "worker": worker}[args.command](args)


if __name__ == "__main__":
    main()
