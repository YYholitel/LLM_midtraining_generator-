"""Run one frozen vLLM sample per task on at most four pinned idle RTX 3090s."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

CUE = "Let's"
NODE = 256
BUDGET = 2048
CONTEXT = 3072
SEED = 42
STOPS = ["\n\nProblem:", "\nProblem:", "<|endoftext|>", "<|im_end|>"]


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def idle_gpus():
    query = ["nvidia-smi", "--format=csv,noheader,nounits"]
    active = set(subprocess.check_output([*query, "--query-compute-apps=gpu_uuid"], text=True).split())
    inventory = subprocess.check_output(
        [*query, "--query-gpu=index,uuid,name,memory.used,utilization.gpu"], text=True
    )
    devices = []
    for row in csv.reader(inventory.splitlines()):
        ix, uuid, name, memory, utilization = [value.strip() for value in row]
        if "RTX 3090" in name and uuid not in active and int(memory) <= 64 and int(utilization) == 0:
            devices.append({"id": int(ix), "uuid": uuid, "name": name})
    return devices


def worker(args):
    import torch
    from vllm import LLM, SamplingParams

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.isdecimal() or torch.cuda.device_count() != 1:
        raise RuntimeError("One pinned physical card required per worker")
    actual = str(getattr(torch.cuda.get_device_properties(0), "uuid", "")).removeprefix("GPU-")
    if actual and actual != os.environ["PRUNING_GPU_UUID"].removeprefix("GPU-"):
        raise RuntimeError("CUDA UUID mismatch")
    rows = read(args.prompts)[args.shard::args.shards]
    engine = LLM(model=str(args.model), dtype="bfloat16", tensor_parallel_size=1, max_model_len=CONTEXT,
                 gpu_memory_utilization=.72, max_num_seqs=128, enforce_eager=True,
                 trust_remote_code=False, seed=SEED)
    tokenizer = engine.get_tokenizer()
    cue_ids = tokenizer.encode(CUE, add_special_tokens=False)
    packet = [(row, tokenizer.encode(row["repair_prompt"][:-len(CUE)], add_special_tokens=False) + cue_ids)
              for row in rows]
    params = SamplingParams(n=1, seed=SEED, temperature=.6, top_p=.95, stop=STOPS,
                            max_tokens=BUDGET - len(cue_ids))
    if max(len(ids) for _, ids in packet) + params.max_tokens > CONTEXT:
        raise ValueError("Generation packet exceeds context")
    with (args.output / f"generation_shard_{args.shard}.jsonl").open("w", encoding="utf-8") as stream:
        for offset in range(0, len(packet), 64):
            batch = packet[offset:offset+64]
            output = engine.generate([{"prompt_token_ids": ids} for _, ids in batch], params, use_tqdm=False)
            for (row, _), item in zip(batch, output, strict=True):
                choice, = item.outputs
                tokens = cue_ids + list(choice.token_ids)
                write_row(stream, {
                    "problem_id": row["problem_id"], "family": row["family"], "sample_index": choice.index,
                    "model": args.model.name, "repaired_output": CUE + choice.text,
                    "gen_tokens": len(tokens), "token_ids": tokens,
                    "prefix256": tokenizer.decode(tokens[:NODE], skip_special_tokens=True),
                    "stop_reason": choice.finish_reason, "stop_detail": choice.stop_reason,
                })
            stream.flush()
            print(f"GPU {visible}: {min(offset + len(batch), len(packet))}/{len(packet)}", flush=True)


def launch(args):
    if not 1 <= args.max_gpus <= 4:
        raise ValueError("Select one to four GPUs")
    rows = read(args.prompts)
    expected = [row["problem_id"] for row in rows]
    if (len(set(expected)) != len(rows) or len(rows) != 1200
            or any(set(row) != {"problem_id", "family", "repair_prompt"} or
                   not row["repair_prompt"].endswith("Solution:\n" + CUE) for row in rows)):
        raise ValueError("Unexpected prompt packet")
    gpus = idle_gpus()[:args.max_gpus]
    if not gpus:
        raise RuntimeError("No idle RTX 3090")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    jobs = []
    print(f"Sampling on physical GPUs {[g['id'] for g in gpus]}", flush=True)
    for shard, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu["id"]),
               "PRUNING_GPU_UUID": gpu["uuid"], "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1",
               "VLLM_PLUGINS": "", "PYTHONDONTWRITEBYTECODE": "1"}
        command = [sys.executable, "-u", __file__, "worker", "--prompts", str(args.prompts),
                   "--output", str(args.output), "--model", str(args.model),
                   "--shard", str(shard), "--shards", str(len(gpus))]
        with (args.output / f"generation_gpu_{gpu['id']}.log").open("w", encoding="utf-8") as log:
            jobs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env))
    exits = [job.wait() for job in jobs]
    elapsed = round(time.monotonic() - started, 2)
    manifest = {
        "host": socket.gethostname(), "rows": len(rows), "gpus": gpus, "elapsed_sec": elapsed,
        "model": args.model.name, "prompt_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "worker_exit_codes": exits, "seed": SEED, "budget": BUDGET, "context": CONTEXT,
        "temperature": .6, "top_p": .95, "samples_per_task": 1,
    }
    (args.output / "generation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if any(exits):
        raise RuntimeError(f"Generation worker failed: {exits}")
    generated = [row for i in range(len(gpus)) for row in read(args.output / f"generation_shard_{i}.jsonl")]
    indexed = {row["problem_id"]: row for row in generated}
    if len(generated) != len(rows) or indexed.keys() != set(expected):
        raise ValueError("Missing or duplicate generations")
    with (args.output / "generations.jsonl").open("w", encoding="utf-8") as stream:
        for key in expected:
            write_row(stream, indexed[key])
    print(f"Generated {len(generated)} trajectories in {elapsed:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "worker"))
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    {"launch": launch, "worker": worker}[args.command](args)


if __name__ == "__main__":
    main()
