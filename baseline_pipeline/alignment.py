"""Enforce the first-round data contract before handing shards to a trainer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


MODEL = "Qwen3-1.7B-Base"
TRAIN_ARMS = ("B2", "Polya-adapted", "Ours")
SHARED = ("replay", "graph_pathfinding", "finite_automaton_execution")
COMPONENTS = (*SHARED, "math")
TOTAL = 200_000_000
REPLAY = 60_000_000


def file_sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest_files(root: Path, files: list[str]) -> str:
    if not files or len(files) != len(set(files)):
        raise ValueError("Component files must be nonempty and distinct")
    digest = hashlib.sha256()
    for name in files:
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Component file escapes the data root: {name}")
        digest.update(bytes.fromhex(file_sha(path)))
    return digest.hexdigest()


def packed_row_counts(row: dict) -> tuple[int, int, int]:
    ids, endpoints = row["input_ids"], row["cu_seqlens"]
    length, capacity = row["valid_token_len"], row["seq_len_capacity"]
    bounds, spans = row["doc_boundaries"], sorted(row["loss_mask_spans"] or [])
    if (capacity not in (4096, 8192) or not 0 < length <= capacity or length != len(ids)
            or len(endpoints) < 2 or endpoints[0] != 0 or endpoints[-1] != length
            or any(not 0 <= a < b <= length or ids[b - 1] != 151643
                   for a, b in zip(endpoints, endpoints[1:]))
            or bounds != [list(pair) for pair in zip(endpoints, endpoints[1:])]):
        raise ValueError("Invalid packed document layout or EOS")
    last = 0
    masked = 0
    shifted = len(bounds)
    for start, end in spans:
        if start < last or not any(a <= start < end < b for a, b in bounds):
            raise ValueError("Observation mask overlaps another mask or escapes its document")
        masked += end - start
        shifted -= sum(start <= start_of_doc < end for start_of_doc in endpoints[:-1])
        last = end
    return length, length - masked, length - masked - shifted


def packed_component_counts(root: Path, files: list[str]) -> tuple[int, int, int]:
    import pyarrow.parquet as pq

    required = ("input_ids", "cu_seqlens", "valid_token_len", "seq_len_capacity",
                "doc_boundaries", "loss_mask_spans")
    totals = [0, 0, 0]
    for filename in files:
        path = root / filename
        if path.suffix.lower() != ".parquet":
            raise ValueError(f"Expected packed Parquet: {filename}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=list(required)):
            for row in batch.to_pylist():
                for i, count in enumerate(packed_row_counts(row)):
                    totals[i] += count
    return tuple(totals)


def validate_arms(manifests: dict, data_root: Path) -> dict:
    """Compare byte-verified ordered component packets and three equal budgets."""
    root = data_root.resolve(strict=True)
    if set(manifests) != set(TRAIN_ARMS):
        raise ValueError("Expected exactly B2, Polya-adapted and Ours manifests")
    reference = manifests[TRAIN_ARMS[0]]
    shared_hashes = {}
    packet_counts = {}
    result = {}
    for arm in TRAIN_ARMS:
        spec = manifests[arm]
        if spec["model"] != MODEL or set(spec["components"]) != set(COMPONENTS):
            raise ValueError(f"{arm}: wrong model or component set")
        for key in ("math_pool_sha256", "training_config_sha256", "hygiene_packing_sha256"):
            if not spec[key] or spec[key] != reference[key]:
                raise ValueError(f"{arm}: {key} is not aligned")
        counts = {}
        for name, component in spec["components"].items():
            gross, effective = component["tokens"], component["loss_tokens"]
            if type(gross) is not int or type(effective) is not int or not 0 < effective <= gross:
                raise ValueError(f"{arm}/{name}: invalid effective or gross token count")
            digest = digest_files(root, component["files"])
            if digest != component["sha256"]:
                raise ValueError(f"{arm}/{name}: actual bytes disagree with the manifest")
            if digest not in packet_counts:
                packet_counts[digest] = packed_component_counts(root, component["files"])
            observed_gross, _, observed_loss = packet_counts[digest]
            if (gross, effective) != (observed_gross, observed_loss):
                raise ValueError(f"{arm}/{name}: actual packed tokens or causal loss targets differ")
            counts[name] = gross
            if name in SHARED:
                canonical = (digest, gross, effective)
                if shared_hashes.setdefault(name, canonical) != canonical:
                    raise ValueError(f"{arm}/{name}: shared bytes or token counts differ")
        if sum(counts.values()) != TOTAL or counts["replay"] != REPLAY:
            raise ValueError(f"{arm}: expected {TOTAL} total and {REPLAY} Replay tokens")
        per_problem = spec["math_trajectories_by_problem"]
        if not per_problem or any(type(n) is not int or n < 1 for n in per_problem.values()):
            raise ValueError(f"{arm}: missing or invalid math coverage")
        cost = spec["math_production_cost"]
        required = ("generated_tokens", "generation_seconds", "execution_seconds",
                    "verification_seconds", "gpu_card_hours")
        if any(type(cost[k]) not in (float, int) or not 0 <= cost[k] < float("inf") for k in required):
            raise ValueError(f"{arm}: invalid observed cost")
        trajectories = sum(per_problem.values())
        effective = spec["components"]["math"]["loss_tokens"]
        seconds = sum(cost[k] for k in required if k.endswith("_seconds"))
        result[arm] = {
            "tokens": counts,
            "loss_tokens": sum(c["loss_tokens"] for c in spec["components"].values()),
            "math_loss_tokens": effective,
            "math_distinct_problems": len(per_problem),
            "math_trajectories": trajectories,
            "math_trajectories_per_problem": per_problem,
            "math_production_cost": cost,
            "seconds_per_accepted_trajectory": seconds / trajectories,
            "seconds_per_million_effective_math_tokens": seconds * 1_000_000 / effective,
            "generation_tokens_per_million_effective_math_tokens":
                cost["generated_tokens"] * 1_000_000 / effective,
            "gpu_card_hours_per_million_effective_math_tokens":
                cost["gpu_card_hours"] * 1_000_000 / effective,
        }
    return {"aligned": True, "arms": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate_arms(json.loads(args.manifests.read_bytes()), args.data_root),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
