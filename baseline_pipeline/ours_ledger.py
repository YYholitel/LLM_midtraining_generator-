"""Derive Ours coverage and production cost from shards and provenance receipts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from .alignment import MODEL, REPLAY, TOTAL, digest_files, packed_row_counts, validate_arms
from .choice_eval import QUESTION


PHASES = ("generation", "execution", "verification")
ORIGINS = {"model_initiated", "prompt_guided", "env_triggered"}
CHUNK = re.compile(r"(.+)#chunk[0-9]+$")


def _rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def index_lineage(rows):
    index = {}
    for row in rows:
        doc = row["doc_id"]
        if not doc or doc in index or row["domain"] != "math":
            raise ValueError(f"Invalid or duplicate math provenance doc_id: {doc}")
        meta = row["meta"]
        if (row.get("step_origin") not in ORIGINS or not meta.get("problem_id")
                or not meta.get("steps") or meta.get("verdict", {}).get("accept") != 1):
            raise ValueError(f"{doc}: missing explicit, accepted Ours provenance")
        for event in meta["steps"]:
            origin = event.get("step_origin")
            if origin not in ORIGINS:
                raise ValueError(f"{doc}: step origin is missing or unknown")
            if origin == "model_initiated" and (
                event.get("actor") != "model" or not event.get("request_id")
                or event.get("guidance", "") != "" or "guidance" not in event
            ):
                raise ValueError(f"{doc}: autonomous step needs a captured unhinted request")
        index[doc] = (meta["problem_id"], meta.get("trajectory_id") or doc)
    return index


def receipt_totals(receipts):
    seen, observed = set(), set()
    seconds = {k: 0.0 for k in PHASES}
    cpu_seconds = card_seconds = 0.0
    input_tokens = output_tokens = 0
    for row in receipts:
        key, phase = row["receipt_id"], row["phase"]
        device, wall = row["device"], row["wall_seconds"]
        cards = row.get("gpu_cards", 0)
        tin, tout = row.get("input_tokens", 0), row.get("output_tokens", 0)
        if (not key or key in seen or phase not in PHASES or device not in {"cpu", "gpu"}
                or type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0
                or type(cards) is not int or (cards != 0 if device == "cpu" else cards < 1)
                or any(type(n) is not int or n < 0 for n in (tin, tout))
                or (phase != "generation" and (tin or tout))
                or (phase == "generation" and ("input_tokens" not in row or "output_tokens" not in row))):
            raise ValueError(f"Invalid or duplicate production receipt: {key}")
        seen.add(key)
        observed.add(phase)
        seconds[phase] += wall
        input_tokens += tin
        output_tokens += tout
        if device == "cpu":
            cpu_seconds += wall
        card_seconds += wall * cards
    missing = sorted(set(PHASES) - observed)
    if missing:
        raise ValueError(f"Missing phase measurements: {', '.join(missing)}")
    return {
        **{f"{phase}_seconds": seconds[phase] for phase in PHASES},
        "generated_tokens": output_tokens, "prompt_tokens": input_tokens,
        "cpu_wall_seconds": cpu_seconds, "gpu_card_hours": card_seconds / 3600,
        "receipt_count": len(seen), "summed_phase_wall_seconds": sum(seconds.values()),
    }


def measure(data_root: Path, math_shards: list[str], lineage, receipts) -> dict:
    import pyarrow.parquet as pq

    root = data_root.resolve(strict=True)
    digest = digest_files(root, math_shards)
    index = index_lineage(lineage)
    gross = after_env = effective = 0
    retained = set()
    for filename in math_shards:
        for batch in pq.ParquetFile(root / filename).iter_batches(batch_size=32, columns=[
            "input_ids", "cu_seqlens", "valid_token_len", "seq_len_capacity",
            "doc_boundaries", "loss_mask_spans", "doc_ids",
        ]):
            for row in batch.to_pylist():
                totals = packed_row_counts(row)
                gross += totals[0]
                after_env += totals[1]
                effective += totals[2]
                if len(row["doc_ids"]) != len(row["doc_boundaries"]):
                    raise ValueError("Packed doc_ids are not aligned with document boundaries")
                for doc in row["doc_ids"]:
                    chunk = CHUNK.fullmatch(doc)
                    origin_doc = doc if doc in index or chunk is None else chunk[1]
                    if origin_doc not in index:
                        raise ValueError(f"No explicit Ours provenance for packed document {doc}")
                    retained.add(index[origin_doc])
    if not retained or effective <= 0:
        raise ValueError("No retained math trajectories or effective loss tokens")

    per_problem = dict(sorted(Counter(problem for problem, _ in retained).items()))
    cost = receipt_totals(receipts)
    return {
        "math_component_sha256": digest,
        "math_distinct_problems": len(per_problem),
        "math_trajectories": len(retained),
        "math_trajectories_by_problem": per_problem,
        "math_packed_tokens": gross,
        "env_masked_tokens": gross - after_env,
        "tokens_after_env_mask": after_env,
        "causal_loss_targets": effective,
        "math_production_cost": cost,
        "seconds_per_effective_token": cost["summed_phase_wall_seconds"] / effective,
        "seconds_per_million_effective_tokens": cost["summed_phase_wall_seconds"] * 1_000_000 / effective,
        "gpu_card_hours_per_million_effective_tokens": cost["gpu_card_hours"] * 1_000_000 / effective,
        "generation_input_output_tokens_per_million_effective_tokens":
            (cost["prompt_tokens"] + cost["generated_tokens"]) * 1_000_000 / effective,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifests", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--lineage", type=Path, required=True)
    ap.add_argument("--cost-receipts", type=Path, required=True)
    args = ap.parse_args()
    profile = json.loads(Path(__file__).with_name("ours_protocol_v1.json").read_bytes())
    if (profile["status"] != "frozen" or profile["model"] != MODEL
            or profile["total_tokens"] != TOTAL or profile["shared_replay_tokens"] != REPLAY
            or profile["unguided_instruction"] != QUESTION or set(profile["step_origins"]) != ORIGINS):
        raise ValueError("Frozen Ours profile no longer matches the implementation")
    manifests = json.loads(args.manifests.read_bytes())
    ours = manifests["Ours"]
    ledger = measure(args.data_root, ours["components"]["math"]["files"],
                     _rows(args.lineage), _rows(args.cost_receipts))
    ours["math_trajectories_by_problem"] = ledger["math_trajectories_by_problem"]
    ours["math_production_cost"] = ledger["math_production_cost"]
    print(json.dumps({"alignment": validate_arms(manifests, args.data_root), "ours_math": ledger},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
