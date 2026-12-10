"""Build template-disjoint trajectory data and reverify repaired labels on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
UPSTREAM = HERE.parent / "eval_pipeline" / "outputs"
SEED = 42
FAMILIES = {
    "transcendental_sub_integral": "A",
    "domain_constrained_eq": "B",
    "parametric_simplification": "C",
}
VERIFIER_SHA = "84f71e41d96709bea41ccd21d9bcedfd075a1e435e8a19abb4999c8f7d648e5e"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(rows, key="problem_id"):
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return indexed


def group_partitions(rows):
    owners = {}
    family_hashes = defaultdict(set)
    for row in rows:
        key, family = row["template_hash"], row["family"]
        if owners.setdefault(key, family) != family:
            raise ValueError("One template belongs to multiple families")
        family_hashes[family].add(key)
    rng = random.Random(SEED)
    partition = {}
    for family in FAMILIES:
        hashes = sorted(family_hashes[family])
        rng.shuffle(hashes)
        n_val = round(len(hashes) * 0.2)
        development = hashes[n_val:]
        n_calibration = round(len(development) * 0.15)
        for name, items in (
            ("validation", hashes[:n_val]),
            ("calibration", development[:n_calibration]),
            ("fit", development[n_calibration:]),
        ):
            partition.update(dict.fromkeys(items, name))
    return partition


def prepare(upstream=UPSTREAM, output=OUT):
    started = time.time()
    files = {
        "baseline": upstream / "real_3000" / "B0_auto_cue_verified.jsonl",
        "canonical": upstream / "generated_3000_problems_seed2026.jsonl",
        "repair": upstream / "repaired_train_candidates.jsonl",
        "stop_metadata": upstream / "repair_funnel_v2" / "full_funnel_verified.jsonl",
        "permanent": upstream / "reusable_repaired_eval_set.jsonl",
    }
    canonical = index(read_jsonl(files["canonical"]))
    baseline = index(read_jsonl(files["baseline"]))
    repairs = index(read_jsonl(files["repair"]))
    repaired_meta = index(read_jsonl(files["stop_metadata"]))
    # The permanent holdout is read solely to construct an exclusion set.
    excluded = {row["template_hash"] for row in read_jsonl(files["permanent"])}
    if len(excluded) != 241 or len(baseline) != 3000 or len(repairs) != 724 or baseline.keys() != canonical.keys():
        raise ValueError("Unexpected sizes or identities of frozen upstream assets")
    rows = []
    for pid, row in baseline.items():
        spec = canonical[pid]
        if spec["template_hash"] in excluded:
            continue
        score = row["verification_record"]
        if (score["verifier_version"] != "verifier_v1.0" or row["family"] != spec["family"]
                or type(score["accept"]) is not bool or row["arm"] != "B0_auto_cue"):
            raise ValueError(f"Invalid baseline provenance: {pid}")
        rows.append({
            "example_id": f"{pid}:baseline", "problem_id": pid, "template_hash": spec["template_hash"],
            "family": row["family"], "prompt": spec["prompt"], "output": row["raw_output"],
            "source": "baseline", "accept": score["accept"], "parse_mode": score["parse_mode"],
            "logged_gen_tokens": row["gen_tokens"],
        })
    label_packet = []
    for pid, row in repairs.items():
        spec, metadata = canonical[pid], repaired_meta[pid]
        if (row["template_hash"] != spec["template_hash"] or row["family"] != spec["family"]
                or row["repaired_output"] != metadata["repaired_output"]
                or row["repaired_accept"] is not True or metadata["accept"] is not True
                or row["repaired_model"] != metadata["model"]
                or row["gen_tokens"] != metadata["gen_tokens"]):
            raise ValueError(f"Invalid repair provenance: {pid}")
        if spec["template_hash"] in excluded:
            continue
        example = {
            "example_id": f"{pid}:repair", "problem_id": pid, "template_hash": spec["template_hash"],
            "family": row["family"], "prompt": spec["prompt"], "output": row["repaired_output"],
            "source": "repair", "accept": True, "parse_mode": None, "logged_gen_tokens": row["gen_tokens"],
        }
        rows.append(example)
        label_packet.append({
            "example_id": example["example_id"], "problem": spec, "output": example["output"],
            "model": row["repaired_model"], "gen_tokens": row["gen_tokens"], "stop_reason": metadata["stop_reason"],
        })
    partition = group_partitions(rows)
    for row in rows:
        row["split"] = partition[row["template_hash"]]
    partitions = {
        name: {r["template_hash"] for r in rows if r["split"] == name}
        for name in ("fit", "calibration", "validation")
    }
    train = partitions["fit"] | partitions["calibration"]
    test = partitions["validation"]
    if train & test or partitions["fit"] & partitions["calibration"] or (train | test) & excluded:
        raise ValueError("Template leakage into fit, calibration, or validation")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "trajectories.jsonl", rows)
    write_jsonl(output / "repair_label_packet.jsonl", label_packet)
    manifest = {
        "seed": SEED, "started_unix": started, "permanent_holdout_templates": len(excluded),
        "permanent_intersection": len((train | test) & excluded), "fit_validation_intersection": len(train & test),
        "fit_calibration_intersection": len(partitions["fit"] & partitions["calibration"]),
        "template_counts": {name: len(bag) for name, bag in partitions.items()},
        "trajectory_counts": dict(Counter(r["split"] for r in rows)),
        "sources": dict(Counter(r["source"] for r in rows)), "baseline_excluded": len(baseline) - sum(
            r["source"] == "baseline" for r in rows),
        "source_sha256": {name: sha(path) for name, path in files.items()},
        "trajectory_sha256": sha(output / "trajectories.jsonl"),
        "repair_label_packet_sha256": sha(output / "repair_label_packet.jsonl"),
    }
    write_json(output / "dataset_manifest.json", manifest)
    print(f"Built {len(rows)} trajectories and {len(partition)} templates; permanent holdout intersection=0")


def reverify(row):
    from menv_v2.schemas import ProblemSpec
    from menv_v2.verifier import MathVerifier

    score = MathVerifier().verify(
        ProblemSpec.from_dict(row["problem"]), row["output"], model_ckpt=row["model"], seed=SEED,
        max_tokens=2048, gen_tokens=row["gen_tokens"], stop_reason=row["stop_reason"],
    )
    return {"example_id": row["example_id"], "accept": score.accept, "parse_mode": score.parse_mode,
            "verifier_version": score.verifier_version}


def score_repair_labels(output=OUT, workers=8):
    from menv_v2 import verifier

    if sha(Path(verifier.__file__)) != VERIFIER_SHA:
        raise ValueError("Reverification requires the frozen verifier_v1.0 source")
    rows = read_jsonl(output / "repair_label_packet.jsonl")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(reverify, rows, chunksize=8))
    index(results, "example_id")
    disagreements = [r for r in results if r["accept"] is not True]
    write_jsonl(output / "repair_labels.jsonl", results)
    if disagreements:
        raise ValueError(f"{len(disagreements)} archived repaired accepts failed frozen reverification")
    print(f"Reverified {len(results)} repaired positives on CPU")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "reverify"])
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(output=args.output)
    else:
        score_repair_labels(args.output, args.workers)


if __name__ == "__main__":
    main()
