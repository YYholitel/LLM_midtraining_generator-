"""Run unlabeled cue selection from a prompt-only file, or freeze its measured winner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import yaml

from configs.loader import CUE_CANDIDATES, STRUCTURED_CUE, load_exp_config
from eval_pipeline.select_cue_labelfree import generate, open_engine, score
from menv_v2.schemas import read_jsonl, write_jsonl


FAMILY_TYPES = {
    "transcendental_sub_integral": "integral",
    "domain_constrained_eq": "set",
    "parametric_simplification": "expr",
}
PROMPT_KEYS = {"problem_id", "family", "prompt", "answer_type"}


def prepare_prompts(dataset_path: Path, prompt_path: Path) -> None:
    """Export the inference inputs and infer answer types from family names alone."""
    prompts = [
        {"problem_id": row["problem_id"], "family": row["family"], "prompt": row["prompt"],
         "answer_type": FAMILY_TYPES[row["family"]]}
        for row in read_jsonl(dataset_path)
    ]
    load_prompt_rows(prompts)
    write_jsonl(prompts, prompt_path)


def load_prompt_rows(rows):
    families = defaultdict(list)
    seen = set()
    for row in rows:
        if set(row) != PROMPT_KEYS or FAMILY_TYPES.get(row["family"]) != row["answer_type"]:
            raise ValueError("Cue selection requires a prompt-only file with family-derived answer types")
        if row["problem_id"] in seen:
            raise ValueError(f"Duplicate problem ID: {row['problem_id']}")
        seen.add(row["problem_id"])
        families[row["family"]].append(row)
    if set(families) != FAMILY_TYPES.keys() or any(len(rows) != 1000 for rows in families.values()):
        raise ValueError("Expected 1000 prompt rows from each of Families A, B and C")
    return families


def select(model_path: Path, prompt_path: Path, output_dir: Path, config_path: Path) -> None:
    config = load_exp_config(config_path)
    if config.get("prefix_cue_frozen", {}).get("frozen"):
        raise ValueError("The cue is already frozen in this config")
    start = time.perf_counter()
    families = load_prompt_rows(read_jsonl(prompt_path))
    rng = random.Random(config["eval_protocol"]["seed"])
    selected = [row for name in FAMILY_TYPES for row in rng.sample(families[name], 10)]
    types = {row["problem_id"]: row["answer_type"] for row in selected}
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = open_engine(model_path)
    results = {}
    for index, cue in enumerate(CUE_CANDIDATES):
        print(f"Calibrating {cue!r} on 30 prompts x 8 samples", flush=True)
        samples = list(generate(engine, selected, cue, 1024, repeats=8))
        groups = defaultdict(list)
        for sample in samples:
            groups[sample["problem_id"]].append(sample)
        per_problem = {pid: score(rows, types[pid]) for pid, rows in groups.items()}
        if len(per_problem) != 30 or any(len(g) != 8 for g in groups.values()):
            raise ValueError("Calibration must have 30 paired questions and eight samples per question")
        results[cue] = {
            "agreement": sum(item["agreement"] for item in per_problem.values()) / 30,
            "valid_samples": sum(item["valid"] for item in per_problem.values()),
            "prefill_tokens": samples[0]["cue_tokens"], "per_problem": per_problem,
        }
        write_jsonl(samples, output_dir / f"cue_calibration_{index}.jsonl")
        print(f"{cue!r}: Agreement={results[cue]['agreement']:.6f}", flush=True)
    best = max(CUE_CANDIDATES, key=lambda cue: results[cue]["agreement"])
    report = {
        "auto_best_cue": best, "scores": results, "calibration_ids": list(types),
        "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
        "agreement_definition": "Mean fraction of equal unordered pairs out of 28 per problem; invalid samples never agree",
        "tie_break": "candidate order", "gpu_ids": os.environ["CUDA_VISIBLE_DEVICES"],
        "samples_per_problem": 8, "budget": 1024, "seed": 42, "temperature": 0.6, "top_p": 0.95,
        "elapsed_sec": round(time.perf_counter() - start, 2),
    }
    path = output_dir / "cue_selection.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    print(f"Selected cue {best!r}", flush=True)


def freeze(config_path: Path, report_path: Path) -> None:
    cfg = load_exp_config(config_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    scores = report["scores"]
    if (set(scores) != set(CUE_CANDIDATES) or len(set(report["calibration_ids"])) != 30
        or report["samples_per_problem"] != 8 or report["budget"] != 1024
        or any(not 0 <= scores[cue]["agreement"] <= 1 for cue in CUE_CANDIDATES)):
        raise ValueError("Incomplete cue calibration report")
    best = max(CUE_CANDIDATES, key=lambda cue: scores[cue]["agreement"])
    if report["auto_best_cue"] != best:
        raise ValueError("The calibration winner does not match measured agreement")
    lock = {"frozen": True, "auto_best_cue": best, "structured_cue": STRUCTURED_CUE}
    if "prefix_cue_frozen" in cfg:
        if cfg["prefix_cue_frozen"] != lock:
            raise ValueError("Refusing to replace the existing cue freeze")
        return
    content = config_path.read_text(encoding="utf-8").rstrip()
    temp = config_path.with_suffix(".tmp")
    temp.write_text(content + "\n\n" + yaml.safe_dump({"prefix_cue_frozen": lock}, sort_keys=False), encoding="utf-8")
    load_exp_config(temp, require_frozen_cue=True)
    temp.replace(config_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("dataset_path", type=Path)
    prep.add_argument("prompt_path", type=Path)
    run = commands.add_parser("select")
    run.add_argument("--model-path", type=Path, required=True)
    run.add_argument("--prompt-path", type=Path, required=True)
    run.add_argument("--config-path", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    lock = commands.add_parser("freeze")
    lock.add_argument("config_path", type=Path)
    lock.add_argument("report_path", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_prompts(args.dataset_path, args.prompt_path)
    elif args.command == "select":
        select(args.model_path, args.prompt_path, args.output_dir, args.config_path)
    else:
        freeze(args.config_path, args.report_path)


if __name__ == "__main__":
    main()
