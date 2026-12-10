"""Prepare and label the independent Step 3A multidomain evaluation."""

from __future__ import annotations

import argparse
import hashlib
import os
from collections import Counter
from pathlib import Path

from .extractors import natural_automaton_end
from .step3a_phase1 import core_phase1 as phase

GRAPH, NFA = phase.GRAPH, phase.NFA
DOMAINS = (GRAPH, NFA)
SEEDS = {GRAPH: 2026120101, NFA: 2026120201}
DIFFICULTY = .10
PARSED = {"OK", "WRONG_ANSWER"}


def verify(source, task, text, original=None):
    seen = phase.verify_compatible(source, task, text, original)
    if task["domain"] != NFA or seen["error_tag"] != "UNPARSEABLE_FINAL":
        return seen
    value = natural_automaton_end(text, task["prompt"])
    if value is None:
        return seen
    judged = source.verify_ground_truth(task, f"Answer: {value}")
    if judged["error_tag"] not in PARSED:
        raise ValueError(f"Canonical automaton answer failed native parsing for {task['task_id']}")
    return {**judged, "parse_mode": "automaton_natural_end", "normalized_answer": value}


def load_sources(project, out):
    local_cache = out / "tiktoken_cache"
    local_cache.mkdir(exist_ok=True)
    # The upstream adapter points to an existing tiktoken cache during import.
    # Subsequent lookups use a writable directory inside pruning_pipeline.
    for cached in (project / "sources/.cache/tiktoken").glob("*"):
        if cached.is_file() and not (local_cache / cached.name).exists():
            (local_cache / cached.name).write_bytes(cached.read_bytes())
    os.environ["TIKTOKEN_CACHE_DIR"] = str(local_cache)
    result = phase.sources(project)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(local_cache)
    return result


def split_key(task):
    return hashlib.sha256(f"42:{task['template_hash']}".encode()).digest()


def check_splits(tasks, project):
    rc, math = phase.holdout_hashes(project)
    hashes = [row["template_hash"] for row in tasks]
    assert len(tasks) == len(set(hashes)) == 1200, "Expected 1200 unique templates"
    assert not (set(hashes) & (rc | math)), "Permanent holdout overlap"
    for domain in DOMAINS:
        fit = {r["template_hash"] for r in tasks if r["domain"] == domain and r["split"] == "fit"}
        val = {r["template_hash"] for r in tasks if r["domain"] == domain and r["split"] == "validation"}
        assert len(fit) == 400 and len(val) == 200 and not fit & val, f"Invalid split for {domain}"
    return {"rc_holdout_overlap": 0, "math_holdout_overlap": 0, "fit_val_overlap": 0}


def prepare(project, out):
    source_map = load_sources(project, out)
    old = project / "pruning_pipeline/outputs/step3a_phase1/edge_tasks.jsonl"
    rc, math = phase.holdout_hashes(project)
    reserved = rc | math | {r["template_hash"] for r in phase.read(project / "sources/outputs/opening_core_tasks.jsonl")}
    reserved.update(r["template_hash"] for r in phase.read(old))
    tasks = []
    for domain, source in source_map.items():
        picked = []
        for ix in range(20):
            seed = SEEDS[domain] + ix
            for task in source.generate(600 - len(picked), DIFFICULTY, seed):
                template = task["template_hash"]
                if template in reserved:
                    continue
                reserved.add(template)
                picked.append({**task, "task_id": f"step3a_v1_{domain}_{template}", "generation_seed": seed})
            if len(picked) == 600:
                break
        if len(picked) != 600:
            raise ValueError(f"Insufficient independent tasks: {domain}")
        for i, task in enumerate(sorted(picked, key=split_key)):
            tasks.append({**task, "split": "fit" if i < 400 else "validation"})
    leakage = check_splits(tasks, project)
    phase.write(out / "tasks.jsonl", tasks)
    phase.write(out / "prompts.jsonl", map(phase.format_packet, tasks))
    phase.output_json(out / "dataset_manifest.json", {
        **leakage, "difficulty": DIFFICULTY, "seeds": SEEDS, "split_seed": 42, "rows": len(tasks),
        "tasks_sha256": phase.sha(out / "tasks.jsonl"), "prompts_sha256": phase.sha(out / "prompts.jsonl"),
    })
    print("1200 new tasks, zero overlap across partitions and both permanent holdouts.", flush=True)


def diagnose(project, out):
    source = load_sources(project, out)[NFA]
    previous = project / "pruning_pipeline/outputs/step3a_phase1"
    tasks = phase.index(phase.read(previous / "edge_tasks.jsonl"), "task_id")
    rows = [r for r in phase.read(previous / "edge_verified.jsonl")
            if r["domain"] == NFA and r["difficulty"] == DIFFICULTY]
    if len(rows) != 50:
        raise ValueError("Expected 50 previous development traces")
    count = Counter()
    audit = []
    for row in rows:
        task = tasks[row["problem_id"]]
        raw = row["raw_output"]
        new = verify(source, task, raw)
        count["prior_parsed"] += row["error_tag"] in PARSED
        count["prior_passed"] += row["accept"]
        count["new_parsed"] += new["error_tag"] in PARSED
        count["new_passed"] += new["accept"]
        if row["error_tag"] not in PARSED:
            reason = ("natural_conclusion" if new["error_tag"] in PARSED else
                      "token_limit" if row["stop_reason"] == "length" else "no_unambiguous_integer")
            count[reason] += 1
            audit.append({"problem_id": row["problem_id"], "cause": reason, "original": row["error_tag"],
                          "updated": new["error_tag"], "ending": raw[-480:]})
    phase.output_json(out / "automaton_diagnosis.json", {"n": len(rows), **count})
    phase.write(out / "automaton_diagnosis_examples.jsonl", audit)
    print(dict(count), flush=True)


def grade(project, out):
    manifest = phase.read_json(out / "dataset_manifest.json")
    generation = phase.read_json(out / "generation_manifest.json")
    if (phase.sha(out / "tasks.jsonl") != manifest["tasks_sha256"]
            or phase.sha(out / "prompts.jsonl") != generation["prompt_sha256"]
            or generation["prompt_sha256"] != manifest["prompts_sha256"]
            or len(generation["gpus"]) not in range(1, 5)
            or any(generation["worker_exit_codes"])):
        raise ValueError("Task, prompts, or generation provenance mismatch")
    tasks = phase.read(out / "tasks.jsonl")
    check_splits(tasks, project)
    raw = phase.index(phase.read(out / "generations.jsonl"), "problem_id")
    if raw.keys() != {task["task_id"] for task in tasks}:
        raise ValueError("Task/trajectory coverage mismatch")
    source_map = load_sources(project, out)
    records = []
    for task in tasks:
        example_id, domain = task["task_id"], task["domain"]
        generated = raw[example_id]
        text = generated["repaired_output"]
        token_ids = generated["token_ids"]
        if (generated["family"] != domain or generated["sample_index"] != 0
                or not text.startswith("Let's") or len(token_ids) != generated["gen_tokens"]
                or not 0 < len(token_ids) <= 2048):
            raise ValueError(f"Invalid inference row: {example_id}")
        source = source_map[domain]
        native = source.verify_ground_truth(task, text)
        judged = verify(source, task, text, native)
        if judged["error_tag"] == "INVALID_TASK" or type(judged["accept"]) is not bool:
            raise ValueError(f"Invalid ground truth row: {example_id}")
        records.append({
            "example_id": example_id, "domain": domain, "split": task["split"],
            "template_hash": task["template_hash"], "prompt": task["prompt"], "output": text,
            "prefix256": generated["prefix256"], "logged_gen_tokens": generated["gen_tokens"],
            "stop_reason": generated["stop_reason"], "native_parse_tag": native["error_tag"],
            "parsed": judged["error_tag"] in PARSED, **judged,
        })
    phase.write(out / "trajectories.jsonl", records)
    phase.output_json(out / "label_manifest.json", {
        "trajectory_sha256": phase.sha(out / "trajectories.jsonl"),
        "generation_sha256": phase.sha(out / "generations.jsonl"), **check_splits(tasks, project),
    })
    print("Native solver labels attached to 1200 samples.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "diagnose", "grade"))
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.project / "pruning_pipeline/outputs/pruner_v1_multidomain"
    out.mkdir(parents=True, exist_ok=True)
    globals()[args.command](args.project, out)


if __name__ == "__main__":
    main()
