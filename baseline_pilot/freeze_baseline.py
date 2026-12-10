"""Freeze state-evaluation inputs and an answer-free, single-teacher baseline math pool."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from run_cpu_pilot import (
    ASSIGNED, B2_INSTRUCTION, BASE, INSTRUCTION, MATH_HOLDOUT, POOL, RC_HOLDOUT,
    STRATEGIES, read_jsonl, training_prompt,
)

CONFIG = "baseline_freeze_v1.json"
DEV = "dev_states.json"
PROMPTS = "frozen_math_prompts.jsonl"
STATE_MAX_NEW_TOKENS = 384
PROMPT_FIELDS = {"problem_id", "template_hash", "family", "problem"}
PROMPT_PROTOCOL = {
    "b2_instruction": B2_INSTRUCTION,
    "polya_assignments": {family: list(methods) for family, methods in ASSIGNED.items()},
    "polya_strategy_instructions": STRATEGIES,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def build(project: Path, bundle: Path) -> dict:
    from corpus_v1.decontaminate import Decontaminator, extract_13grams, extract_core_problem_body

    source = project / POOL
    legacy = read_jsonl(source)
    legacy_teachers = Counter(row["repaired_model"] for row in legacy)
    fallback = "Qwen3-4B-Base"
    if len(legacy) != len({row["problem_id"] for row in legacy}) or legacy_teachers != {BASE: 578, fallback: 146}:
        raise ValueError("Legacy problem pool or teacher counts changed")

    holdout = Decontaminator()
    holdout_counts = {
        name: holdout.register_blacklist_jsonl(project / path, name)
        for name, path in (("math", MATH_HOLDOUT), ("reasoning_core", RC_HOLDOUT))
    }
    if holdout_counts != {"math": 241, "reasoning_core": 500}:
        raise ValueError("Permanent holdout sizes changed")

    def problem_locks(text):
        body = extract_core_problem_body(text).lower()
        matches = extract_13grams(text) & holdout.blacklist_ngrams.keys()
        return body in holdout.blacklist_bodies or bool(matches)

    expected = config_json(bundle / "eligible_math_pool.json")["problems"]
    expected_identity = {(row["problem_id"], row["template_hash"], row["family"]) for row in expected}
    eligible = [row for row in legacy if (row["problem_id"], row["template_hash"], row["family"]) in expected_identity]
    if len(eligible) != 715 or len(expected_identity) != 715:
        raise ValueError("Cleaned question membership changed")
    if any(row["template_hash"] in holdout.blacklist_hashes or problem_locks(row["prompt"]) for row in eligible):
        raise ValueError("A previously eligible question now fails the permanent holdout checks")
    questions = [{
        "problem_id": row["problem_id"], "template_hash": row["template_hash"], "family": row["family"],
        "problem": training_prompt(row["prompt"]),
    } for row in eligible]
    if len({row["template_hash"] for row in questions}) != 715 or any(problem_locks(row["problem"]) for row in questions):
        raise ValueError("Prompt-only training pool failed its holdout checks")

    train_ids = {row["problem_id"] for row in legacy}
    train_hashes = {row["template_hash"] for row in legacy}
    train_ngrams = set().union(*(extract_13grams(row["prompt"]) for row in legacy))
    train_bodies = {extract_core_problem_body(row["prompt"]).lower() for row in legacy}
    held_ids = {row.get("problem_id", row.get("task_id")) for key in (MATH_HOLDOUT, RC_HOLDOUT) for row in read_jsonl(project / key)}
    dev = config_json(bundle / DEV)
    dev_ids, dev_hashes = set(), set()
    for task in dev:
        pid, question = task["problem_id"], task["problem"]
        th = "dev-v1-" + hashlib.sha256(task["template_signature"].strip().lower().encode()).hexdigest()
        if (
            pid in dev_ids | train_ids | held_ids
            or th in dev_hashes | train_hashes | holdout.blacklist_hashes.keys()
            or problem_locks(question) or extract_13grams(question) & train_ngrams
            or extract_core_problem_body(question).lower() in train_bodies
        ):
            raise ValueError(f"Development question failed isolation: {pid}")
        if len(task["states"]) != len({state["state_id"] for state in task["states"]}) or len(task["states"]) < 2:
            raise ValueError(f"Invalid development state IDs: {pid}")
        task["template_hash"] = th
        dev_ids.add(pid)
        dev_hashes.add(th)

    write_json(bundle / DEV, dev)
    prompt_path = bundle / PROMPTS
    with prompt_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in questions:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    config = {
        "version": "baseline-freeze-v1", "date_beijing": "2026-11-29", "status": "frozen",
        "student_base": BASE,
        "state_eval": {
            "model_prompt_instruction": INSTRUCTION, "max_new_tokens": STATE_MAX_NEW_TOKENS,
            "decoding": "greedy", "problem_count": len(dev), "state_count": sum(len(row["states"]) for row in dev),
            "dev_only": True, "independent_test_set_frozen": False,
        },
        "formal_math_pool": {
            "arms": ["B2", "Polya-adapted"], "teacher_allowlist": [BASE], "prompt_count": len(questions),
            "source_pool_sha256": digest(source), "legacy_fallback_4b_transcripts_excluded": legacy_teachers[fallback],
            "eligibility_allowlist_sha256": digest(bundle / "eligible_math_pool.json"),
            "legacy_transcripts_carried": 0,
            "clean_prompt_count_previously_solved_by_4b": sum(row["repaired_model"] == fallback for row in eligible),
            "source_old_clean_1p7b_transcript_count": sum(row["repaired_model"] == BASE for row in eligible),
            "model_path": f"models/{BASE}", "require_fresh_generation": True,
            "prompt_protocol": PROMPT_PROTOCOL,
        },
        "isolation": {
            "holdout_counts": holdout_counts,
            "prompt_pool_template_overlap": {"math": 0, "reasoning_core": 0},
            "development_overlap": {"training": 0, "math": 0, "reasoning_core": 0},
            "checks": ["id", "template_hash", "core_body", "project_13gram"],
        },
        "sha256": {file: digest(bundle / file) for file in (DEV, PROMPTS)},
    }
    write_json(bundle / CONFIG, config)
    return config


def load_frozen(bundle: Path) -> dict:
    config = config_json(bundle / CONFIG)
    state = config["state_eval"]
    formal = config["formal_math_pool"]
    if (
        config["version"] != "baseline-freeze-v1" or config["status"] != "frozen"
        or config["student_base"] != BASE or state["model_prompt_instruction"] != INSTRUCTION
        or state["max_new_tokens"] != STATE_MAX_NEW_TOKENS or state["decoding"] != "greedy"
        or formal["teacher_allowlist"] != [BASE] or formal["prompt_count"] != 715
        or formal["legacy_transcripts_carried"] != 0 or formal["require_fresh_generation"] is not True
        or formal["prompt_protocol"] != PROMPT_PROTOCOL
    ):
        raise ValueError("Invalid frozen baseline settings")
    for name in (DEV, PROMPTS):
        if digest(bundle / name) != config["sha256"][name]:
            raise ValueError(f"Frozen SHA-256 mismatch: {name}")
    return config


def generation_jobs(bundle: Path, arm: str, teacher: str = BASE):
    config = load_frozen(bundle)
    formal = config["formal_math_pool"]
    if arm not in formal["arms"] or teacher not in formal["teacher_allowlist"]:
        raise ValueError("Formal generation requires B2 or Polya-adapted and the frozen 1.7B teacher")
    rows = read_jsonl(bundle / PROMPTS)
    if len(rows) != formal["prompt_count"] or len({row["problem_id"] for row in rows}) != len(rows):
        raise ValueError("Invalid frozen math prompt pool")
    for row in rows:
        if set(row) != PROMPT_FIELDS:
            raise ValueError(f"Unexpected field in prompt-only math pool: {row['problem_id']}")
        direct = B2_INSTRUCTION + row["problem"]
        methods = ASSIGNED[row["family"]] if arm == "Polya-adapted" else (None,)
        for strategy in methods:
            prompt = direct if strategy is None else direct + "\n这次解题请实际使用这一操作方式：" + STRATEGIES[strategy]
            yield {
                "problem_id": row["problem_id"], "template_hash": row["template_hash"], "arm": arm,
                "teacher_model": teacher, "strategy": strategy, "input": prompt,
            }


def main() -> None:
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--build", type=Path, metavar="PROJECT")
    actions.add_argument("--export-arm", choices=("B2", "Polya-adapted"))
    parser.add_argument("--teacher", default=BASE)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    if args.build:
        project = args.build.resolve()
        sys.path.insert(0, str(project))
        if (bundle / CONFIG).exists():
            parser.error("This bundle is already frozen")
        result = build(project, bundle)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for job in generation_jobs(bundle, args.export_arm, args.teacher):
            print(json.dumps(job, ensure_ascii=False))


if __name__ == "__main__":
    main()
