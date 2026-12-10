"""Phase-one cross-domain format and competence diagnosis on independent templates."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pruning_pipeline.extractors import GRAPH, NFA, explicit_candidates, terminal_candidate

DIFFICULTIES = (.1, .2, .35, .5)
K = 50


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def output_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(rows, key):
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return result


def holdout_hashes(project):
    paths = [project/"sources/outputs/rc_eval_holdout_500.jsonl",
             project/"eval_pipeline/outputs/reusable_repaired_eval_set.jsonl"]
    result = [{r["template_hash"] for r in read(p)} for p in paths]
    if list(map(len, result)) != [500, 241]:
        raise ValueError("Unexpected frozen holdout sizes")
    return result


def sources(project):
    sys.path.insert(0, str(project))
    from sources.opening_core_adapter import OpeningCoreGraphSource
    from sources.automaton_source import OpeningCoreAutomatonSource
    return {GRAPH: OpeningCoreGraphSource(), NFA: OpeningCoreAutomatonSource()}


def format_packet(task):
    if task["domain"] == GRAPH:
        examples = ("83 84 85", "91 92")
        answer = "Write the final path as space-separated node numbers."
    else:
        examples = ("81", "92")
        answer = "Write the final result as a single integer."
    shots = "\n\n".join(
        f"Format-only example {ix} (placeholder numbers):\n"
        f"Reasoning: State a brief derivation for the actual task.\nFinal answer: \\boxed{{{value}}}"
        for ix, value in enumerate(examples, 1)
    )
    prompt = (
        f"{shots}\n\nFor the actual task, derive the result briefly. {answer} "
        f"Put it inside one final \\boxed{{...}}. Placeholder numbers are illustrations of format.\n\n"
        f"Problem:\n{task['prompt']}\n\nSolution:\nLet's"
    )
    return {"problem_id": task["task_id"], "family": task["domain"], "repair_prompt": prompt}


def prepare(args):
    source_map = sources(args.project)
    rc, repaired = holdout_hashes(args.project)
    reserved = rc | repaired | {r["template_hash"] for r in read(args.project/"sources/outputs/opening_core_tasks.jsonl")}
    picked = []
    for domain_idx, (domain, source) in enumerate(source_map.items()):
        for j, difficulty in enumerate(DIFFICULTIES):
            seed = 202611291 + domain_idx * 10000 + j * 100
            batch = []
            for attempt in range(20):
                for task in source.generate(K, difficulty, seed + attempt):
                    template = task["template_hash"]
                    if template in reserved:
                        continue
                    reserved.add(template)
                    batch.append({**task, "task_id": f"phase1_{domain}_{template}", "generation_seed": seed+attempt,
                                  "native_level": round((3 if domain == GRAPH else 2) * difficulty)})
                    if len(batch) == K:
                        break
                if len(batch) == K:
                    break
            if len(batch) != K:
                raise ValueError(f"Inadequate unique tasks: {domain}/{difficulty}")
            picked.extend(batch)
    hashes = {r["template_hash"] for r in picked}
    if len(picked) != len(hashes) or len(picked) != 400 or hashes & (rc | repaired):
        raise ValueError("Task uniqueness or holdout exclusion failed")
    write(args.output/"edge_tasks.jsonl", picked)
    write(args.output/"graph_prompts.jsonl", map(format_packet, picked))
    output_json(args.output/"edge_manifest.json", {"n": len(picked), "rc_holdout_overlap": len(hashes&rc),
                "math_holdout_overlap": len(hashes&repaired), "task_sha256": sha(args.output/"edge_tasks.jsonl"),
                "prompt_sha256": sha(args.output/"graph_prompts.jsonl")})
    print("Prepared 400 independent tasks across eight bins, both holdout overlaps=0.", flush=True)


def verify_compatible(source, task, text, original=None):
    """Repair presentation only, passing a canonical answer to the native oracle."""
    original = source.verify_ground_truth(task, text) if original is None else original
    if original["error_tag"] in {"INVALID_TASK", "AMBIGUOUS_FINAL"}:
        return original
    candidates = explicit_candidates(text, task["domain"])
    if len(candidates) > 1:
        return {"accept": False, "error_tag": "AMBIGUOUS_FINAL", "parse_mode": "normalized_explicit"}
    if original["error_tag"] != "UNPARSEABLE_FINAL":
        return original
    if candidates:
        value, mode = next(iter(candidates)), "normalized_explicit"
    else:
        value, mode = terminal_candidate(text, task["domain"]), "terminal_plaintext"
    if value is None:
        return original
    result = source.verify_ground_truth(task, f"Answer: {value}")
    if result["error_tag"] in {"UNPARSEABLE_FINAL", "AMBIGUOUS_FINAL", "INVALID_TASK"}:
        raise ValueError(f"Native oracle could not judge a canonical candidate: {task['task_id']}")
    return {**result, "parse_mode": mode, "normalized_answer": value}


def diagnose(args):
    source = sources(args.project)[GRAPH]
    rc, repaired = holdout_hashes(args.project)
    rows = read(args.project/"pruning_pipeline/outputs/cross_domain_eval_v1/graph_verified_predictions.jsonl")
    old = [row for row in rows if row["error_tag"] == "UNPARSEABLE_FINAL"]
    tasks = index([r for r in read(args.project/"sources/outputs/opening_core_tasks.jsonl") if r["domain"] == GRAPH], "task_id")
    if len(old) != 467 or {r["template_hash"] for r in rows} & (rc | repaired):
        raise ValueError("Diagnostic input must be the original non-holdout graph cohort")
    diagnosed = []
    for row in old:
        task = tasks[row["problem_id"]]
        if task["template_hash"] != row["template_hash"]:
            raise ValueError("Graph template changed since original diagnosis")
        result = verify_compatible(source, task, row["raw_output"])
        hit_cap = row["stop_reason"] == "length" and row["gen_tokens"] >= 2048
        mode = result["parse_mode"]
        if hit_cap:
            category = "hit_2048"
        elif mode == "terminal_plaintext":
            category = "unboxed_terminal_path"
        elif mode == "normalized_explicit" and result["error_tag"] != "AMBIGUOUS_FINAL":
            category = "extractor_miss"
        else:
            category = "no_clear_terminal_path"
        diagnosed.append({"problem_id": row["problem_id"], "primary": category, "stop_reason": row["stop_reason"],
                          "gen_tokens": row["gen_tokens"], "normalized_mode": mode, "accept": result["accept"],
                          "error_tag": result["error_tag"], "tail_excerpt": row["raw_output"][-720:]})
    counts = Counter(r["primary"] for r in diagnosed)
    summary = {
        "n": len(old), "counts": dict(counts),
        "all_compat_parse_modes": dict(Counter(r["normalized_mode"] for r in diagnosed)),
        "cap_rows_with_recoverable_final": sum(
            r["primary"] == "hit_2048" and r["normalized_mode"] in {"terminal_plaintext", "normalized_explicit"}
            and r["error_tag"] != "AMBIGUOUS_FINAL" for r in diagnosed),
        "recovered_true_accepts": sum(r["accept"] for r in diagnosed),
    }
    output_json(args.output/"graph_failure_counts.json", summary)
    groups = defaultdict(list)
    for row in diagnosed:
        groups[row["primary"]].append(row)
    chosen = []
    for category, limit in (("hit_2048", 3), ("unboxed_terminal_path", 3), ("extractor_miss", 3),
                            ("no_clear_terminal_path", 1)):
        chosen.extend(groups[category][:limit])
    chosen_ids = {r["problem_id"] for r in chosen}
    chosen.extend([r for r in diagnosed if r["problem_id"] not in chosen_ids][:10-len(chosen)])
    lines = ["# 467 条图寻路解析失败归因", "",
             "主归因互斥。先记 2048 token 截断，再区分正文末尾路径、显式答案格式漏提和无唯一可提取结尾。"
             "可提取候选统一交回原生验题器判分。", "",
             "| 主归因 | N / 467 | 占比 |", "|---|---:|---:|"]
    for k in ("hit_2048", "unboxed_terminal_path", "extractor_miss", "no_clear_terminal_path"):
        lines.append(f"| {k} | {counts[k]} | {counts[k]/len(old):.2%} |")
    lines.extend(["", f"截断中仍可恢复候选 {summary['cap_rows_with_recoverable_final']} 条。"
                  f"兼容提取后新增验题通过 {summary['recovered_true_accepts']} 条。", "", "## 十条原作答尾部摘录", ""])
    for row in chosen:
        lines.extend([f"### {row['problem_id']} · {row['primary']} · {row['gen_tokens']} tokens",
                      f"兼容验题结果为 {row['error_tag']}，解析模式 {row['normalized_mode']}。", "",
                      "~~~~text", row["tail_excerpt"], "~~~~", ""])
    (args.output/"graph_failure_audit.md").write_text("\n".join(lines), encoding="utf-8")
    write(args.output/"graph_failure_diagnoses.jsonl", diagnosed)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def grade(args):
    source_map = sources(args.project)
    rc, repaired = holdout_hashes(args.project)
    tasks = read(args.output/"edge_tasks.jsonl")
    manifest = read_json(args.output/"edge_manifest.json")
    infer = read_json(args.output/"edge_generation_manifest.json")
    batch = index(read(args.output/"edge_generations.jsonl"), "problem_id")
    if (len(batch) != 400 or set(batch) != {r["task_id"] for r in tasks}
            or {r["template_hash"] for r in tasks} & (rc | repaired)
            or manifest["task_sha256"] != sha(args.output/"edge_tasks.jsonl")
            or infer["prompt_sha256"] != manifest["prompt_sha256"] or infer["rows"] != 400
            or infer["model"] != "Qwen3-1.7B-Base" or infer["k"] != 1 or any(infer["worker_exit_codes"])
            or not 1 <= len(infer["gpus"]) <= 4):
        raise ValueError("Edge dataset or inference provenance mismatch")
    rows = []
    for task in tasks:
        pid, kind = task["task_id"], task["domain"]
        raw = batch[pid]
        if raw["family"] != kind or not raw["repaired_output"].startswith("Let's") or raw["sample_index"] != 0:
            raise ValueError(f"Invalid generated trajectory: {pid}")
        original = source_map[kind].verify_ground_truth(task, raw["repaired_output"])
        result = verify_compatible(source_map[kind], task, raw["repaired_output"], original)
        if result["error_tag"] == "INVALID_TASK" or type(result["accept"]) is not bool:
            raise ValueError(f"Invalid native task: {pid}")
        rows.append({
            "problem_id": pid, "domain": kind, "difficulty": task["difficulty"], "native_level": task["native_level"],
            "template_hash": task["template_hash"], "gen_tokens": raw["gen_tokens"], "stop_reason": raw["stop_reason"],
            "raw_output": raw["repaired_output"], "legacy": original, **result,
        })
    summaries = []
    for kind in (GRAPH, NFA):
        for d in DIFFICULTIES:
            ss = [r for r in rows if (r["domain"], r["difficulty"]) == (kind, d)]
            if len(ss) != K or len({r["native_level"] for r in ss}) != 1:
                raise ValueError("Incorrect domain / difficulty bin")
            parsed = sum(r["error_tag"] in {"OK", "WRONG_ANSWER"} for r in ss)
            passed = sum(r["accept"] for r in ss)
            frac = passed / len(ss)
            summaries.append({
                "domain": kind, "difficulty": d, "native_level": ss[0]["native_level"], "n": len(ss),
                "parsed": parsed, "accepted": passed, "parse_rate": parsed/len(ss), "pass_rate": frac,
                "legacy_parsed": sum(r["legacy"]["error_tag"] in {"OK", "WRONG_ANSWER"} for r in ss),
                "legacy_accepted": sum(r["legacy"]["accept"] for r in ss),
                "stop_lengths": sum(r["stop_reason"] == "length" for r in ss), "in_edge_range": .15 <= frac <= .60,
            })
    write(args.output/"edge_verified.jsonl", rows)
    output_json(args.output/"edge_results.json", {"bins": summaries, "rc_holdout_overlap": 0,
                "math_holdout_overlap": 0, "generation": infer})
    for r in summaries:
        print(f"{r['domain']} d={r['difficulty']} level={r['native_level']} "
              f"parsed={r['parsed']}/{r['n']} accepted={r['accepted']}/{r['n']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "diagnose", "grade"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "diagnose": diagnose, "grade": grade}[args.command](args)


if __name__ == "__main__":
    main()
