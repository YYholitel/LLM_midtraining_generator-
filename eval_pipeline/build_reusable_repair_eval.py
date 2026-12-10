"""Freeze template-disjoint repair splits and replay the original baseline."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from eval_pipeline.run_one_round_repair import (
    BASELINE_PATH, DATASET_PATH, EXPECTED_FAILURES, FAMILIES, OUTPUT_DIR, PUBLIC_PATH, RUN_DIR,
    file_sha, index_rows, read_rows, write_rows,
)


SPLIT_SEED = 42
EVAL_NAME = "reusable_repaired_eval_set.jsonl"
TRAIN_NAME = "repaired_train_candidates.jsonl"
REPORT_NAME = "repair_and_reusable_eval_report.md"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_repairs(
    repairs, problems, *, eval_tag="repaired_v1", exclude_from_holdout=(), retain_in_holdout=(),
):
    groups = defaultdict(lambda: defaultdict(list))
    hash_families = {}
    excluded_hashes = {problems[pid]["template_hash"] for pid in exclude_from_holdout}
    retained_hashes = {problems[pid]["template_hash"] for pid in retain_in_holdout}
    if retained_hashes & excluded_hashes:
        raise ValueError("A template cannot be both reserved for and excluded from the holdout")
    for row in repairs:
        if type(row["repaired_accept"]) is not bool or row["repaired_accept"] != (row["repaired_reject_tag"] == "NONE"):
            raise ValueError(f"Inconsistent binary grade for {row['problem_id']}")
        if not row["repaired_accept"]:
            continue
        problem = problems[row["problem_id"]]
        family, template = row["family"], row["template_hash"]
        if (family, template) != (problem["family"], problem["template_hash"]):
            raise ValueError(f"Repair does not match original template for {row['problem_id']}")
        if hash_families.setdefault(template, family) != family:
            raise ValueError(f"Template hash appears across families: {template}")
        groups[family][template].append({
            "problem_id": row["problem_id"], "family": family, "template_hash": template,
            "orig_reject_tag": row["orig_reject_tag"], "orig_outcome_grade": row["orig_outcome_grade"],
            "repair_prompt": row["repair_prompt"], "repaired_output": row["repaired_output"],
            "gold_answer": problem["gold_answer"], "prompt": problem["prompt"], "node_gates": problem["node_gates"],
            "repaired_accept": row["repaired_accept"], "repaired_reject_tag": row["repaired_reject_tag"],
            **{key: row[key] for key in ("repaired_model", "sample_index", "gen_tokens") if key in row},
        })

    rng = random.Random(SPLIT_SEED)
    holdout, train = [], []
    for family in FAMILIES:
        by_template = groups[family]
        retained = sorted(set(by_template) & retained_hashes)
        hashes = sorted(set(by_template) - excluded_hashes - retained_hashes)
        rng.shuffle(hashes)
        counts = list(itertools.accumulate((len(by_template[h]) for h in hashes), initial=0))
        # Minimize the distance from 25% of rows without breaking a template group.
        n_rows = sum(map(len, by_template.values()))
        retained_count = sum(len(by_template[h]) for h in retained)
        cutoff = min(range(len(counts)), key=lambda i: (abs(4 * (counts[i] + retained_count) - n_rows), -i))
        holdout_templates = set(hashes[:cutoff]) | set(retained)
        for template in retained + hashes + sorted(set(by_template) & excluded_hashes):
            target, tag = ((holdout, eval_tag) if template in holdout_templates
                           else (train, eval_tag.replace("repaired_", "repaired_train_", 1)))
            target.extend({**row, "suite_tag": tag} for row in sorted(
                by_template[template], key=lambda row: row["problem_id"]
            ))
    overlap = {row["template_hash"] for row in holdout} & {row["template_hash"] for row in train}
    if (overlap or excluded_hashes & {row["template_hash"] for row in holdout}
            or len(holdout) + len(train) != sum(row["repaired_accept"] for row in repairs)):
        raise ValueError(f"Repair split leakage or incomplete assignment: {sorted(overlap)}")
    return holdout, train


def freeze_eval(path, rows):
    if not rows:
        raise ValueError("The repaired validation split is empty")
    if path.exists():
        if read_rows(path) != rows:
            raise FileExistsError(f"Permanent holdout already exists with different data: {path}")
    else:
        write_rows(path, rows)


def tally(rows, field):
    return Counter(row[field] for row in rows)


def render_report(repairs, holdout, train, inference, prep, scoring, summary, eval_sha, total_elapsed,
                  failed_startup=None):
    gpus = ", ".join(str(gpu["id"]) for gpu in inference["gpus"])
    lines = [
        "# 一轮诊断修复和复用评测", "",
        f"使用 {inference['host']} 的物理 RTX 3090，GPU ID 为 **{gpus}**。"
        f"推理用时 **{inference['elapsed_sec']:.2f} 秒**，全流程墙钟耗时 **{total_elapsed:.2f} 秒**。",
        f"诊断生成 {prep['elapsed_sec']:.2f} 秒，修复作答的 CPU 重判 {scoring['elapsed_sec']:.2f} 秒，"
        f"留出基线重判 {summary['budget_summaries'][0]['elapsed_sec']:.2f} 秒。", "",
        f"模型 Qwen3-1.7B-Base，budget={inference['budget']}，seed={inference['seed']}，"
        f"temperature={inference['temperature']}，top_p={inference['top_p']}，冻结前缀为 {inference['cue']}。",
        "修复推理只接收公开题面、模型原作答、固定诊断提示和前缀。Family B 的 EMPTY 按协议只提示存在实根。",
        f"修复作答在 {scoring['host']} 的 CPU 上用只读 verifier_v1.0 重判，记录二元 accept 与离散 reject_tag。", "",
        "## 一轮修复", "",
        "| 题型 | 原拒绝 | 修复通过 | 恢复率 | 剩余拒绝 |",
        "|---|---:|---:|---:|---:|",
    ]
    if failed_startup is not None:
        lines[4:4] = [
            f"墙钟耗时包含一次 {failed_startup['elapsed_sec']:.2f} 秒的 vLLM 启动失败。"
            "失败发生在生成前，恢复后每题只生成一次。",
        ]
    groups = {"整体": repairs, **{
        label: [row for row in repairs if row["family"] == family] for family, label in FAMILIES.items()
    }}
    for label, subset in groups.items():
        accepted = sum(row["repaired_accept"] for row in subset)
        lines.append(f"| {label} | {len(subset)} | {accepted} | {accepted / len(subset):.2%} | {len(subset) - accepted} |")
    lines.extend([
        "", "### reject_tag 变化", "",
        "| 题型 | reject_tag | 修复前 | 修复后 |", "|---|---|---:|---:|",
    ])
    for label, subset in groups.items():
        before = tally(subset, "orig_reject_tag")
        after = tally(subset, "repaired_reject_tag")
        for tag in ("NONE", "PROCESS_FAIL", "MATH_FAIL", "INFRA_FAIL"):
            lines.append(f"| {label} | {tag} | {before[tag]} | {after[tag]} |")
    lines.extend([
        "", "### 逐题错因转移", "",
        "| 题型 | 原错因 | 原条数 | 恢复通过 | 其余错因去向 |", "|---|---|---:|---:|---|",
    ])
    for label, subset in groups.items():
        transitions = defaultdict(Counter)
        for row in subset:
            old = row["orig_reject_tag"] if row["orig_reject_tag"] == "PROCESS_FAIL" else row["orig_outcome_grade"]
            new = ("ACCEPT" if row["repaired_accept"] else "PROCESS_FAIL"
                   if row["repaired_reject_tag"] == "PROCESS_FAIL" else row["repaired_outcome_grade"])
            transitions[old][new] += 1
        for old, counts in sorted(transitions.items()):
            rest = ", ".join(f"{tag}={count}" for tag, count in sorted(counts.items()) if tag != "ACCEPT")
            lines.append(f"| {label} | {old} | {sum(counts.values())} | {counts['ACCEPT']} | {rest or '—'} |")
    lines.extend(["", "### 确定性诊断", "", "| 诊断 | 条数 |", "|---|---:|"])
    for label, count in sorted(prep["diagnostic_counts"].items()):
        lines.append(f"| {label} | {count} |")
    lines.extend([
        "", "## 双轨切分", "",
        f"按 Family 分层，按 template_hash 分组，seed={SPLIT_SEED}。永久留出目标 25%，各 Family 内取最接近目标的分组。",
        "训练候选仅落盘。两个文件的 template_hash 交集为 **0**。", "",
        "| 题型 | 永久留出 | 训练候选 |", "|---|---:|---:|",
    ])
    eval_counts, train_counts = tally(holdout, "family"), tally(train, "family")
    for family, label in FAMILIES.items():
        lines.append(f"| {label} | {eval_counts[family]} | {train_counts[family]} |")
    lines.extend([
        f"| 合计 | {len(holdout)} | {len(train)} |", "",
        f"永久留出 SHA-256 为 {eval_sha}。重复运行验证相同内容，拒绝覆盖不同内容。", "",
        "## run_b0_eval.py --suite repaired 验证", "",
        "离线重判已落盘的 B0_auto_cue 原作答。这些原作答生成时未接收诊断提示。"
        "留出题来自原始失败集合，回放通过率用于核对复用入口和来源一致性。", "",
        summary["summary_table_markdown"], "",
        f"逐条结果共 {summary['num_problems']} 条，包含 accept、reject_tag 和生成 token 数。", "",
    ])
    return "\n".join(lines)


def main():
    from menv_v2 import verifier

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dataset-path", type=Path, default=DATASET_PATH)
    parser.add_argument("--public-path", type=Path, default=PUBLIC_PATH)
    parser.add_argument("--baseline-path", type=Path, default=BASELINE_PATH)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    repairs = read_rows(args.run_dir / "repair_verified.jsonl")
    index_rows(repairs)
    if Counter(FAMILIES[row["family"]] for row in repairs) != EXPECTED_FAILURES:
        raise ValueError("Expected all 999 verified repairs")
    prep = load_json(args.run_dir / "repair_preparation.json")
    inference = load_json(args.run_dir / "repair_inference_manifest.json")
    scoring = load_json(args.run_dir / "repair_scoring.json")
    if (
        prep["baseline_sha256"] != file_sha(args.baseline_path)
        or prep["public_prompt_sha256"] != file_sha(args.public_path)
        or scoring["dataset_sha256"] != file_sha(args.dataset_path)
        or scoring["verifier_sha256"] != file_sha(Path(verifier.__file__))
    ):
        raise ValueError("Split inputs differ from the repair run")
    problems = index_rows(read_rows(args.dataset_path))
    public = index_rows(read_rows(args.public_path))
    for pid, problem in problems.items():
        if (problem["prompt"], problem["family"]) != (public[pid]["prompt"], public[pid]["family"]):
            raise ValueError(f"Public question and scorer dataset differ for {pid}")

    holdout, train = split_repairs(repairs, problems)
    holdout_path = args.output_dir / EVAL_NAME
    freeze_eval(holdout_path, holdout)
    write_rows(args.output_dir / TRAIN_NAME, train)
    command = [sys.executable, "-m", "eval_pipeline.run_b0_eval", "--suite", "repaired"]
    if args.output_dir.resolve() != OUTPUT_DIR.resolve():
        command.extend(["--dataset_path", str(holdout_path), "--output_dir", str(args.output_dir)])
    if args.baseline_path.resolve() != BASELINE_PATH.resolve():
        command.extend(["--reuse-outputs", str(args.baseline_path)])
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
    baseline_summary = load_json(args.output_dir / "b0_repaired_summary.json")
    baseline = index_rows(read_rows(args.output_dir / "b0_repaired_budget2048.jsonl"))
    if baseline.keys() != index_rows(holdout).keys() or any(
        type(row["accept"]) is not bool or (row["accept"] != (row["reject_tag"] == "NONE"))
        for row in baseline.values()
    ):
        raise ValueError("Repaired-suite baseline does not cover the permanent holdout")
    failed_startup = args.run_dir / "repair_launch_attempt1.json"
    report = render_report(
        repairs, holdout, train, inference, prep, scoring, baseline_summary,
        file_sha(holdout_path), time.time() - prep["started_unix"],
        load_json(failed_startup) if failed_startup.exists() else None,
    )
    report_path = args.output_dir / REPORT_NAME
    report_path.write_text(report, encoding="utf-8")
    print(f"Holdout={len(holdout)}, train={len(train)}, hash intersection=0", flush=True)
    print(report_path, flush=True)


if __name__ == "__main__":
    main()
