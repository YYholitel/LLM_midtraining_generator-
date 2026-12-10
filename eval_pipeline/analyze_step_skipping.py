"""Offline re-verification and heuristic step-skipping audit of saved smoke outputs."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from eval_pipeline.prepare_human_audit import export_human_audit
from eval_pipeline.run_b0_eval import format_markdown_summary_table, summarize_budget_records
from menv_v2.schemas import Decision, GateStatus, ProblemSpec, VerificationRecord, read_jsonl, write_jsonl
from menv_v2.verifier import MathVerifier


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DATASET_PATH = OUTPUT_DIR / "dataset_in_domain_60_seed7777.jsonl"
BUDGETS = (1024, 2048)
FAMILY_NAMES = {
    "transcendental_sub_integral": "Family A",
    "domain_constrained_eq": "Family B",
    "parametric_simplification": "Family C",
}


def classify_soft(row: dict[str, Any]) -> tuple[str, list[str]]:
    """Classify missing evidence conservatively from the visible pre-answer text."""
    raw = row["raw_output"]
    body = raw.split(r"\boxed{", 1)[0]
    gates = row["verification_record"]["gate_results"]
    missing = [gate for gate, status in gates.items() if status == GateStatus.NOT_FOUND.value]
    features: list[str] = []
    family = row["family"]
    if family == "transcendental_sub_integral":
        has_sub = bool(re.search(r"\b[utwv]\s*=\s*(?:\\|[a-zA-Z0-9(])", body, re.I))
        has_transformed = len(re.findall(r"\\int\b", body)) >= 2
        if has_sub:
            features.append("可见换元声明")
        if has_transformed:
            features.append("可见后续积分式")
        skipped = ("gate_sub_def" in missing and not has_sub) or (
            "gate_transformed_integrand" in missing and not has_transformed
        )
    elif family == "domain_constrained_eq":
        has_constraint = bool(re.search(
            r"\\(?:geq?|leq?|neq)|≥|≤|≠|(?<![<>=])[<>](?![<>=])|\b(?:excluded (?:denominator )?values?|cannot be zero|must be positive|non.?negative|domain constraint)\b",
            body,
            re.I,
        ))
        has_equation = len(re.findall(r"(?<![<>=])=(?![=>])", body)) >= 2
        if has_constraint:
            features.append("可见定义域或排除值讨论")
        if has_equation:
            features.append("可见中间方程")
        skipped = "gate_domain_constraint" in missing and not has_constraint
    else:
        has_sign = bool(re.search(
            r"\\(?:sin|cos).*?(?:[<>]|\\(?:ge|le)|negative|positive)|\b(?:quadrant|signs?|negative|positive)\b",
            body,
            re.I | re.S,
        ))
        has_steps = len(re.findall(r"(?<![<>=])=(?![=>])", body)) >= 2
        if has_sign:
            features.append("可见参数或三角符号讨论")
        if has_steps:
            features.append("可见化简等式")
        skipped = "gate_sign_condition" in missing and not has_sign
    return ("A_疑似真跳步" if skipped else "B_合法替代路径候选"), features


def main() -> int:
    problems = {p.problem_id: p for p in read_jsonl(DATASET_PATH, cls=ProblemSpec)}
    if len(problems) != 60:
        raise ValueError(f"Expected 60 dataset problems, got {len(problems)}")
    verifier = MathVerifier(timeout_sec=2.0)
    output_files: list[Path] = []
    summaries: list[dict[str, Any]] = []
    change_rows: list[dict[str, Any]] = []
    soft_rows: list[dict[str, Any]] = []

    for budget in BUDGETS:
        path = OUTPUT_DIR / f"b0_in_domain_smoke60_budget{budget}.jsonl"
        rows = read_jsonl(path)
        if len(rows) != 60:
            raise ValueError(f"Expected 60 rows in {path}, got {len(rows)}")
        updated: list[dict[str, Any]] = []
        records: list[VerificationRecord] = []
        for row in rows:
            pid = row["problem_id"]
            if pid not in problems or int(row["max_tokens"]) != budget:
                raise ValueError(f"Invalid problem ID or budget in {path}: {pid}")
            old = row["verification_record"]
            old_decision = old.get("decision") if "decision" in old else VerificationRecord.from_dict(old).decision
            record = verifier.verify(
                problems[pid], row["raw_output"], model_ckpt=row["model_ckpt"],
                seed=int(row["seed"]), max_tokens=budget,
                gen_tokens=int(row["gen_tokens"]), stop_reason=row["stop_reason"],
            )
            records.append(record)
            new_row = dict(row)
            new_row["verification_record"] = record.to_dict()
            updated.append(new_row)
            if old_decision != record.decision or old.get("outcome_grade") != record.outcome_grade:
                change_rows.append({
                    "problem_id": pid, "budget": budget,
                    "old_decision": old_decision, "new_decision": record.decision,
                    "old_grade": old.get("outcome_grade"), "new_grade": record.outcome_grade,
                    "reason": record.error_detail,
                })
            if record.decision == Decision.SOFT_ACCEPT.value:
                category, features = classify_soft(new_row)
                soft_rows.append({**new_row, "category": category, "features": features})
        write_jsonl(updated, path)
        output_files.append(path)
        summaries.append(summarize_budget_records(records, budget))

    summary_path = OUTPUT_DIR / "b0_in_domain_smoke60_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    prior_changes = summary.get("verification_changes", [])
    change_keys = {(c["problem_id"], c["budget"]) for c in prior_changes}
    all_changes = prior_changes + [c for c in change_rows if (c["problem_id"], c["budget"]) not in change_keys]
    summary["budget_summaries"] = summaries
    summary["summary_table_markdown"] = format_markdown_summary_table(summaries)
    summary["offline_reverified"] = True
    summary["verification_changes"] = all_changes
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    export_human_audit(output_files, DATASET_PATH, sample_size=60, seed=42, output_dir=OUTPUT_DIR)

    categories = Counter(row["category"] for row in soft_rows)
    family_totals = Counter(row["family"] for row in soft_rows)
    gate_missing: dict[str, Counter[str]] = defaultdict(Counter)
    for row in soft_rows:
        for gate, status in row["verification_record"]["gate_results"].items():
            if status == GateStatus.NOT_FOUND.value:
                gate_missing[row["family"]][gate] += 1

    lines = [
        "# Qwen3-1.7B-Base：离线跳步证据（60 题 × 2 预算）", "",
        "本报告仅复核已落盘的 120 条生成，无 GPU 推理。A/B 为启发式初筛，不等同于人工证明；B 类也可能包含 Gate 解析漏检，需人工复核。",
        "", "## 离线重判汇总", "", format_markdown_summary_table(summaries), "",
    ]
    baseline_path = OUTPUT_DIR / "bidirectional_parse_audit.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        old_by_budget = {r["budget"]: r for r in baseline["reverse_output_audit"]["per_budget"]}
        lines.extend([
            "原始审计与本次重判的相关变化：", "",
            "| 预算 | PROCESS_REJECT 原→新 | EMPTY 原→新 |", "|---:|---:|---:|",
        ])
        for current in summaries:
            old = old_by_budget[current["budget"]]
            lines.append(
                f"| {current['budget']} | {old['decision_distribution']['PROCESS_REJECT']} → "
                f"{current['decision_distribution']['PROCESS_REJECT']['count']} | "
                f"{old['grade_distribution']['EMPTY']} → {current['grade_distribution']['EMPTY']['count']} |"
            )
        lines.append("")
    lines.extend([
        "## SOFT_ACCEPT 与缺失 Gate", "",
        f"SOFT_ACCEPT 共 **{len(soft_rows)}** 条；A 类疑似真跳步 **{categories['A_疑似真跳步']}** 条，"
        f"B 类合法替代路径候选 **{categories['B_合法替代路径候选']}** 条。", "",
        "| 题型 | SOFT 数 | 缺失 Gate | 条数 | 占该题型 SOFT 比例 |", "|---|---:|---|---:|---:|",
    ])
    for family in FAMILY_NAMES:
        for gate, count in sorted(gate_missing[family].items()):
            denominator = family_totals[family]
            lines.append(f"| {FAMILY_NAMES[family]} | {denominator} | `{gate}` | {count} | {count / denominator:.1%} |")
    lines.extend(["", "## 启发式分类与完整原文", ""])
    for category in ("A_疑似真跳步", "B_合法替代路径候选"):
        selected = [row for row in soft_rows if row["category"] == category]
        lines.extend([f"### {category}（{len(selected)} 条）", ""])
        if len(selected) < 2:
            lines.extend(["该类仅检出一条，完整摘录全部列出。", ""])
        for row in selected[:3]:
            vr = row["verification_record"]
            lines.extend([
                f"#### {row['problem_id']} / budget={row['max_tokens']}", "",
                f"缺失 Gate：{', '.join(g for g, s in vr['gate_results'].items() if s == GateStatus.NOT_FOUND.value)}；"
                f"可见特征：{', '.join(row['features']) or '未见所需的关键过程标记'}。", "",
                "```text", row["raw_output"], "```", "",
            ])
    lines.extend(["## 裁决变化", ""])
    for change in all_changes:
        lines.append(
            f"- `{change['problem_id']}` / {change['budget']}: "
            f"{change['old_decision']}/{change['old_grade']} → {change['new_decision']}/{change['new_grade']}"
        )
    report_path = OUTPUT_DIR / "step_skipping_evidence.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(format_markdown_summary_table(summaries))
    print(f"SOFT_ACCEPT={len(soft_rows)} A={categories['A_疑似真跳步']} B={categories['B_合法替代路径候选']}")
    print(f"Verification changes in this run={len(change_rows)}; report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
