"""Layer 4 Anti-All-Reject Human Audit Preparation & Scoring Tool (Run 1 - Stage B).

Export 60 stratified samples for human annotation:
    python -m eval_pipeline.prepare_human_audit \
        --input_files eval_pipeline/outputs/b0_in_domain_budget1024.jsonl eval_pipeline/outputs/b0_in_domain_budget2048.jsonl \
        --dataset_path eval_pipeline/outputs/dataset_in_domain_60_seed7777.jsonl \
        --sample_size 60

Score completed human audit sheet:
    python -m eval_pipeline.prepare_human_audit \
        --score_audit eval_pipeline/outputs/human_audit_sheet.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from menv_v2.schemas import (
    GateStatus,
    OutcomeGrade,
    ParseMode,
    VerificationRecord,
    read_jsonl,
    write_jsonl,
)
from menv_v2.verifier import audit_anti_all_reject


def _classify_stratum(row: Dict[str, Any]) -> str:
    """Assign each evaluation row to one of the 4 audit strata."""
    vrec = row["verification_record"]
    grade = vrec["outcome_grade"]
    pmode = vrec["parse_mode"]
    gates = vrec.get("gate_results") or {}
    has_not_found = any(st == GateStatus.NOT_FOUND.value for st in gates.values())

    if grade in {OutcomeGrade.FORMAT_FAIL.value, OutcomeGrade.TRUNCATED.value} or pmode == ParseMode.FALLBACK_WARN.value:
        return "format_fallback_trunc"
    if grade in {OutcomeGrade.PARTIAL.value, OutcomeGrade.EXTRA.value, OutcomeGrade.EMPTY.value, OutcomeGrade.WRONG.value}:
        return "partial_extra_wrong"
    if grade == OutcomeGrade.EQUIV.value and has_not_found:
        return "equiv_not_found"
    if grade == OutcomeGrade.EQUIV.value:
        return "equiv_strict"
    return "other"


def stratified_sample(
    rows: Sequence[Dict[str, Any]],
    sample_size: int = 60,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically draw a stratified sample covering all verifier states."""
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        stratum = _classify_stratum(row)
        enriched = dict(row)
        enriched["_stratum"] = stratum
        buckets[stratum].append(enriched)

    for b in buckets.values():
        rng.shuffle(b)

    target = min(sample_size, len(rows))
    if target == 0:
        return []

    # Round-robin across non-empty strata to guarantee balanced coverage of every state
    ordered_keys = [
        "equiv_strict",
        "equiv_not_found",
        "partial_extra_wrong",
        "format_fallback_trunc",
        "other",
    ]
    selected: List[Dict[str, Any]] = []
    indices = {k: 0 for k in ordered_keys}

    while len(selected) < target:
        progressed = False
        for key in ordered_keys:
            bucket = buckets.get(key, [])
            if indices[key] < len(bucket) and len(selected) < target:
                selected.append(bucket[indices[key]])
                indices[key] += 1
                progressed = True
        if not progressed:
            break

    return selected


def _truncate_text(text: str, max_chars: int = 600) -> str:
    s = text.strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "\n... [truncated for preview]"


def export_human_audit(
    input_files: Sequence[Path],
    dataset_path: Optional[Path],
    sample_size: int,
    seed: int,
    output_dir: Path,
) -> Dict[str, Any]:
    """Export `human_audit_sheet.jsonl` and `human_audit_preview.md`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    prob_map: Dict[str, Dict[str, Any]] = {}
    if dataset_path is not None and dataset_path.exists():
        for p in read_jsonl(dataset_path):
            prob_map[str(p["problem_id"])] = p

    all_rows: List[Dict[str, Any]] = []
    for fpath in input_files:
        all_rows.extend(read_jsonl(fpath))

    sampled = stratified_sample(all_rows, sample_size=sample_size, seed=seed)

    sheet_rows: List[Dict[str, Any]] = []
    stratum_counts: Counter[str] = Counter()
    grade_counts: Counter[str] = Counter()

    for idx, row in enumerate(sampled, start=1):
        pid = row["problem_id"]
        prob = prob_map.get(pid, {})
        vrec = row["verification_record"]
        stratum = row["_stratum"]
        stratum_counts[stratum] += 1
        grade_counts[vrec["outcome_grade"]] += 1

        sheet_rows.append(
            {
                "audit_id": f"AUDIT_{idx:03d}",
                "stratum": stratum,
                "problem_id": pid,
                "family": row.get("family", prob.get("family", "")),
                "max_tokens": row.get("max_tokens", vrec.get("max_tokens")),
                "gen_tokens": row.get("gen_tokens", vrec.get("gen_tokens")),
                "stop_reason": row.get("stop_reason", vrec.get("stop_reason")),
                "prompt": prob.get("prompt", ""),
                "gold_answer": prob.get("gold_answer", {}),
                "raw_output": row.get("raw_output", ""),
                "extracted_ans": vrec.get("extracted_ans"),
                "parse_mode": vrec.get("parse_mode"),
                "outcome_grade": vrec.get("outcome_grade"),
                "gate_results": vrec.get("gate_results", {}),
                "is_outcome_correct": vrec.get("is_outcome_correct"),
                "is_process_faithful": vrec.get("is_process_faithful"),
                "verification_record": vrec,
                "human_is_correct": None,
                "human_notes": "",
            }
        )

    sheet_path = output_dir / "human_audit_sheet.jsonl"
    preview_path = output_dir / "human_audit_preview.md"
    write_jsonl(sheet_rows, sheet_path)

    # Render readable Markdown review sheet
    md_lines: List[str] = [
        "# Layer 4 Anti-All-Reject Human Audit Preview",
        "",
        f"- **Total Sampled**: `{len(sheet_rows)}` (from `{len(all_rows)}` total records, seed=`{seed}`)",
        f"- **Audit Sheet JSONL**: `{sheet_path}`",
        "- **Instructions**: Inspect each sample below, then fill `\"human_is_correct\": true` or `false` in `human_audit_sheet.jsonl` and run:",
        f"  ```bash",
        f"  python -m eval_pipeline.prepare_human_audit --score_audit {sheet_path}",
        f"  ```",
        "",
        "## Stratified Distribution",
        "",
        "| Stratum | Count |",
        "|---|---:|",
    ]
    for k, v in sorted(stratum_counts.items()):
        md_lines.append(f"| `{k}` | {v} |")

    md_lines.extend(
        [
            "",
            "| Outcome Grade | Count |",
            "|---|---:|",
        ]
    )
    for k, v in sorted(grade_counts.items()):
        md_lines.append(f"| `{k}` | {v} |")

    md_lines.extend(
        [
            "",
            "## Quick Overview Table",
            "",
            "| Audit ID | Problem ID | Family | Budget | Stratum | Parse | Grade | Verifier Correct | Gates | Extracted |",
            "|---|---|---|---:|---|---|---|---|---|---|",
        ]
    )
    for item in sheet_rows:
        gates_str = ", ".join(f"{k}={v}" for k, v in item["gate_results"].items()) or "-"
        ext_disp = (item["extracted_ans"] or "None").replace("|", "\\|").replace("\n", " ")[:48]
        md_lines.append(
            f"| `{item['audit_id']}` | `{item['problem_id']}` | `{item['family']}` | "
            f"{item['max_tokens']} | `{item['stratum']}` | `{item['parse_mode']}` | "
            f"`{item['outcome_grade']}` | `{item['is_outcome_correct']}` | `{gates_str}` | `{ext_disp}` |"
        )

    md_lines.extend(["", "## Detailed Inspection Items", ""])
    for item in sheet_rows:
        md_lines.extend(
            [
                f"### {item['audit_id']} — `{item['problem_id']}` (`{item['outcome_grade']}` / `{item['parse_mode']}`)",
                f"- **Family**: `{item['family']}` | **Budget**: `{item['max_tokens']}` | **Gen Tokens**: `{item['gen_tokens']}` | **Stop**: `{item['stop_reason']}`",
                f"- **Gold Answer**: `{json.dumps(item['gold_answer'], ensure_ascii=False)}`",
                f"- **Extracted Answer**: `{item['extracted_ans']}`",
                f"- **Gate Results**: `{json.dumps(item['gate_results'], ensure_ascii=False)}`",
                f"- **Verifier Decision**: `is_outcome_correct={item['is_outcome_correct']}`, `is_process_faithful={item['is_process_faithful']}`",
                "- **Prompt**:",
                "  ```text",
                *[f"  {ln}" for ln in _truncate_text(item["prompt"], 400).splitlines()],
                "  ```",
                "- **Model Output (Preview)**:",
                "  ```text",
                *[f"  {ln}" for ln in _truncate_text(item["raw_output"], 700).splitlines()],
                "  ```",
                "",
            ]
        )

    with preview_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md_lines))

    return {
        "total_source_rows": len(all_rows),
        "sampled_count": len(sheet_rows),
        "stratum_counts": dict(stratum_counts),
        "grade_counts": dict(grade_counts),
        "sheet_path": str(sheet_path),
        "preview_path": str(preview_path),
    }


def score_human_audit(
    audit_jsonl_path: Path,
    bad_case_path: Path,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    """Score a completed human audit JSONL via Layer 4 `audit_anti_all_reject`."""
    rows = read_jsonl(audit_jsonl_path)
    records: List[VerificationRecord] = []
    labels: List[bool] = []
    unlabeled: List[str] = []

    for row in rows:
        label = row.get("human_is_correct")
        if not isinstance(label, bool):
            unlabeled.append(str(row.get("audit_id") or row.get("problem_id")))
            continue
        records.append(VerificationRecord.from_dict(row["verification_record"]))
        labels.append(label)

    if unlabeled and not allow_partial:
        raise ValueError(
            f"{len(unlabeled)} items still have null/non-bool `human_is_correct` "
            f"(first 5: {unlabeled[:5]}). Fill all labels or pass --allow_partial."
        )

    result = audit_anti_all_reject(records, labels, bad_case_path)
    result["unlabeled_skipped"] = len(unlabeled)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare stratified 60-sample human audit sheet or score completed audit."
    )
    parser.add_argument(
        "--input_files",
        type=Path,
        nargs="*",
        default=[],
        help="Input b0_<dataset>_budget<B>.jsonl files for stratified sampling",
    )
    parser.add_argument(
        "--dataset_path",
        type=Path,
        default=None,
        help="Dataset JSONL (for prompts & gold answers in preview)",
    )
    parser.add_argument("--sample_size", type=int, default=60, help="Number of audit samples (default: 60)")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Output directory",
    )
    parser.add_argument(
        "--score_audit",
        type=Path,
        default=None,
        help="If set, score a human-annotated audit JSONL using Layer 4 audit_anti_all_reject",
    )
    parser.add_argument(
        "--bad_case_path",
        type=Path,
        default=None,
        help="Output path for bad_case_log.jsonl in --score_audit mode",
    )
    parser.add_argument(
        "--allow_partial",
        action="store_true",
        help="Allow scoring when some rows still have human_is_correct=null",
    )
    args = parser.parse_args(argv)

    if args.score_audit is not None:
        bad_path = args.bad_case_path or (args.output_dir / "bad_case_log.jsonl")
        res = score_human_audit(args.score_audit, bad_path, allow_partial=args.allow_partial)
        print("=" * 72)
        print("Layer 4 Anti-All-Reject Human Audit Result")
        print("=" * 72)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        print(
            f"Freeze Gate (Precision >= 0.95 & FNR <= 0.05): "
            f"{'PASS' if res['pass_freeze_gate'] else 'FAIL'}"
        )
        print("=" * 72)
        return 0 if res["pass_freeze_gate"] else 1

    if not args.input_files:
        parser.error("Either --input_files (export mode) or --score_audit (scoring mode) is required.")

    info = export_human_audit(
        input_files=args.input_files,
        dataset_path=args.dataset_path,
        sample_size=args.sample_size,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print("=" * 72)
    print("Human Audit Export Complete")
    print("=" * 72)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
