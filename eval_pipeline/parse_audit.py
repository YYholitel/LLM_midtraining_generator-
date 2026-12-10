"""Zero-GPU Bidirectional Parsing Audit & Strict-Decision Re-Scoring (Run 1 Stage B Closeout).

Direction 1 (Dataset -> Gold/Certificate):
  Verifies JSONL schema integrity, template_hash uniqueness, gold_answer SymPy parseability,
  and reference_solution STRONG_ACCEPT self-consistency.

Direction 2 (Saved Model Outputs -> Patched Verifier, zero GPU):
  Re-verifies saved raw_output JSONLs with the patched MathVerifier (strict `is_process_faithful`,
  `is_soft_accept`, 5-way `decision`, and LaTeX parsing fixes), compares before/after metrics,
  and exports `eval_pipeline/outputs/bidirectional_parse_audit.json`.

Usage:
    python -m eval_pipeline.parse_audit \
        --dataset_path eval_pipeline/outputs/dataset_in_domain_60_seed7777.jsonl \
        --output_files eval_pipeline/outputs/b0_in_domain_smoke60_budget1024.jsonl \
                       eval_pipeline/outputs/b0_in_domain_smoke60_budget2048.jsonl \
        --update_in_place
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from eval_pipeline.run_b0_eval import token_percentile, wilson_ci_95
from menv_v2.schemas import (
    VERIFIER_VERSION,
    Decision,
    OutcomeGrade,
    ParseMode,
    ProblemSpec,
    read_jsonl,
    write_jsonl,
)
from menv_v2.verifier import MathVerifier, parse_math_expr


def audit_dataset_forward(dataset_path: Path, verifier: MathVerifier) -> Dict[str, Any]:
    """Direction 1: Validate dataset JSONL schema, gold parsing, and certificate self-consistency."""
    problems = read_jsonl(dataset_path, cls=ProblemSpec)
    hashes = [p.template_hash for p in problems]
    unique_hashes = len(set(hashes))

    gold_parse_ok = 0
    cert_strong_accept = 0
    failures: List[Dict[str, Any]] = []

    for prob in problems:
        ga = prob.gold_answer
        gtype = ga["type"]
        var_name = ga.get("var", "x")
        if gtype == "integral":
            expr, err = parse_math_expr(ga["integrand"], var_names=(var_name,))
            g_ok = expr is not None
        else:
            g_ok = True
            err = None
            for e_str in ga.get("exprs", []):
                expr, e_err = parse_math_expr(e_str, var_names=(var_name,))
                if expr is None:
                    g_ok = False
                    err = e_err
                    break
        if g_ok:
            gold_parse_ok += 1
        else:
            failures.append({"problem_id": prob.problem_id, "stage": "gold_parse", "error": err})

        ref_sol = prob.certificate.get("reference_solution", "")
        rec = verifier.verify(prob, ref_sol, model_ckpt="gold_certificate", stop_reason="stop")
        if rec.decision == Decision.STRONG_ACCEPT.value:
            cert_strong_accept += 1
        else:
            failures.append(
                {
                    "problem_id": prob.problem_id,
                    "stage": "certificate_verify",
                    "decision": rec.decision,
                    "outcome_grade": rec.outcome_grade,
                    "gate_results": rec.gate_results,
                }
            )

    n = len(problems)
    return {
        "dataset_path": str(dataset_path),
        "total_problems": n,
        "unique_template_hashes": unique_hashes,
        "duplicate_hashes": n - unique_hashes,
        "gold_parse_ok": gold_parse_ok,
        "gold_parse_rate": round(gold_parse_ok / n, 4) if n else 0.0,
        "certificate_strong_accept": cert_strong_accept,
        "certificate_strong_accept_rate": round(cert_strong_accept / n, 4) if n else 0.0,
        "failures": failures,
    }


def audit_outputs_reverse(
    dataset_path: Path,
    output_files: Sequence[Path],
    verifier: MathVerifier,
    update_in_place: bool = False,
) -> Dict[str, Any]:
    """Direction 2: Zero-GPU re-verification & parsing audit of saved model outputs."""
    problems = read_jsonl(dataset_path, cls=ProblemSpec)
    prob_map = {p.problem_id: p for p in problems}

    per_file_reports: List[Dict[str, Any]] = []

    for fpath in output_files:
        rows = read_jsonl(fpath)
        updated_rows: List[Dict[str, Any]] = []
        decision_counts: Counter[str] = Counter()
        grade_counts: Counter[str] = Counter()
        parse_counts: Counter[str] = Counter()
        old_faithful_cnt = 0
        grade_changes: List[Dict[str, Any]] = []
        parse_anomalies: List[Dict[str, Any]] = []

        for row in rows:
            pid = row["problem_id"]
            prob = prob_map[pid]
            old_vr = row["verification_record"]
            if old_vr.get("is_process_faithful"):
                old_faithful_cnt += 1

            new_vr = verifier.verify(
                prob,
                row["raw_output"],
                model_ckpt=row["model_ckpt"],
                seed=int(row["seed"]),
                max_tokens=int(row["max_tokens"]),
                gen_tokens=int(row["gen_tokens"]),
                stop_reason=row["stop_reason"],
            )
            decision_counts[new_vr.decision] += 1
            grade_counts[new_vr.outcome_grade] += 1
            parse_counts[new_vr.parse_mode] += 1

            if old_vr.get("outcome_grade") != new_vr.outcome_grade or old_vr.get("parse_mode") != new_vr.parse_mode:
                grade_changes.append(
                    {
                        "problem_id": pid,
                        "old_parse_mode": old_vr.get("parse_mode"),
                        "new_parse_mode": new_vr.parse_mode,
                        "old_grade": old_vr.get("outcome_grade"),
                        "new_grade": new_vr.outcome_grade,
                        "new_extracted_ans": new_vr.extracted_ans,
                    }
                )

            if new_vr.outcome_grade == OutcomeGrade.FORMAT_FAIL.value or new_vr.parse_mode == ParseMode.FALLBACK_WARN.value:
                parse_anomalies.append(
                    {
                        "problem_id": pid,
                        "family": row.get("family"),
                        "parse_mode": new_vr.parse_mode,
                        "outcome_grade": new_vr.outcome_grade,
                        "decision": new_vr.decision,
                        "extracted_ans": new_vr.extracted_ans,
                        "error_detail": new_vr.error_detail,
                    }
                )

            new_row = dict(row)
            new_row["verification_record"] = new_vr.to_dict()
            updated_rows.append(new_row)

        if update_in_place:
            write_jsonl(updated_rows, fpath)

        n = len(rows)
        budget = rows[0]["max_tokens"] if rows else None
        token_counts = [int(row["gen_tokens"]) for row in rows]
        equiv_cnt = grade_counts[OutcomeGrade.EQUIV.value]
        strong_cnt = decision_counts[Decision.STRONG_ACCEPT.value]
        soft_cnt = decision_counts[Decision.SOFT_ACCEPT.value]

        per_file_reports.append(
            {
                "file": str(fpath),
                "budget": budget,
                "total": n,
                "P50_tokens": token_percentile(token_counts, 50),
                "P90_tokens": token_percentile(token_counts, 90),
                "equiv_count": equiv_cnt,
                "equiv_rate": round(equiv_cnt / n, 4) if n else 0.0,
                "equiv_wilson_95": list(wilson_ci_95(equiv_cnt, n)),
                "old_inflated_faithful_count": old_faithful_cnt,
                "strict_process_faithful_count": strong_cnt,
                "strict_process_faithful_rate": round(strong_cnt / n, 4) if n else 0.0,
                "strict_process_faithful_wilson_95": list(wilson_ci_95(strong_cnt, n)),
                "soft_accept_count": soft_cnt,
                "soft_accept_rate": round(soft_cnt / n, 4) if n else 0.0,
                "decision_distribution": {d.value: decision_counts[d.value] for d in Decision},
                "grade_distribution": {g.value: grade_counts[g.value] for g in OutcomeGrade},
                "parse_mode_distribution": {m.value: parse_counts[m.value] for m in ParseMode},
                "grade_or_parse_changes": grade_changes,
                "parse_anomalies": parse_anomalies,
            }
        )

    return {"per_budget": per_file_reports}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-GPU bidirectional parsing audit.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--output_files", type=Path, nargs="+", required=True)
    parser.add_argument("--update_in_place", action="store_true")
    parser.add_argument(
        "--report_path",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "bidirectional_parse_audit.json",
    )
    args = parser.parse_args(argv)

    verifier = MathVerifier(timeout_sec=2.0)
    fwd = audit_dataset_forward(args.dataset_path, verifier)
    rev = audit_outputs_reverse(
        args.dataset_path, args.output_files, verifier, update_in_place=args.update_in_place
    )

    report = {
        "verifier_version": VERIFIER_VERSION,
        "zero_gpu_rerun": True,
        "forward_dataset_audit": fwd,
        "reverse_output_audit": rev,
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    with args.report_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 96)
    print(f"Bidirectional Parse Audit ({VERIFIER_VERSION} | Zero GPU Re-run)")
    print("=" * 96)
    print(
        f"[Forward Dataset] N={fwd['total_problems']} | unique_hashes={fwd['unique_template_hashes']} | "
        f"gold_parse={fwd['gold_parse_ok']}/{fwd['total_problems']} | "
        f"cert_STRONG_ACCEPT={fwd['certificate_strong_accept']}/{fwd['total_problems']}"
    )
    print(
        "\n| Budget | N | EQUIV (95% CI) | Strict Faithful / STRONG_ACCEPT (95% CI) | "
        "SOFT_ACCEPT | PROCESS_REJ | MATH_REJ | INFRA_REJ | P50_tokens | P90_tokens | Old Inflated Faithful | Changes |"
    )
    print("|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in rev["per_budget"]:
        dd = b["decision_distribution"]
        eq_ci = b["equiv_wilson_95"]
        sf_ci = b["strict_process_faithful_wilson_95"]
        print(
            f"| {b['budget']} | {b['total']} | "
            f"{b['equiv_rate']*100:.2f}% [{eq_ci[0]*100:.1f}%, {eq_ci[1]*100:.1f}%] | "
            f"{b['strict_process_faithful_rate']*100:.2f}% [{sf_ci[0]*100:.1f}%, {sf_ci[1]*100:.1f}%] | "
            f"{dd['SOFT_ACCEPT']} | {dd['PROCESS_REJECT']} | {dd['MATH_REJECT']} | "
            f"{dd['INFRA_REJECT']} | {b['P50_tokens']:.1f} | {b['P90_tokens']:.1f} | "
            f"{b['old_inflated_faithful_count']}/{b['total']} | "
            f"{len(b['grade_or_parse_changes'])} |"
        )
    print("=" * 96)
    print(f"Audit report saved to: {args.report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
