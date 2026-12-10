"""Generate synthetic MENV-v2 problems and verify every reference solution on CPU."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from menv_v2.generators import FAMILY_GENERATORS, generate_all_families
from menv_v2.schemas import Decision, GateStatus, ParseMode, OutcomeGrade, write_jsonl
from menv_v2.verifier import MathVerifier


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SEED = 2026
N_PER_FAMILY = 200


def diagnose(record: dict[str, Any] | None, exception: dict[str, str] | None) -> str:
    if exception:
        return f"Verifier exception: {exception['type']}: {exception['message']}"
    assert record is not None
    if record["parse_mode"] != ParseMode.STRICT.value:
        return f"Reference answer extraction failed: {record['parse_mode']}; {record['error_detail']}"
    if record["outcome_grade"] != OutcomeGrade.EQUIV.value:
        return f"Reference outcome failed equivalence: {record['outcome_grade']}; {record['error_detail']}"
    failed = [g for g, s in record["gate_results"].items() if s == GateStatus.FAIL.value]
    missing = [g for g, s in record["gate_results"].items() if s == GateStatus.NOT_FOUND.value]
    if failed:
        return f"Reference process has FAIL gates: {failed}; {record['error_detail']}"
    if missing:
        return f"Reference process gates not detected: {missing}; {record['error_detail']}"
    return f"Unexpected admission: {record['accept']}; {record['error_detail']}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-family", type=int, default=N_PER_FAMILY)
    args = parser.parse_args()
    n_per_family = args.n_per_family
    if n_per_family < 1:
        parser.error("--n-per-family must be positive")
    total = n_per_family * len(FAMILY_GENERATORS)
    prefix = f"generated_{total}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating {total} problems ({n_per_family} per family, seed={SEED})", flush=True)
    problems = generate_all_families(n_per_family=n_per_family, seed=SEED)
    if len(problems) != total:
        raise ValueError(f"Expected {total} problems, got {len(problems)}")
    write_jsonl(problems, OUTPUT_DIR / f"{prefix}_problems_seed{SEED}.jsonl")
    hashes = [p.template_hash for p in problems]
    verifier = MathVerifier(timeout_sec=2.0)
    records: list[dict[str, Any]] = []
    bad_cases: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    family_passed: Counter[str] = Counter()
    decisions: Counter[str] = Counter()

    for problem in problems:
        family_counts[problem.family] += 1
        ref = problem.certificate["reference_solution"]
        exception = None
        record = None
        try:
            verified = verifier.verify(
                problem, ref, model_ckpt="gold_certificate", seed=SEED,
                max_tokens=2048, gen_tokens=len(ref.split()), stop_reason="stop",
            )
            record = verified.to_dict()
            decisions[verified.decision] += 1
        except Exception as exc:
            exception = {"type": type(exc).__name__, "message": str(exc)}
        passed = bool(
            record and record["parse_mode"] == ParseMode.STRICT.value
            and record["outcome_grade"] == OutcomeGrade.EQUIV.value
            and record["accept"] and record["is_process_faithful"]
            and all(status == GateStatus.PASS.value for status in record["gate_results"].values())
        )
        if passed:
            family_passed[problem.family] += 1
        item = {
            "problem_id": problem.problem_id, "family": problem.family,
            "subtype": problem.certificate.get("subtype"),
            "template_hash": problem.template_hash, "passed": passed,
            "verification_record": record, "exception": exception,
        }
        records.append(item)
        if not passed:
            bad_cases.append({
                **item, "prompt": problem.prompt, "gold_answer": problem.gold_answer,
                "reference_solution": ref, "diagnosis": diagnose(record, exception),
            })
        if family_counts[problem.family] == n_per_family:
            print(
                f"Verified {problem.family}: {family_passed[problem.family]}/{n_per_family} strict passes",
                flush=True,
            )

    write_jsonl(records, OUTPUT_DIR / f"{prefix}_verification.jsonl")
    write_jsonl(bad_cases, OUTPUT_DIR / f"{prefix}_bad_cases.jsonl")
    summary = {
        "seed": SEED, "n_per_family": n_per_family, "total": len(problems),
        "passed": sum(family_passed.values()), "bad_cases": len(bad_cases),
        "unique_template_hashes": len(set(hashes)),
        "duplicate_template_hashes": len(hashes) - len(set(hashes)),
        "per_family": {
            family: {"total": family_counts[family], "passed": family_passed[family],
                     "bad_cases": family_counts[family] - family_passed[family]}
            for family in FAMILY_GENERATORS
        },
        "decision_distribution": dict(decisions),
    }
    (OUTPUT_DIR / f"{prefix}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        f"# {total} 题扩量生成与参考解判分", "",
        f"沿用 60 题验收范式，使用 seed={SEED}，每题型 {n_per_family} 题，全部在 CPU 上判分。", "",
        "| 题型 | 总数 | STRONG_ACCEPT 自洽 | Bad cases |", "|---|---:|---:|---:|",
    ]
    for family, counts in summary["per_family"].items():
        lines.append(f"| {family} | {counts['total']} | {counts['passed']} | {counts['bad_cases']} |")
    lines.extend([
        f"| 总计 | {total} | {summary['passed']} | {len(bad_cases)} |", "",
        f"共有 {summary['unique_template_hashes']}/{total} 个不同的模板哈希。", "",
        "## Bad case 逐条分析", "",
    ])
    if not bad_cases:
        lines.append(f"{total} 条参考解均为 STRICT / EQUIV / 全 Gate PASS / STRONG_ACCEPT，共 0 条 bad case。")
    for index, case in enumerate(bad_cases, 1):
        lines.extend([
            f"### {index}. `{case['problem_id']}`", "",
            f"题型：`{case['family']}`；子型：`{case['subtype']}`。", "",
            f"诊断：{case['diagnosis']}", "",
            f"裁决记录：`{json.dumps(case['verification_record'], ensure_ascii=False)}`", "",
            "题目：", "```text", case["prompt"], "```", "",
            "参考解：", "```text", case["reference_solution"], "```", "",
        ])
    report_path = OUTPUT_DIR / f"{prefix}_bad_case_analysis.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Bad case analysis: {report_path}")
    return 0 if not bad_cases and summary["duplicate_template_hashes"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
