"""Audit conditional B0 error rates using saved outputs and the current verifier."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from eval_pipeline.run_b0_eval import wilson_ci_95
from menv_v2.schemas import ProblemSpec, read_jsonl
from menv_v2.verifier import MathVerifier

OUTPUTS = Path(__file__).resolve().parent / "outputs"
KEY_GATE = {
    "transcendental_sub_integral": "gate_sub_def",
    "domain_constrained_eq": "gate_domain_constraint",
    "parametric_simplification": "gate_sign_condition",
}


def fisher_two_sided(a, b, c, d):
    row, other, errors = a+b, c+d, a+c
    if not row or not other:
        return None
    observed = math.comb(row, a) * math.comb(other, errors-a)
    weights = (math.comb(row, k)*math.comb(other, errors-k)
               for k in range(max(0, errors-other), min(row, errors)+1))
    return sum(weight for weight in weights if weight <= observed) / math.comb(row+other, errors)


def compare(rows, family_b=False):
    if family_b:
        rows = [r for r in rows if r["family"] == "domain_constrained_eq"]
    groups = {"Gate_SKIP": [], "Gate_PASS": []}
    for row in rows:
        status = row["gate_status"]
        if status not in {"PASS", "FAIL", "NOT_FOUND"}:
            raise ValueError(f"Unexpected gate status for {row['problem_id']}: {status!r}")
        groups["Gate_PASS" if status == "PASS" else "Gate_SKIP"].append(row)
    results = {}
    for label, items in groups.items():
        errors = sum(r["outcome_grade"] in {"EXTRA", "PARTIAL"} if family_b else r["decision"] == "MATH_REJECT"
                     for r in items)
        results[label] = {"errors": errors, "n": len(items),
                          "rate": errors / len(items) if items else None,
                          "ci": wilson_ci_95(errors, len(items)) if items else None,
                          "gate_statuses": dict(Counter(r["gate_status"] for r in items)),
                          "grades": dict(Counter(r["outcome_grade"] for r in items))}
    a, b = results["Gate_SKIP"], results["Gate_PASS"]
    return {**results, "fisher_p": fisher_two_sided(a["errors"], a["n"]-a["errors"], b["errors"], b["n"]-b["errors"])}


def read_and_verify(paths, dataset_paths):
    problems = {}
    for path in dataset_paths:
        for problem in read_jsonl(path, cls=ProblemSpec):
            if problem.problem_id in problems and problems[problem.problem_id] != problem:
                raise ValueError(f"Conflicting problem spec for {problem.problem_id}")
            problems[problem.problem_id] = problem
    verifier = MathVerifier()
    seen = set()
    rows, source_counts = [], []
    for path in paths:
        source = read_jsonl(path)
        added = 0
        for raw in source:
            pid = raw["problem_id"]
            identity = tuple(raw.get(k) for k in ("problem_id", "template_hash", "model_ckpt", "seed", "backend",
                                                  "max_tokens", "gen_tokens", "temperature", "top_p",
                                                  "stop_reason", "raw_output"))
            if identity in seen:
                continue
            seen.add(identity)
            added += 1
            problem = problems[pid]
            if raw.get("template_hash") != problem.template_hash:
                raise ValueError(f"Template mismatch for {pid}: {path}")
            record = verifier.verify(
                problem, raw["raw_output"], model_ckpt=raw["model_ckpt"], seed=int(raw["seed"]),
                max_tokens=int(raw["max_tokens"]), gen_tokens=int(raw["gen_tokens"]), stop_reason=raw["stop_reason"],
            )
            rows.append({"problem_id": pid, "family": problem.family, "budget": record.max_tokens,
                         "raw_output": raw["raw_output"], "outcome_grade": record.outcome_grade,
                         "decision": record.decision, "gate_status": record.gate_results[KEY_GATE[problem.family]],
                         "gold": problem.gold_answer, "extracted_ans": record.extracted_ans})
        source_counts.append({"file": str(path), "rows": len(source), "added": added, "duplicates": len(source)-added})
    return rows, source_counts


EXAMPLES = [
    (1024, "menv2_C_008_cd587a64",
     "未把第二象限的符号用于开方。这里 cos(x)<0，第一项应为 −cos(x)，终式应为 −2cos(x)。",
     ("So, the expression becomes:", "Final answer:")),
    (2048, "menv2_C_005_83420248",
     "先去根号，随后把第四象限的两个三角函数都误判为负，最终保留了错误的 sin(x) 系数。"
     "实际 cos(x)>0、sin(x)<0，正确结果为 −cos(x)−4sin(x)。",
     ("This gives us:", "The final simplified expression")),
    (2048, "menv2_A_019_9878fa6a",
     "写出了换元，但未校验展开与微分代换。展开 1−cos²(u) 时第二项符号反了，"
     "随后换 w=cos(u) 时也没有正确处理 dw。正确原函数为 −sin⁶(2x−1)/3+C。",
     ("Use the identity", "Use the identity \\(\\sin^2(u) = 1 - \\cos^2(u) = 1 - w^2")),
]


def render(rows, source_counts, tables):
    lines = [
        "# B0 关键 Gate 与条件错误率的离线归因", "",
        f"共 {len(rows)} 条不同生成，排除 {sum(r['decision'] == 'INFRA_REJECT' for r in rows)} 条 INFRA_REJECT。",
        "关键 Gate 为 A 换元声明、B 定义域、C 符号判断。PASS 进显式组，"
        "NOT_FOUND 和 FAIL 进未检组。Gate 结果来自文本匹配，可能漏掉已写出的合法推导。", "",
        "| 来源 | 读取 | 纳入 | 重复 |", "|---|---:|---:|---:|",
    ]
    for s in source_counts:
        lines.append(f"| {s['file']} | {s['rows']} | {s['added']} | {s['duplicates']} |")
    lines += ["", "| 预算 | 终点 | Gate_SKIP（95% Wilson CI） | Gate_PASS（95% Wilson CI） | 双侧 Fisher p |",
              "|---|---|---|---|---:|"]
    for table in tables:
        cells = []
        for label in ("Gate_SKIP", "Gate_PASS"):
            c = table[label]
            if c["n"]:
                lo, hi = c["ci"]
                cells.append(f"{c['errors']}/{c['n']} = {c['rate']:.1%} [{lo:.1%}, {hi:.1%}]")
            else:
                cells.append("无样本")
        p = table["fisher_p"]
        lines.append(f"| {table['budget']} | {table['endpoint']} | {cells[0]} | {cells[1]} | "
                     + ("NA" if p is None else f"{p:.4g}") + " |")
    lines += ["", "两档预算对同一批题重复评估，合并 Fisher p 值作探索性描述。"
              "各预算的错误率差异还可能受题型和题目难度影响。", "", "## 原文摘录与逐条核对", "",
              "现有两档没有 EXTRA 样本。下列三条 WRONG 记录包含跳过符号判断、"
              "误判符号或未校验换元。它们分别按原文标注具体错误。", ""]
    keyed = {(r["budget"], r["problem_id"]): r for r in rows}
    for budget, pid, reading, (start, end) in EXAMPLES:
        row = keyed.get((budget, pid))
        if not row:
            continue
        body = row["raw_output"]
        start_at = body.find(start)
        end_at = body.find(end, start_at+len(start)) if start_at >= 0 else -1
        excerpt = body[start_at:end_at].rstrip() if 0 <= start_at < end_at else body
        lines += [f"### {pid} / {budget}", "",
                  f"{row['gate_status']} / {row['outcome_grade']}。{reading}", "",
                  "~~~text", excerpt, "~~~", ""]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path)
    parser.add_argument("--datasets", nargs="+", type=Path,
                        default=[OUTPUTS / "dataset_in_domain_60_seed7777.jsonl"])
    parser.add_argument("--report", type=Path, default=OUTPUTS / "skip_error_attribution.md")
    args = parser.parse_args()
    paths = args.inputs
    if paths is None:
        paths = sorted(OUTPUTS.glob("b0_in_domain_smoke60_budget*.jsonl"))
        paths += sorted((OUTPUTS / "skip_exp" / "remote_b0").glob("b0_in_domain_smoke60_budget*.jsonl"))
    if not paths:
        raise ValueError("No B0 generation files found")
    rows, source_counts = read_and_verify(paths, args.datasets)
    eligible = [r for r in rows if r["decision"] != "INFRA_REJECT"]
    tables = []
    for budget in [*sorted({r["budget"] for r in rows}), "合并"]:
        cohort = [r for r in eligible if budget == "合并" or r["budget"] == budget]
        for family_b in (False, True):
            tables.append({"budget": budget, "endpoint": "Family B EXTRA/PARTIAL" if family_b else "MATH_REJECT",
                           **compare(cohort, family_b)})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(rows, source_counts, tables), encoding="utf-8")
    args.report.with_suffix(".json").write_text(
        json.dumps({"sources": source_counts, "counts": tables}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{len(rows)} unique outputs, {len(eligible)} eligible. {args.report}")


if __name__ == "__main__":
    main()
