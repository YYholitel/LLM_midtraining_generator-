"""Analyze frozen three-arm outputs and screen integral errors without model inference."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
from collections import Counter
from pathlib import Path
from statistics import median

import sympy as sp

from menv_v2.schemas import read_jsonl
from menv_v2.verifier import extract_all_boxed, grade_outcome_layer2


OUT = Path(__file__).resolve().parent / "outputs"
ARMS = ("B0_raw", "B0_auto_cue", "B0_structured_cue")
FAMILIES = {
    "transcendental_sub_integral": "A",
    "domain_constrained_eq": "B",
    "parametric_simplification": "C",
}
FOCUS = ("WRONG", "EMPTY", "TRUNCATED")
POINTS = (-1.73, -1.09, -0.57, 0.31, 0.83, 1.41, 2.17)
X = sp.Symbol("x", real=True)
FUNCTIONS = {
    f.__name__: f for f in
    (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc, sp.sinh, sp.cosh, sp.tanh,
     sp.asin, sp.acos, sp.atan, sp.log, sp.exp, sp.sqrt, sp.Abs, sp.sign)
}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def parse_saved_expression(source: str) -> sp.Expr:
    """Convert stored symbolic text using a small arithmetic grammar, without Python eval."""
    tree = ast.parse(source, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 300:
        raise ValueError("expression too long for the diagnostic")

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value) or abs(node.value) > 1e24:
                raise ValueError("out-of-range literal")
            return sp.sympify(node.value)
        if isinstance(node, ast.Name) and not node.id.startswith("_"):
            return {"x": X, "E": sp.E, "pi": sp.pi, "I": sp.I}.get(node.id, sp.Symbol(node.id, real=True))
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = convert(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left, right = convert(node.left), convert(node.right)
            if type(node.op) in OPERATORS:
                return OPERATORS[type(node.op)](left, right)
            if isinstance(node.op, ast.Pow):
                if right.is_Integer and abs(right) > 1000:
                    raise ValueError("out-of-range exponent")
                return left ** right
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS and not node.keywords and 1 <= len(node.args) <= 2):
            return FUNCTIONS[node.func.id](*(convert(arg) for arg in node.args))
        raise ValueError(f"unsupported symbolic form: {type(node).__name__}")

    return convert(tree.body)


def ratio_screen(prediction: str | None, integrand: str) -> dict:
    if prediction is None:
        return {"status": "unresolved", "reason": "no saved parsed prediction"}
    try:
        derivative = sp.diff(parse_saved_expression(prediction), X)
        target = parse_saved_expression(integrand)
        if derivative == 0:
            return {"status": "zero_derivative", "ratio": 0}
        if (derivative.free_symbols | target.free_symbols) - {X}:
            return {"status": "unresolved", "reason": "additional free symbols"}
        evaluate = sp.lambdify(X, (derivative, target), modules="math")
    except (ValueError, SyntaxError, TypeError, ArithmeticError, NotImplementedError) as exc:
        return {"status": "unresolved", "reason": type(exc).__name__}

    ratios = []
    for point in POINTS:
        try:
            observed, expected = evaluate(point)
            if math.isfinite(observed) and math.isfinite(expected) and abs(expected) > 1e-10:
                ratio = observed / expected
                if math.isfinite(ratio):
                    ratios.append(ratio)
        except (ArithmeticError, ValueError, TypeError, NameError):
            continue  # This probe is outside the domain or numerically uninformative.
    if len(ratios) < 4:
        return {"status": "unresolved", "reason": "fewer than four usable probes", "probes": len(ratios)}
    center = median(ratios)

    def close(a, b):
        return math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-7)

    if not all(close(ratio, center) for ratio in ratios):
        return {"status": "varying_ratio", "probes": len(ratios)}
    if close(center, -1):
        status = "sign_flip"
    elif close(center, 1) or close(center, 0):
        status = "near_1_or_0_review"
    else:
        status = "other_scalar"
    return {"status": status, "probes": len(ratios), "ratio": center}


def label(row):
    vr = row["verification_record"]
    return "PROCESS_FAIL" if vr["reject_tag"] == "PROCESS_FAIL" else vr["outcome_grade"]


def published_jsonl_bytes(path: Path) -> bytes:
    """Use the LF encoding of the published JSONL, regardless of checkout settings."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def main():
    dataset = OUT / "generated_3000_problems_seed2026.jsonl"
    problems = read_jsonl(dataset)
    by_id = {p["problem_id"]: p for p in problems}
    if len(problems) != 3000 or len(by_id) != 3000 or Counter(p["family"] for p in problems) != dict.fromkeys(FAMILIES, 1000):
        raise ValueError("Expected 3000 unique problems, 1000 per family")
    metrics = {}
    arm_rows = {}
    by_type = Counter()
    subtype_counts = Counter()
    screens = []
    empty_gates = {}
    boxed_truncations = []
    dataset_bytes = published_jsonl_bytes(dataset)
    hashes = {dataset.name: hashlib.sha256(dataset_bytes).hexdigest()}
    manifest = json.loads((OUT / "real_3000" / "inference_manifest.json").read_text(encoding="utf-8"))
    if hashes[dataset.name] != manifest["dataset_sha256"]:
        raise ValueError("The 3000-problem input differs from the frozen inference manifest")
    for arm in ARMS:
        raw = OUT / "real_3000" / f"{arm}_raw.jsonl"
        verified = OUT / "real_3000" / f"{arm}_verified.jsonl"
        rows = read_jsonl(verified)
        raw_rows = read_jsonl(raw)
        if len(rows) != 3000 or {r["problem_id"] for r in rows} != by_id.keys():
            raise ValueError(f"Incomplete or duplicate records for {arm}")
        if any({k: v for k, v in row.items() if k != "verification_record"} != r
               for row, r in zip(rows, raw_rows, strict=True)):
            raise ValueError(f"Raw and verified records differ for {arm}")
        arm_rows[arm] = {r["problem_id"]: r for r in rows}
        raw_bytes = published_jsonl_bytes(raw)
        metrics[arm] = {
            "rows": len(rows), "raw_bytes": len(raw_bytes),
            "budget_tokens": sum(r["gen_tokens"] for r in rows),
            "continuation_tokens": sum(r["continuation_tokens"] for r in rows),
            "cue_tokens": sum(r["cue_tokens"] for r in rows),
            "outcomes": dict(Counter(label(r) for r in rows)),
        }
        hashes[raw.name] = hashlib.sha256(raw_bytes).hexdigest()
        hashes[verified.name] = hashlib.sha256(published_jsonl_bytes(verified)).hexdigest()
        for row in rows:
            pid = row["problem_id"]
            problem = by_id[pid]
            family = FAMILIES[problem["family"]]
            subtype = problem["certificate"]["subtype"]
            grade = label(row)
            by_type[family, arm, grade] += 1
            subtype_counts[subtype, arm, grade] += 1
            rec = row["verification_record"]
            if grade == "WRONG" and family == "A":
                detail = (rec.get("error_detail") or {}).get("layer2", {})
                screened = ratio_screen(detail.get("pred_parsed"), problem["gold_answer"]["integrand"])
                screens.append({"arm": arm, "problem_id": pid, "subtype": subtype, **screened})
            if grade == "EMPTY":
                if family != "B" or rec["extracted_ans"] not in {r"\emptyset", r"\varnothing"}:
                    raise ValueError(f"Unexpected empty-set source: {pid}")
                if not problem["gold_answer"]["exprs"]:
                    raise ValueError(f"EMPTY case has no valid gold roots: {pid}")
                empty_gates.setdefault(arm, Counter())[rec["gate_results"]["gate_domain_constraint"]] += 1
            if grade == "TRUNCATED":
                if row["stop_reason"] != "length" or row["gen_tokens"] != row["max_tokens"]:
                    raise ValueError(f"Inconsistent truncation record: {pid}")
                boxes = extract_all_boxed(row["raw_output"])
                if boxes:
                    grade_if_complete, _, _ = grade_outcome_layer2(boxes[-1], problem["gold_answer"])
                    boxed_truncations.append({
                        "arm": arm, "problem_id": pid, "boxed_answer": boxes[-1],
                        "outcome_if_last_box_scored": grade_if_complete,
                    })
        print(f"Audited {arm}: {len(rows)} matched outputs", flush=True)

    def compare(cue_arm, family, kind):
        base, cue = arm_rows["B0_raw"], arm_rows[cue_arm]
        selected = [pid for pid in base if family is None or FAMILIES[by_id[pid]["family"]] == family]
        from_error = [pid for pid in selected if label(base[pid]) == kind]
        return {
            "raw_count": len(from_error),
            "raw_error_to_cue_outcomes": dict(Counter(label(cue[pid]) for pid in from_error)),
            "new_errors": sum(label(base[pid]) != kind and label(cue[pid]) == kind for pid in selected),
        }

    result = {
        "dataset": {"rows": len(by_id), "bytes": len(dataset_bytes)},
        "per_arm": metrics,
        "family_counts": [{"family": f, "arm": a, "outcome": g, "count": n}
                          for (f, a, g), n in sorted(by_type.items())],
        "subtype_counts": [{"subtype": s, "arm": a, "outcome": g, "count": n}
                           for (s, a, g), n in sorted(subtype_counts.items())],
        "integral_wrong_screen": {
            "points": POINTS, "summary_by_arm": {
                a: dict(Counter(row["status"] for row in screens if row["arm"] == a)) for a in ARMS
            }, "rows": screens,
        },
        "empty_domain_gates_by_arm": {a: dict(counts) for a, counts in empty_gates.items()},
        "truncated_closed_boxes": boxed_truncations,
        "paired_against_raw": {
            a: {f or "all": {k: compare(a, f, k) for k in FOCUS}
                for f in (None, *FAMILIES.values())} for a in ARMS[1:]
        },
        "input_sha256": hashes,
    }
    path = OUT / "real_3000_bad_case_analysis.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
