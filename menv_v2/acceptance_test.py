"""Automated acceptance test suite for MENV-v2 (Run 1 - Stage A).

Run via:
    python -m menv_v2.acceptance_test

Produces:
    menv_v2/reports/acceptance_report.json
    menv_v2/reports/bad_case_log.jsonl
    menv_v2/reports/generated_60_problems.jsonl
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import sympy as sp

from .generators import FAMILY_GENERATORS, generate_all_families
from .schemas import (
    VERIFIER_VERSION,
    Decision,
    GateStatus,
    OutcomeGrade,
    ParseMode,
    ProblemSpec,
    VerificationRecord,
    write_jsonl,
)
from .verifier import (
    MathVerifier,
    SymPyTimeoutError,
    audit_anti_all_reject,
    is_expr_zero,
)

REPORT_DIR = Path(__file__).resolve().parent / "reports"
REPORT_PATH = REPORT_DIR / "acceptance_report.json"
BAD_CASE_PATH = REPORT_DIR / "bad_case_log.jsonl"
PROBLEMS_PATH = REPORT_DIR / "generated_60_problems.jsonl"


def run_generation_acceptance(
    verifier: MathVerifier,
    n_per_family: int = 20,
    seed: int = 2026,
) -> Tuple[List[ProblemSpec], Dict[str, Any]]:
    """Part 1: Generate 60 problems (20/family), check uniqueness and self-consistency."""
    problems = generate_all_families(n_per_family=n_per_family, seed=seed)
    write_jsonl(problems, PROBLEMS_PATH)

    hashes = [p.template_hash for p in problems]
    unique_hashes = set(hashes)
    duplicate_count = len(hashes) - len(unique_hashes)

    per_family: Dict[str, Dict[str, Any]] = {}
    failures: List[Dict[str, Any]] = []
    total_passed = 0

    for fam in FAMILY_GENERATORS.keys():
        fam_probs = [p for p in problems if p.family == fam]
        fam_passed = 0
        fam_gate_passed = 0
        for prob in fam_probs:
            ref_sol = prob.certificate["reference_solution"]
            rec = verifier.verify(
                prob,
                ref_sol,
                model_ckpt="gold_certificate",
                seed=seed,
                max_tokens=2048,
                gen_tokens=len(ref_sol.split()),
                stop_reason="stop",
            )
            all_gates_pass = all(
                st == GateStatus.PASS.value for st in rec.gate_results.values()
            )
            ok = (
                rec.parse_mode == ParseMode.STRICT.value
                and rec.outcome_grade == OutcomeGrade.EQUIV.value
                and rec.is_outcome_correct
                and rec.is_process_faithful
                and not rec.is_soft_accept
                and rec.decision == Decision.STRONG_ACCEPT.value
                and all_gates_pass
            )
            if ok:
                fam_passed += 1
                fam_gate_passed += 1
                total_passed += 1
            else:
                failures.append(
                    {
                        "problem_id": prob.problem_id,
                        "family": prob.family,
                        "subtype": prob.certificate.get("subtype"),
                        "parse_mode": rec.parse_mode,
                        "outcome_grade": rec.outcome_grade,
                        "gate_results": rec.gate_results,
                        "extracted_ans": rec.extracted_ans,
                        "error_detail": rec.error_detail,
                    }
                )
        per_family[fam] = {
            "total": len(fam_probs),
            "passed": fam_passed,
            "pass_rate": round(fam_passed / len(fam_probs), 4) if fam_probs else 0.0,
            "all_gates_passed": fam_gate_passed,
        }

    overall_rate = total_passed / len(problems) if problems else 0.0
    summary = {
        "total_problems": len(problems),
        "total_passed": total_passed,
        "overall_pass_rate": round(overall_rate, 4),
        "unique_template_hashes": len(unique_hashes),
        "duplicate_template_hashes": duplicate_count,
        "meets_95pct_redline": overall_rate >= 0.95 and duplicate_count == 0,
        "per_family": per_family,
        "failures": failures,
    }
    return problems, summary


def _run_case(
    name: str,
    family: str,
    fn,
) -> Dict[str, Any]:
    try:
        detail = fn()
        return {"name": name, "family": family, "passed": True, "detail": detail}
    except AssertionError as exc:
        return {"name": name, "family": family, "passed": False, "error": f"AssertionError: {exc}"}
    except Exception as exc:
        return {"name": name, "family": family, "passed": False, "error": f"{type(exc).__name__}: {exc}"}


def run_adversarial_tests(
    problems: List[ProblemSpec],
    verifier: MathVerifier,
) -> Dict[str, Any]:
    """Part 2: Run >=6 adversarial unit tests per family + Layer 4 & timeout fallback tests."""
    prob_a = next(p for p in problems if p.family == "transcendental_sub_integral")
    prob_b_multi = next(
        p
        for p in problems
        if p.family == "domain_constrained_eq"
        and p.certificate.get("subtype") == "multi_root_rational"
    )
    prob_b_rad = next(
        p
        for p in problems
        if p.family == "domain_constrained_eq"
        and p.certificate.get("subtype") == "radical_linear"
    )
    prob_c = next(p for p in problems if p.family == "parametric_simplification")

    cases: List[Dict[str, Any]] = []
    audit_records: List[VerificationRecord] = []
    audit_labels: List[bool] = []

    # ------------------------------------------------------------------
    # Family A: transcendental_sub_integral (6 adversarial cases)
    # ------------------------------------------------------------------
    antideriv_a = sp.sympify(prob_a.gold_answer["antiderivative"])
    antideriv_a_latex = sp.latex(antideriv_a)

    def a_1_equiv_alt_form() -> Dict[str, Any]:
        # Different equivalent form: shifted by constant + 42, no "+ C", rewritten as 2*(F)/2
        alt_latex = f"\\frac{{2\\left({antideriv_a_latex}\\right)}}{{2}} + 42"
        out = f"By direct integration we get \\boxed{{{alt_latex}}}."
        rec = verifier.verify(prob_a, out, model_ckpt="adv_A1")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.parse_mode == ParseMode.STRICT.value, rec.parse_mode
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        return {"outcome_grade": rec.outcome_grade, "parse_mode": rec.parse_mode}

    def a_2_wrong_missing_factor() -> Dict[str, Any]:
        # Missing coefficient factor (2 * antiderivative) -> WRONG
        wrong_latex = sp.latex(2 * antideriv_a)
        out = f"Final Answer: ${wrong_latex} + C$"
        rec = verifier.verify(prob_a, out, model_ckpt="adv_A2")
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.outcome_grade == OutcomeGrade.WRONG.value, rec.outcome_grade
        assert rec.is_outcome_correct is False
        return {"outcome_grade": rec.outcome_grade}

    def a_3_extra_spurious_term() -> Dict[str, Any]:
        # Adds spurious non-constant term + x -> WRONG
        extra_latex = sp.latex(antideriv_a + sp.Symbol("x"))
        out = f"Therefore \\boxed{{{extra_latex} + C}}."
        rec = verifier.verify(prob_a, out, model_ckpt="adv_A3")
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.outcome_grade == OutcomeGrade.WRONG.value, rec.outcome_grade
        assert rec.is_outcome_correct is False
        return {"outcome_grade": rec.outcome_grade}

    def a_4_alt_path_not_found() -> Dict[str, Any]:
        # Valid reverse chain rule without u-substitution -> gates NOT_FOUND, outcome EQUIV,
        # strict is_process_faithful=False, is_soft_accept=True, decision=SOFT_ACCEPT
        out = (
            "Recognizing the integrand as an exact derivative via the reverse chain rule, "
            f"the antiderivative is immediately \\boxed{{{antideriv_a_latex} + C}}."
        )
        rec = verifier.verify(prob_a, out, model_ckpt="adv_A4")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        assert rec.is_process_faithful is False
        assert rec.is_soft_accept is True
        assert rec.decision == Decision.SOFT_ACCEPT.value, rec.decision
        assert rec.accept is True and rec.has_not_found_gate is True and rec.reject_tag == "NONE"
        assert rec.gate_results["gate_sub_def"] == GateStatus.NOT_FOUND.value, rec.gate_results
        assert rec.gate_results["gate_transformed_integrand"] == GateStatus.NOT_FOUND.value, rec.gate_results
        return {"outcome_grade": rec.outcome_grade, "decision": rec.decision, "gate_results": rec.gate_results}

    def a_5_missing_boxed_fallback() -> Dict[str, Any]:
        # No \boxed{} and no Final Answer: -> fallback_warn + EQUIV
        out = f"Applying the chain rule in reverse.\nTherefore, {antideriv_a_latex} + C"
        rec = verifier.verify(prob_a, out, model_ckpt="adv_A5")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.parse_mode == ParseMode.FALLBACK_WARN.value, rec.parse_mode
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        return {"parse_mode": rec.parse_mode, "outcome_grade": rec.outcome_grade}

    def a_6_truncated_length() -> Dict[str, Any]:
        out = f"Let u = ... \\boxed{{{antideriv_a_latex}}}"
        rec = verifier.verify(prob_a, out, model_ckpt="adv_A6", stop_reason="length", gen_tokens=2048)
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.parse_mode == ParseMode.TRUNCATED.value, rec.parse_mode
        assert rec.outcome_grade == OutcomeGrade.TRUNCATED.value, rec.outcome_grade
        assert rec.is_outcome_correct is False
        return {"parse_mode": rec.parse_mode, "outcome_grade": rec.outcome_grade}

    cases.append(_run_case("A1_equiv_alt_form", "transcendental_sub_integral", a_1_equiv_alt_form))
    cases.append(_run_case("A2_wrong_missing_factor", "transcendental_sub_integral", a_2_wrong_missing_factor))
    cases.append(_run_case("A3_extra_spurious_term", "transcendental_sub_integral", a_3_extra_spurious_term))
    cases.append(_run_case("A4_alt_path_not_found_equiv", "transcendental_sub_integral", a_4_alt_path_not_found))
    cases.append(_run_case("A5_missing_boxed_fallback_warn", "transcendental_sub_integral", a_5_missing_boxed_fallback))
    cases.append(_run_case("A6_truncated_length", "transcendental_sub_integral", a_6_truncated_length))

    def a_7_alternative_substitution() -> Dict[str, Any]:
        out = f"Let u = x. Then du = dx. By direct integration, \\boxed{{{antideriv_a_latex} + C}}."
        rec = verifier.verify(prob_a, out, model_ckpt="adv_A7")
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.gate_results["gate_sub_def"] == GateStatus.NOT_FOUND.value, rec.gate_results
        assert rec.decision == Decision.SOFT_ACCEPT.value, rec.decision
        contradictory = verifier.verify(
            prob_a,
            f"Let u = x. Then du = 2 dx. \\boxed{{{antideriv_a_latex} + C}}.",
            model_ckpt="adv_A7_contradiction",
        )
        assert contradictory.gate_results["gate_sub_def"] == GateStatus.FAIL.value
        assert contradictory.decision == Decision.PROCESS_REJECT.value
        assert contradictory.accept is False and contradictory.reject_tag == "PROCESS_FAIL"
        return {"alternative": rec.decision, "contradiction": contradictory.decision}

    cases.append(_run_case("A7_alternative_substitution", "transcendental_sub_integral", a_7_alternative_substitution))

    # ------------------------------------------------------------------
    # Family B: domain_constrained_eq (7 adversarial cases)
    # ------------------------------------------------------------------
    valid_b = prob_b_multi.certificate["valid_roots"]  # 2 roots [r1, r2]
    extra_b = prob_b_multi.certificate["extraneous_roots"]  # 1 extraneous root [r3]
    r1_b, r2_b = valid_b[0], valid_b[1]
    r3_b = extra_b[0]

    def b_1_equiv_alt_form() -> Dict[str, Any]:
        # Reversed order & equation notation `x = r2 or x = r1`
        out = f"After checking denominators, the valid roots are \\boxed{{x = {r2_b} \\text{{ or }} x = {r1_b}}}."
        rec = verifier.verify(prob_b_multi, out, model_ckpt="adv_B1")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        return {"outcome_grade": rec.outcome_grade, "extracted_ans": rec.extracted_ans}

    def b_2_partial_missing_root() -> Dict[str, Any]:
        # Only returns 1 of 2 valid roots -> PARTIAL
        out = f"Solving gives \\boxed{{\\{{{r1_b}\\}}}}."
        rec = verifier.verify(prob_b_multi, out, model_ckpt="adv_B2")
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.outcome_grade == OutcomeGrade.PARTIAL.value, rec.outcome_grade
        assert rec.is_outcome_correct is False
        return {"outcome_grade": rec.outcome_grade}

    def b_3_extra_extraneous_root() -> Dict[str, Any]:
        # Fails to discard extraneous root r3 -> EXTRA
        out = f"All roots of the cubic are \\boxed{{\\{{{r1_b}, {r2_b}, {r3_b}\\}}}}."
        rec = verifier.verify(prob_b_multi, out, model_ckpt="adv_B3")
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.outcome_grade == OutcomeGrade.EXTRA.value, rec.outcome_grade
        assert rec.is_outcome_correct is False
        return {"outcome_grade": rec.outcome_grade}

    def b_4_alt_path_not_found() -> Dict[str, Any]:
        # Valid alternative path (direct numerical substitution/inspection) skipping gates -> SOFT_ACCEPT
        rad_valid = prob_b_rad.certificate["valid_roots"][0]
        out = (
            f"Testing integer candidates directly in the original radical equation shows that "
            f"only {rad_valid} satisfies both sides.\n\\boxed{{\\{{{rad_valid}\\}}}}"
        )
        rec = verifier.verify(prob_b_rad, out, model_ckpt="adv_B4")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        assert rec.is_process_faithful is False
        assert rec.is_soft_accept is True
        assert rec.decision == Decision.SOFT_ACCEPT.value, rec.decision
        assert rec.gate_results["gate_domain_constraint"] == GateStatus.NOT_FOUND.value, rec.gate_results
        assert rec.gate_results["gate_cleared_equation"] == GateStatus.NOT_FOUND.value, rec.gate_results
        return {"outcome_grade": rec.outcome_grade, "decision": rec.decision, "gate_results": rec.gate_results}

    def b_5_missing_boxed_fallback() -> Dict[str, Any]:
        out = f"Checking each root in the original equation.\nSolution set is {{{r1_b}, {r2_b}}}"
        rec = verifier.verify(prob_b_multi, out, model_ckpt="adv_B5")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.parse_mode == ParseMode.FALLBACK_WARN.value, rec.parse_mode
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        return {"parse_mode": rec.parse_mode, "outcome_grade": rec.outcome_grade}

    def b_6_truncated_length() -> Dict[str, Any]:
        out = f"Step 1: x != {r3_b}. Step 2: multiplying..."
        rec = verifier.verify(prob_b_multi, out, model_ckpt="adv_B6", stop_reason="length", gen_tokens=2048)
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.parse_mode == ParseMode.TRUNCATED.value, rec.parse_mode
        assert rec.outcome_grade == OutcomeGrade.TRUNCATED.value, rec.outcome_grade
        return {"parse_mode": rec.parse_mode, "outcome_grade": rec.outcome_grade}

    def b_7_empty_set() -> Dict[str, Any]:
        out = r"No real root satisfies the domain, so \boxed{\emptyset}."
        rec = verifier.verify(prob_b_multi, out, model_ckpt="adv_B7")
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.outcome_grade == OutcomeGrade.EMPTY.value, rec.outcome_grade
        assert rec.accept is False and rec.reject_tag == "MATH_FAIL"
        assert rec.is_outcome_correct is False
        return {"outcome_grade": rec.outcome_grade}

    cases.append(_run_case("B1_equiv_alt_form", "domain_constrained_eq", b_1_equiv_alt_form))
    cases.append(_run_case("B2_partial_missing_root", "domain_constrained_eq", b_2_partial_missing_root))
    cases.append(_run_case("B3_extra_extraneous_root", "domain_constrained_eq", b_3_extra_extraneous_root))
    cases.append(_run_case("B4_alt_path_not_found_equiv", "domain_constrained_eq", b_4_alt_path_not_found))
    cases.append(_run_case("B5_missing_boxed_fallback_warn", "domain_constrained_eq", b_5_missing_boxed_fallback))
    cases.append(_run_case("B6_truncated_length", "domain_constrained_eq", b_6_truncated_length))
    cases.append(_run_case("B7_empty_set", "domain_constrained_eq", b_7_empty_set))

    def b_8_placeholder_answer() -> Dict[str, Any]:
        for placeholder in ("...", r"\dots", r"\cdots", "", "answer"):
            rec = verifier.verify(prob_b_multi, f"Final answer: \\boxed{{{placeholder}}}.", model_ckpt="adv_B8")
            assert rec.parse_mode == ParseMode.FAIL.value, (placeholder, rec.parse_mode)
            assert rec.outcome_grade == OutcomeGrade.FORMAT_FAIL.value, (placeholder, rec.outcome_grade)
            assert rec.decision == Decision.INFRA_REJECT.value, (placeholder, rec.decision)
            assert rec.accept is False and rec.reject_tag == "INFRA_FAIL"
            assert rec.error_detail and rec.error_detail["reason"] == "placeholder_final_answer"
        return {"placeholders_rejected": 5}

    cases.append(_run_case("B8_placeholder_answer", "domain_constrained_eq", b_8_placeholder_answer))

    # ------------------------------------------------------------------
    # Family C: parametric_simplification (6 adversarial cases)
    # ------------------------------------------------------------------
    gold_c = sp.sympify(prob_c.gold_answer["exprs"][0])
    gold_c_latex = sp.latex(gold_c)

    def c_1_equiv_alt_form() -> Dict[str, Any]:
        # Algebraically equivalent uncollected form: 2*(gold_c) - (gold_c)
        alt_latex = f"2\\left({gold_c_latex}\\right) - \\left({gold_c_latex}\\right)"
        out = f"Simplifying under the given condition gives \\boxed{{{alt_latex}}}."
        rec = verifier.verify(prob_c, out, model_ckpt="adv_C1")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        return {"outcome_grade": rec.outcome_grade}

    def c_2_wrong_sign_error() -> Dict[str, Any]:
        # Wrong sign / missing term (gold_c + 2*x + 5)
        wrong_latex = sp.latex(gold_c + 2 * sp.Symbol("x") + 5)
        out = f"Assuming all terms are positive gives \\boxed{{{wrong_latex}}}."
        rec = verifier.verify(prob_c, out, model_ckpt="adv_C2")
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.outcome_grade == OutcomeGrade.WRONG.value, rec.outcome_grade
        assert rec.is_outcome_correct is False
        return {"outcome_grade": rec.outcome_grade}

    def c_3_extra_spurious_term() -> Dict[str, Any]:
        # Extra constant + 1
        extra_latex = sp.latex(gold_c + 1)
        out = f"Final Answer: ${extra_latex}$"
        rec = verifier.verify(prob_c, out, model_ckpt="adv_C3")
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.outcome_grade == OutcomeGrade.WRONG.value, rec.outcome_grade
        assert rec.is_outcome_correct is False
        return {"outcome_grade": rec.outcome_grade}

    def c_4_alt_path_not_found() -> Dict[str, Any]:
        # Direct simplification by testing a sample point in the interval -> SOFT_ACCEPT
        out = (
            f"Evaluating the piecewise linear slope and intercept directly on the interval gives "
            f"\\boxed{{{gold_c_latex}}}."
        )
        rec = verifier.verify(prob_c, out, model_ckpt="adv_C4")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        assert rec.is_process_faithful is False
        assert rec.is_soft_accept is True
        assert rec.decision == Decision.SOFT_ACCEPT.value, rec.decision
        assert rec.gate_results["gate_sign_condition"] == GateStatus.NOT_FOUND.value, rec.gate_results
        return {"outcome_grade": rec.outcome_grade, "decision": rec.decision, "gate_results": rec.gate_results}

    def c_5_missing_boxed_fallback() -> Dict[str, Any]:
        out = f"Removing the radicals according to the interval.\nTherefore, {gold_c_latex}"
        rec = verifier.verify(prob_c, out, model_ckpt="adv_C5")
        audit_records.append(rec)
        audit_labels.append(True)
        assert rec.parse_mode == ParseMode.FALLBACK_WARN.value, rec.parse_mode
        assert rec.outcome_grade == OutcomeGrade.EQUIV.value, rec.outcome_grade
        assert rec.is_outcome_correct is True
        return {"parse_mode": rec.parse_mode, "outcome_grade": rec.outcome_grade}

    def c_6_truncated_length() -> Dict[str, Any]:
        out = f"Since the interval holds, we rewrite the first radical as..."
        rec = verifier.verify(prob_c, out, model_ckpt="adv_C6", stop_reason="length", gen_tokens=2048)
        audit_records.append(rec)
        audit_labels.append(False)
        assert rec.parse_mode == ParseMode.TRUNCATED.value, rec.parse_mode
        assert rec.outcome_grade == OutcomeGrade.TRUNCATED.value, rec.outcome_grade
        return {"parse_mode": rec.parse_mode, "outcome_grade": rec.outcome_grade}

    cases.append(_run_case("C1_equiv_alt_form", "parametric_simplification", c_1_equiv_alt_form))
    cases.append(_run_case("C2_wrong_sign_error", "parametric_simplification", c_2_wrong_sign_error))
    cases.append(_run_case("C3_extra_spurious_term", "parametric_simplification", c_3_extra_spurious_term))
    cases.append(_run_case("C4_alt_path_not_found_equiv", "parametric_simplification", c_4_alt_path_not_found))
    cases.append(_run_case("C5_missing_boxed_fallback_warn", "parametric_simplification", c_5_missing_boxed_fallback))
    cases.append(_run_case("C6_truncated_length", "parametric_simplification", c_6_truncated_length))

    # ------------------------------------------------------------------
    # Cross-cutting: Timeout -> 5-point numerical fallback & Layer 4 Audit
    # ------------------------------------------------------------------
    def x_1_timeout_5pt_fallback() -> Dict[str, Any]:
        x = sp.Symbol("x", real=True)
        # Equivalent trig identity: sin(x)^2 + cos(x)^2 - 1 == 0
        expr_zero = sp.sin(x) ** 2 + sp.cos(x) ** 2 - 1
        with patch("menv_v2.verifier.run_with_timeout", side_effect=SymPyTimeoutError("forced_timeout")):
            ok, info = is_expr_zero(expr_zero, var_name="x", timeout_sec=2.0)
        assert ok is True, info
        assert info["method"] == "numerical_5pt", info
        assert info["points"] == 5, info
        assert info["max_abs_err"] < 1e-6, info
        assert "forced_timeout" in info["fallback_reason"], info
        return info

    def x_2_layer4_audit_freeze_gate() -> Dict[str, Any]:
        audit_res = audit_anti_all_reject(audit_records, audit_labels, BAD_CASE_PATH)
        assert audit_res["FP"] == 0, audit_res
        assert audit_res["FN"] == 0, audit_res
        assert audit_res["precision"] == 1.0, audit_res
        assert audit_res["fnr"] == 0.0, audit_res
        assert audit_res["pass_freeze_gate"] is True, audit_res
        assert Path(audit_res["bad_case_path"]).exists()
        return audit_res

    cases.append(_run_case("X1_timeout_5pt_numerical_fallback", "cross_cutting", x_1_timeout_5pt_fallback))
    cases.append(_run_case("X2_layer4_audit_anti_all_reject", "cross_cutting", x_2_layer4_audit_freeze_gate))

    passed_count = sum(1 for c in cases if c["passed"])
    failed_cases = [c for c in cases if not c["passed"]]
    return {
        "total_cases": len(cases),
        "passed_cases": passed_count,
        "failed_cases": failed_cases,
        "all_passed": len(failed_cases) == 0,
        "cases": cases,
    }


def main() -> int:
    t0 = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    verifier = MathVerifier(timeout_sec=2.0)

    problems, gen_summary = run_generation_acceptance(verifier, n_per_family=20, seed=2026)
    adv_summary = run_adversarial_tests(problems, verifier)
    elapsed_sec = round(time.perf_counter() - t0, 3)

    overall_pass = bool(gen_summary["meets_95pct_redline"] and adv_summary["all_passed"])

    report = {
        "verifier_version": VERIFIER_VERSION,
        "elapsed_sec": elapsed_sec,
        "overall_pass": overall_pass,
        "generation_acceptance": gen_summary,
        "adversarial_unit_tests": adv_summary,
        "artifacts": {
            "report_path": str(REPORT_PATH),
            "bad_case_log_path": str(BAD_CASE_PATH),
            "generated_problems_path": str(PROBLEMS_PATH),
        },
    }

    with REPORT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print(f"MENV-v2 Acceptance Test Report ({VERIFIER_VERSION}) | elapsed={elapsed_sec}s")
    print("=" * 72)
    print(
        f"[Part 1] Generation Self-Consistency: "
        f"{gen_summary['total_passed']}/{gen_summary['total_problems']} "
        f"({gen_summary['overall_pass_rate']*100:.2f}%) | "
        f"unique_hashes={gen_summary['unique_template_hashes']}/{gen_summary['total_problems']} | "
        f"redline_95pct={'PASS' if gen_summary['meets_95pct_redline'] else 'FAIL'}"
    )
    for fam, stats in gen_summary["per_family"].items():
        print(
            f"  - {fam}: {stats['passed']}/{stats['total']} "
            f"({stats['pass_rate']*100:.2f}%)"
        )
    print(
        f"[Part 2] Adversarial Unit Tests: "
        f"{adv_summary['passed_cases']}/{adv_summary['total_cases']} "
        f"({'ALL PASS' if adv_summary['all_passed'] else 'FAIL'})"
    )
    if adv_summary["failed_cases"]:
        for fc in adv_summary["failed_cases"]:
            print(f"  [FAIL] {fc['name']} ({fc['family']}): {fc['error']}")
    if gen_summary["failures"]:
        print(f"  Generation failures ({len(gen_summary['failures'])}):")
        for gf in gen_summary["failures"][:5]:
            print(f"    - {gf['problem_id']} ({gf['family']}/{gf['subtype']}): {gf}")
    print(f"Report written to: {REPORT_PATH}")
    print("=" * 72)

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
