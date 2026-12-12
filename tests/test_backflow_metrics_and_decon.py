"""Unit tests for backflow quantitative metrics, Vendi score, Gini/entropy, and 5-level decon quarantine.

Run via:
    python tests/test_backflow_metrics_and_decon.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from corpus_v1.backflow_metrics import (
    compute_pool_summary,
    compute_semantic_diversity,
    compute_trajectory_metrics,
    gini_coefficient,
    normalized_shannon_entropy,
)
from corpus_v1.pack_shards import DEFAULT_TOKENIZER_PATH, Qwen3CpuTokenizer
from corpus_v1.strict_decon_audit import EvalItem, StrictBenchmarkGuard


def test_gini_and_entropy() -> None:
    assert abs(gini_coefficient([1, 1, 1, 1])) < 1e-9
    assert gini_coefficient([0, 0, 0, 100]) > 0.70
    assert abs(normalized_shannon_entropy([5, 5, 5, 5]) - 1.0) < 1e-9
    assert normalized_shannon_entropy([100, 1, 1, 1]) < 0.25


def test_reasoning_density_ordering() -> None:
    tok = Qwen3CpuTokenizer(tokenizer_path=DEFAULT_TOKENIZER_PATH)
    high_density_sol = (
        "Let $u = x^2 + 3x + 1$. Since $\\frac{du}{dx} = 2x + 3$, substituting gives:\n"
        "$$\\int (2x + 3)(x^2 + 3x + 1)^5\\,dx = \\int u^5\\,du = \\frac{u^6}{6} + C.$$\n"
        "Therefore, differentiating verifies $\\frac{d}{dx}\\left(\\frac{(x^2+3x+1)^6}{6}\\right) = (2x+3)(x^2+3x+1)^5$.\n"
        "Hence the final answer is $\\boxed{\\frac{(x^2+3x+1)^6}{6} + C}$."
    )
    low_density_shell_sol = (
        "Wait, let me think. Wait, let me think. Hmm, let me check again.\n"
        "Wait, let me think. Wait, let me think. Actually, wait, let me check again.\n"
        "Action: verify the generated candidate.\n"
        "```output\nsympy_verifier_v1_outcome = EQUIV\n```\n"
        "Final Answer: 0"
    )
    m_hi = compute_trajectory_metrics("Evaluate integral", high_density_sol, tokenizer=tok)
    m_lo = compute_trajectory_metrics("Evaluate integral", low_density_shell_sol, tokenizer=tok)

    assert m_hi["composite_reasoning_density"] > m_lo["composite_reasoning_density"] + 0.25, (m_hi, m_lo)
    assert m_hi["shell_or_fence_hit"] is False
    assert m_lo["shell_or_fence_hit"] is True
    assert m_lo["ngram4_repetition_ratio"] > m_hi["ngram4_repetition_ratio"]


def test_vendi_score_distinguishes_diverse_vs_templated() -> None:
    diverse = [
        "Find all prime numbers p such that p^2 + 2 is also prime.",
        "In triangle ABC with circumradius R, prove that sin A + sin B + sin C <= 3*sqrt(3)/2.",
        "Evaluate the contour integral of exp(z)/(z^2 + 1) around |z|=2.",
        "How many bijections f on {1..10} satisfy f(f(x)) = x with no fixed points?",
        "Let A be a 4x4 real symmetric matrix with eigenvalues 1, 2, 3, 4; compute det(A^2 - 5A + 6I).",
        "A biased coin lands heads with probability 2/5; find expected flips until two consecutive heads.",
    ]
    templated = [
        f"Evaluate the indefinite integral of (2x + {k})(x^2 + {k}x + 1)^5 dx using substitution."
        for k in range(1, 7)
    ]
    d_sum, _ = compute_semantic_diversity(diverse, vendi_max_samples=20, seed=42)
    t_sum, _ = compute_semantic_diversity(templated, vendi_max_samples=20, seed=42)
    assert d_sum["vendi"]["vendi_score"] > t_sum["vendi"]["vendi_score"], (d_sum["vendi"], t_sum["vendi"])


def test_5level_decon_and_eval_quarantine() -> None:
    guard = StrictBenchmarkGuard(hard_cos_threshold=0.72, borderline_cos_threshold=0.55)
    eval_items = [
        EvalItem("math500_test", "m500_1", "Find the number of positive integers n <= 1000 divisible by 3 or 5 but not 15."),
        EvalItem("math500_test", "m500_2", "Compute the sum of all real solutions to sqrt(x + 7) = x + 1."),
        EvalItem("math500_test", "m500_3", "In a regular octagon of side length 2, compute the area enclosed by its diagonals."),
    ]
    guard.register_eval_items("math500_test", eval_items)
    guard.build_indices()

    cands = [
        # Exact copy of m500_1 -> L2 hard reject + quarantine m500_1
        {"doc_id": "c1", "sub_source": "numina:math", "prompt": eval_items[0].prompt, "solution": "sol"},
        # Paraphrased leak of m500_2 -> L5 hard/borderline + quarantine m500_2
        {"doc_id": "c2", "sub_source": "numina:math", "prompt": "Compute the sum of all real solutions to the equation sqrt(x + 7) = x + 1.", "solution": "sol"},
        # Completely unrelated clean problem -> kept; m500_3 remains untouched in clean scoring set!
        {"doc_id": "c3", "sub_source": "numina:cn_k12", "prompt": "Determine the eigenvalues of the 2x2 rotation matrix by angle pi/3 over the complex field.", "solution": "sol"},
    ]
    clean, rep = guard.audit_candidates(cands, quarantine_borderline=True)
    assert [c["doc_id"] for c in clean] == ["c3"], clean
    bm = rep["benchmark_quarantine_summary"]["math500_test"]
    assert bm["total_excluded_from_scoring"] == 2
    assert bm["clean_scoring_eval_ids"] == ["m500_3"], bm


def test_clean_v2_and_v3_filters() -> None:
    from corpus_v1.build_clean_v2_and_pilot_inputs import (
        has_blatant_addition_error,
        has_prompt_answer_leak,
    )
    from corpus_v1.build_clean_v3 import filter_record_v3

    # v2 prompt answer leak & GPT-4 sum hallucination checks
    assert has_prompt_answer_leak("How many 0's? The answer is 9 zeros.")[0] is True
    assert has_prompt_answer_leak("Find the value of x such that x^2 = 9.")[0] is False
    assert has_blatant_addition_error("Total: 3600 + 8400 + 31200 + 4300 + 2700 + 7200 + 15500 = 72000 votes")[0] is True
    assert has_blatant_addition_error("Total: 3600 + 8400 + 31200 + 4300 + 2700 + 7200 + 15500 = 72900 votes")[0] is False

    # v3 structural & boxed rules
    assert filter_record_v3({"prompt": "Solve x+1=2", "solution": "```python\nprint(1)\n```\n\\boxed{1}"}, True)[1] == "code_or_tool_fence"
    assert filter_record_v3({"prompt": "Find x:\nA: 1\nB: 2", "solution": "x=1, \\boxed{1}"}, True)[1] == "mcq_options_in_prompt"
    assert filter_record_v3({"prompt": "Solve<br/>x=1", "solution": "\\boxed{1}"}, True)[1] == "html_bbcode_or_url"
    assert filter_record_v3({"prompt": "Solve x=1", "solution": "\\boxed{1} \\boxed{2} \\boxed{3}"}, True)[1] == "many_boxed_gt2_in_solution"
    ok, reason, cleaned = filter_record_v3(
        {"prompt": "Find $x$ such that $2x + 3 = 11$.\n*Proposed by Test*", "solution": "We get $2x=8$, so $x=\\boxed{4}$."},
        is_external=True,
    )
    assert ok and reason == "kept" and "Proposed by" not in cleaned["prompt"]


def test_hard_edge_selector_prioritizes_frontier_and_preserves_diversity() -> None:
    from corpus_v1.hard_edge_selector import score_hard_edge_trajectory, select_hard_edge_budget

    memorized_easy = {
        "doc_id": "easy_1",
        "template_hash": "th_easy",
        "total_tokens": 200,
        "solution": "2 + 2 = 4. \\boxed{4}",
        "metrics": {"solution_tokens": 120, "latex_ops_count": 1, "composite_reasoning_density": 0.55, "ngram4_repetition_ratio": 0.05},
        "ref_mean_nll": 0.06,
        "ref_high_entropy_frac": 0.03,
        "problem_pass_rate": 1.0,
    }
    hard_frontier = {
        "doc_id": "hard_1",
        "template_hash": "th_hard",
        "total_tokens": 500,
        "solution": "Case 1: Check domain constraint and eliminate extraneous root via substitution and induction. \\boxed{7}",
        "metrics": {"solution_tokens": 480, "latex_ops_count": 24, "composite_reasoning_density": 0.78, "ngram4_repetition_ratio": 0.06},
        "ref_mean_nll": 0.58,
        "ref_high_entropy_frac": 0.21,
        "problem_pass_rate": 0.20,
        "sub_source": "repaired_2turn_724",
    }
    s_easy = score_hard_edge_trajectory(memorized_easy)["hard_edge_score"]
    s_hard = score_hard_edge_trajectory(hard_frontier)["hard_edge_score"]
    assert s_hard > s_easy + 0.35, (s_hard, s_easy)

    # Diversity check: breadth-first must pick 1 per unique template before 2nd copy of th_hard
    hard_dup = {**hard_frontier, "doc_id": "hard_2"}
    hard_other = {**hard_frontier, "doc_id": "hard_3", "template_hash": "th_hard_2", "ref_mean_nll": 0.48}
    sel, rep = select_hard_edge_budget([memorized_easy, hard_frontier, hard_dup, hard_other], target_tokens=1000, max_per_template=2)
    assert [x["doc_id"] for x in sel] == ["hard_1", "hard_3"], sel
    assert rep["unique_templates_covered"] == 2 and rep["max_per_template_achieved"] == 1


def main() -> int:
    test_gini_and_entropy()
    test_reasoning_density_ordering()
    test_vendi_score_distinguishes_diverse_vs_templated()
    test_5level_decon_and_eval_quarantine()
    test_clean_v2_and_v3_filters()
    test_hard_edge_selector_prioritizes_frontier_and_preserves_diversity()
    print("[ALL PASS] test_backflow_metrics_and_decon.py (6/6 tests passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
