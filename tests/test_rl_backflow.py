"""Comprehensive CPU unit & integration tests for RL Backflow, Dual-Track Rewriting,
4-Layer Anti-Contamination Defense, 4-Stratum Human Audit Gate, and Packing Integration.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Optional

from corpus_v1.audit_backflow import build_audit_packet, score_audit_judgments
from corpus_v1.pack_shards import (
    Qwen3CpuTokenizer,
    pack_sequences_best_fit,
    sample_by_token_budget,
)
from corpus_v1.rl_backflow import (
    BackflowConfig,
    BaseRewriter,
    MockRewriter,
    RewriteMutationResult,
    execute_sympy_verification_script,
    run_rl_backflow_pipeline,
)
from corpus_v1.schema import read_corpus_jsonl, resolve_branch_ratios


def _make_clean_math_response(answer: str, extra_text: str = "") -> str:
    return (
        "Let us solve the problem carefully step by step. First, we check all domain "
        "constraints and rewrite the algebraic expression in canonical form so that "
        "every sign and coefficient is tracked cleanly. Next, we simplify both sides, "
        f"factor the resulting relation, and verify each candidate root against the domain. "
        f"{extra_text}Substituting back confirms the relation holds identically. "
        f"Therefore, the final result is \\boxed{{{answer}}}."
    )


class _CorruptingRewriter(BaseRewriter):
    """Test helper that corrupts answers on Track A and returns broken/unsafe/leaked Track B mutations."""

    def __init__(self, mode: str, leaked_prompt: str = "") -> None:
        self.mode = mode
        self.leaked_prompt = leaked_prompt

    def polish_trajectory(self, prompt: str, raw_response: str, domain: str) -> str:
        if self.mode == "corrupt_answer":
            return _make_clean_math_response("999999")
        if self.mode == "chat_shell":
            return (
                "<think>internal scratchpad</think>\n"
                "Sure! Here is the polished solution:\n\n"
                + _make_clean_math_response("5")
            )
        return raw_response

    def mutate_problem(self, seed_prompt: str, domain: str, seed_idx: int) -> Optional[RewriteMutationResult]:
        if self.mode == "unsafe_script":
            return RewriteMutationResult(
                new_prompt="Solve $x + 7 = 12$ for real $x$ (unsafe test).",
                new_solution=_make_clean_math_response("5"),
                verify_code="import os\nprint('VERIFIED: 5')\n",
                expected_boxed="5",
            )
        if self.mode == "wrong_sympy_answer":
            return RewriteMutationResult(
                new_prompt="Solve $2x + 3 = 11$ for real $x$ (mismatch test).",
                new_solution=_make_clean_math_response("99"),
                verify_code="import sympy as sp\nx=sp.Symbol('x')\nprint(f'VERIFIED: {sp.solve(2*x+3-11, x)[0]}')\n",
                expected_boxed="99",
            )
        if self.mode == "post_rewrite_leak":
            return RewriteMutationResult(
                new_prompt=self.leaked_prompt,
                new_solution=_make_clean_math_response("4"),
                verify_code="import sympy as sp\nprint('VERIFIED: 4')\n",
                expected_boxed="4",
            )
        return None


class TestRLBackflowAndAudit(unittest.TestCase):
    def test_sympy_sandbox_accepts_valid_and_blocks_unsafe_or_mismatched(self) -> None:
        ok, reason, val = execute_sympy_verification_script(
            "import sympy as sp\nx = sp.Symbol('x')\ns = sp.solve(x**2 - 9, x)\nprint(f'VERIFIED: {max(s)}')\n",
            "3",
        )
        self.assertTrue(ok, reason)
        self.assertEqual(val, "3")

        ok_unsafe, reason_unsafe, _ = execute_sympy_verification_script(
            "import os\nprint('VERIFIED: 3')\n", "3"
        )
        self.assertFalse(ok_unsafe)
        self.assertIn("unsafe_verify_code", reason_unsafe)

        ok_bad, reason_bad, _ = execute_sympy_verification_script(
            "import sympy as sp\nprint('VERIFIED: 7')\n", "3"
        )
        self.assertFalse(ok_bad)
        self.assertIn("sympy_answer_mismatch", reason_bad)

    def test_pre_rewrite_contamination_and_generation_split_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bl_path = tmp_path / "holdout.jsonl"
            holdout_prompt = "Solve the equation for all real $x$: $$\\ln(x^2 + 17x + 41) = \\ln(3x + 5)$$"
            bl_rows = [
                {
                    "problem_id": "holdout_001",
                    "template_hash": "hash_holdout_001",
                    "prompt": holdout_prompt,
                }
            ]
            bl_path.write_text("\n".join(json.dumps(r) for r in bl_rows) + "\n", encoding="utf-8")

            rollouts = [
                # 1. Exact template_hash holdout collision -> must be blocked pre-rewrite
                {
                    "prompt_id": "p_holdout_hash",
                    "template_hash": "hash_holdout_001",
                    "prompt": "Different wording but same hash.",
                    "domain": "math_eq",
                    "outcome_correct": True,
                    "group_pass_rate": 0.5,
                    "response_text": _make_clean_math_response("2"),
                    "expected_answer": "2",
                    "stop_reason": "stop",
                },
                # 2. Paraphrased wording but identical LaTeX math expression -> caught by canonical math FP!
                {
                    "prompt_id": "p_holdout_mathfp",
                    "template_hash": "hash_new_paraphrase",
                    "prompt": "Determine every real root of $$\\ln(x^2+17x+41)=\\ln(3x+5)$$ cleanly.",
                    "domain": "math_eq",
                    "outcome_correct": True,
                    "group_pass_rate": 0.5,
                    "response_text": _make_clean_math_response("2"),
                    "expected_answer": "2",
                    "stop_reason": "stop",
                },
                # 3. Already consumed by prior midtrain -> blocked by Generation Split
                {
                    "prompt_id": "p_consumed",
                    "template_hash": "hash_consumed_prior",
                    "prompt": "Compute the unique positive root of $x^2 - 5x - 6 = 0$.",
                    "domain": "math_eq",
                    "outcome_correct": True,
                    "group_pass_rate": 0.5,
                    "response_text": _make_clean_math_response("6"),
                    "expected_answer": "6",
                    "stop_reason": "stop",
                },
                # 4. Reserved for Pool_RL_Fresh -> blocked by Generation Split
                {
                    "prompt_id": "p_fresh_rl",
                    "template_hash": "hash_fresh_rl_01",
                    "prompt": "Compute the unique positive root of $x^2 - 7x - 8 = 0$.",
                    "domain": "math_eq",
                    "outcome_correct": True,
                    "group_pass_rate": 0.5,
                    "response_text": _make_clean_math_response("8"),
                    "expected_answer": "8",
                    "stop_reason": "stop",
                },
                # 5. Clean valid sweet-spot problem (pass_rate=0.5) -> accepted into Track A & Track B
                {
                    "prompt_id": "p_clean_01",
                    "template_hash": "hash_clean_01",
                    "prompt": "Find the positive real solution of $x^2 - 3x - 10 = 0$ and verify it.",
                    "domain": "math_eq",
                    "outcome_correct": True,
                    "group_pass_rate": 0.5,
                    "response_text": _make_clean_math_response("5"),
                    "expected_answer": "5",
                    "stop_reason": "stop",
                },
            ]

            cfg = BackflowConfig(min_tokens=20, max_tokens=1400)
            manifest = run_rl_backflow_pipeline(
                rollouts,
                output_dir=tmp_path / "out",
                rewriter=MockRewriter(),
                config=cfg,
                blacklist_paths=[("test_holdout", bl_path)],
                consumed_hashes={"hash_consumed_prior"},
                fresh_rl_hashes={"hash_fresh_rl_01"},
            )

            self.assertEqual(manifest["stats"]["pre_rewrite_contamination_blocked_problems"], 2)
            self.assertEqual(manifest["stats"]["generation_split_blocked_problems"], 2)
            self.assertEqual(manifest["stats"]["track_a_accepted"], 1)
            self.assertEqual(manifest["stats"]["track_b_accepted"], 1)

            consumed_obj = json.loads((tmp_path / "out" / "consumed_by_midtrain_hashes.json").read_text(encoding="utf-8"))
            self.assertIn("hash_clean_01", consumed_obj["all_consumed_blacklist"])
            self.assertIn("p_clean_01", consumed_obj["all_consumed_blacklist"])
            self.assertNotIn("hash_fresh_rl_01", consumed_obj["all_consumed_blacklist"])

    def test_4stage_funnel_caps_diversity_and_health_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prompt = "Solve $3x - 9 = 0$ with clear algebraic reasoning."
            rollouts = []
            # 1. Trivial 8/8 group -> dropped from Track A and Track B
            for i in range(8):
                rollouts.append(
                    {
                        "prompt_id": "p_trivial",
                        "template_hash": "th_trivial",
                        "prompt": "Compute $2 + 2$.",
                        "domain": "math_eq",
                        "outcome_correct": True,
                        "response_text": _make_clean_math_response("4"),
                        "expected_answer": "4",
                        "stop_reason": "stop",
                    }
                )
            # 2. Low-pass 1/8 high-risk group -> held out of Track A by default, seeds Track B
            for i in range(8):
                rollouts.append(
                    {
                        "prompt_id": "p_lowpass",
                        "template_hash": "th_lowpass",
                        "prompt": "Solve the radical inequality $\\sqrt{x+19} = x + 7$ for real $x$.",
                        "domain": "math_eq",
                        "outcome_correct": (i == 0),
                        "response_text": _make_clean_math_response("-3"),
                        "expected_answer": "-3",
                        "stop_reason": "stop",
                    }
                )
            # 3. Sweet-spot group with bad trajectories (truncated, tool fence, loop, near-dup, >3 cap)
            good_variants = [
                "Approach alpha uses direct factoring of linear multiples and verifies via substitution. ",
                "Method beta applies inverse operations on both sides and checks boundary equivalence carefully. ",
                "Strategy gamma isolates the variable by dividing by three after balancing constant terms neatly. ",
                "Technique delta evaluates geometric intercept coordinates along the real axis to confirm uniqueness. ",
            ]
            # 6 correct + 2 wrong -> pass_rate = 0.75 (inside [0.25, 0.75])
            rollouts.extend(
                [
                    # Bad: truncated
                    {
                        "prompt_id": "p_sweet",
                        "template_hash": "th_sweet",
                        "prompt": prompt,
                        "domain": "math_eq",
                        "outcome_correct": True,
                        "group_pass_rate": 0.5,
                        "response_text": _make_clean_math_response("3"),
                        "expected_answer": "3",
                        "stop_reason": "length",
                    },
                    # Bad: fake python/output fence
                    {
                        "prompt_id": "p_sweet",
                        "template_hash": "th_sweet",
                        "prompt": prompt,
                        "domain": "math_eq",
                        "outcome_correct": True,
                        "group_pass_rate": 0.5,
                        "response_text": _make_clean_math_response("3") + "\n```output\nsympy_verifier_v1_outcome = EQUIV\n```",
                        "expected_answer": "3",
                        "stop_reason": "stop",
                    },
                    # Bad: N-gram infinite loop
                    {
                        "prompt_id": "p_sweet",
                        "template_hash": "th_sweet",
                        "prompt": prompt,
                        "domain": "math_eq",
                        "outcome_correct": True,
                        "group_pass_rate": 0.5,
                        "response_text": _make_clean_math_response("3", "repeat step now please " * 8),
                        "expected_answer": "3",
                        "stop_reason": "stop",
                    },
                    # Good #1
                    {
                        "prompt_id": "p_sweet",
                        "template_hash": "th_sweet",
                        "prompt": prompt,
                        "domain": "math_eq",
                        "outcome_correct": True,
                        "group_pass_rate": 0.5,
                        "response_text": _make_clean_math_response("3", good_variants[0]),
                        "expected_answer": "3",
                        "stop_reason": "stop",
                    },
                    # Near-duplicate of Good #1 -> must be rejected by intra-problem Jaccard < 0.70
                    {
                        "prompt_id": "p_sweet",
                        "template_hash": "th_sweet",
                        "prompt": prompt,
                        "domain": "math_eq",
                        "outcome_correct": True,
                        "group_pass_rate": 0.5,
                        "response_text": _make_clean_math_response("3", good_variants[0]),
                        "expected_answer": "3",
                        "stop_reason": "stop",
                    },
                ]
            )
            # Add 3 distinct non-repeating variants so we test the max_per_problem=3 cap
            distinct_derivations = [
                (
                    "Method beta balances the linear equation by adding nine to both sides first, "
                    "obtaining three times x equals nine. Dividing by the positive coefficient three "
                    "isolates the variable cleanly, and plugging three back yields nine minus nine "
                    "which vanishes identically. Thus the unique solution is \\boxed{3}."
                ),
                (
                    "Strategy gamma factors out the greatest common divisor three across all terms, "
                    "rewriting the expression as three multiplied by the quantity x minus three equals zero. "
                    "Because three is strictly nonzero, the inner factor must vanish, giving x equal to three. "
                    "Checking the boundary confirms consistency, so we conclude \\boxed{3}."
                ),
                (
                    "Technique delta interprets y equals three x minus nine as an affine function with "
                    "positive slope three and y-intercept minus nine. Solving for the horizontal axis "
                    "crossing locates the unique root at abscissa three. Verification by direct substitution "
                    "confirms zero residual error, yielding \\boxed{3}."
                ),
            ]
            for deriv in distinct_derivations:
                rollouts.append(
                    {
                        "prompt_id": "p_sweet",
                        "template_hash": "th_sweet",
                        "prompt": prompt,
                        "domain": "math_eq",
                        "outcome_correct": True,
                        "group_pass_rate": 0.5,
                        "response_text": deriv,
                        "expected_answer": "3",
                        "stop_reason": "stop",
                    }
                )

            cfg = BackflowConfig(min_tokens=20, max_tokens=1400, max_per_problem=3, intra_problem_max_jaccard=0.70)
            manifest = run_rl_backflow_pipeline(
                rollouts,
                output_dir=tmp_path / "out",
                rewriter=MockRewriter(),
                config=cfg,
                blacklist_paths=[],
            )
            self.assertEqual(manifest["stats"]["track_a_accepted"], 3)
            self.assertGreaterEqual(manifest["rejection_reasons"]["trivial_all_correct_group"], 8)
            self.assertEqual(manifest["rejection_reasons"]["non_stop_truncated"], 1)
            self.assertEqual(manifest["rejection_reasons"]["forbidden_tool_or_shell_fence"], 1)
            self.assertEqual(manifest["rejection_reasons"]["ngram_infinite_loop"], 1)
            self.assertEqual(manifest["rejection_reasons"]["intra_problem_near_duplicate"], 1)
            self.assertEqual(manifest["rejection_reasons"]["per_problem_cap_exceeded"], 1)
            self.assertEqual(manifest["rejection_reasons"]["low_pass_high_risk_held_out_of_track_a"], 1)

    def test_track_a_answer_corruption_shell_stripping_and_track_b_post_rewrite_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bl_path = tmp_path / "math500_mock.jsonl"
            leaked_q = (
                "Compute the positive integer $k$ such that the polynomial $x^2 - 8x + 16 = 0$ "
                "has a repeated real root equal to $k$ in the benchmark test."
            )
            bl_path.write_text(
                json.dumps({"problem_id": "m500_1", "prompt": leaked_q}) + "\n",
                encoding="utf-8",
            )
            base_rollout = [
                {
                    "prompt_id": "p_test",
                    "template_hash": "th_test",
                    "prompt": "Find the positive real solution of $x^2 - 4x - 5 = 0$.",
                    "domain": "math_eq",
                    "outcome_correct": True,
                    "group_pass_rate": 0.5,
                    "response_text": _make_clean_math_response("5"),
                    "expected_answer": "5",
                    "stop_reason": "stop",
                }
            ]
            cfg = BackflowConfig(min_tokens=20)

            # 1. Corrupting Track A answer -> rejected
            m1 = run_rl_backflow_pipeline(
                base_rollout,
                output_dir=tmp_path / "m1",
                rewriter=_CorruptingRewriter("corrupt_answer"),
                config=cfg,
                blacklist_paths=[],
            )
            self.assertEqual(m1["stats"].get("track_a_accepted", 0), 0)

            # 2. Chat opener & <think> stripped cleanly on Track A
            m2 = run_rl_backflow_pipeline(
                base_rollout,
                output_dir=tmp_path / "m2",
                rewriter=_CorruptingRewriter("chat_shell"),
                config=cfg,
                blacklist_paths=[],
            )
            self.assertEqual(m2["stats"]["track_a_accepted"], 1)
            rec = read_corpus_jsonl(tmp_path / "m2" / "branch_backflow_clean" / "clean_pool.jsonl")[0]
            self.assertNotIn("<think>", rec.text)
            self.assertNotIn("Sure!", rec.text)

            # 3. Unsafe & mismatched Track B SymPy scripts -> rejected
            for bad_mode in ("unsafe_script", "wrong_sympy_answer"):
                m_bad = run_rl_backflow_pipeline(
                    base_rollout,
                    output_dir=tmp_path / bad_mode,
                    rewriter=_CorruptingRewriter(bad_mode),
                    config=cfg,
                    blacklist_paths=[],
                )
                self.assertEqual(m_bad["stats"].get("track_b_accepted", 0), 0)
                self.assertEqual(m_bad["stats"]["track_b_sympy_rejected"], 1)

            # 4. Post-rewrite Track B mutation colliding with MATH-500 blacklist -> blocked!
            paraphrased_leak = (
                "Find the positive integer $k$ such that the polynomial $x^2 - 8x + 16 = 0$ "
                "has a repeated real root equal to $k$ in the benchmark test."
            )
            m_leak = run_rl_backflow_pipeline(
                base_rollout,
                output_dir=tmp_path / "leak",
                rewriter=_CorruptingRewriter("post_rewrite_leak", leaked_prompt=paraphrased_leak),
                config=cfg,
                blacklist_paths=[("math500_mock", bl_path)],
            )
            self.assertEqual(m_leak["stats"].get("track_b_accepted", 0), 0)
            self.assertGreaterEqual(m_leak["stats"]["post_rewrite_contamination_blocked"], 1)

    def test_4stratum_human_audit_export_gate_and_packing_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Generate 24 problems across low-pass, sweet-spot, long/check -> Track A + Track B
            rollouts = []
            for i in range(24):
                pr = 0.25 if i < 6 else 0.50
                if i % 4 == 0:
                    extra = (
                        f"Case {i} requires a detailed domain verification across intervals. "
                        f"First we examine the leading quadratic coefficient and confirm convexity. "
                        f"Second we compute the discriminant explicitly to guarantee two real roots. "
                        f"Third we inspect Vieta sum and product relations to separate signs cleanly. "
                        f"Fourth we evaluate the polynomial at candidate endpoints to verify monotonicity. "
                        f"Fifth we check that the rejected negative root violates positivity strictly. "
                        f"Finally we substitute the positive root back into every algebraic term. "
                    )
                else:
                    extra = f"Case {i} proceeds directly via factoring and root sign selection. "
                rollouts.append(
                    {
                        "prompt_id": f"p_{i:03d}",
                        "template_hash": f"th_{i:03d}",
                        "prompt": f"Find the positive real solution of $x^2 - {i+2}x - {(i+3)*2} = 0$ (case {i}).",
                        "domain": "math_eq",
                        "outcome_correct": True,
                        "group_pass_rate": pr,
                        "response_text": _make_clean_math_response(str(i + 4), extra),
                        "expected_answer": str(i + 4),
                        "stop_reason": "stop",
                    }
                )
            cfg = BackflowConfig(min_tokens=20, max_tokens=1400)
            manifest = run_rl_backflow_pipeline(
                rollouts,
                output_dir=tmp_path / "bf",
                rewriter=MockRewriter(),
                config=cfg,
                blacklist_paths=[],
            )
            recs_a = read_corpus_jsonl(Path(manifest["outputs"]["branch_backflow_clean"]))
            recs_b = read_corpus_jsonl(Path(manifest["outputs"]["branch_rewrite_verified"]))
            all_recs = recs_a + recs_b
            self.assertEqual(len(recs_a), 24)
            self.assertEqual(len(recs_b), 24)

            # 1. Export 20-item 4-stratum blind audit packet
            exp = build_audit_packet(
                all_recs,
                output_dir=tmp_path / "audit",
                sample_size=20,
                seed=42,
                long_token_threshold=180,
            )
            self.assertEqual(exp["sampled_count"], 20)
            self.assertGreaterEqual(len(exp["sampled_by_stratum"]), 3)
            packet_path = Path(exp["outputs"]["audit_packet_jsonl"])
            key_path = Path(exp["outputs"]["audit_key_json"])
            self.assertTrue(Path(exp["outputs"]["audit_packet_md"]).exists())

            # 2. Score 20/20 clean -> PASS
            rows = [json.loads(ln) for ln in packet_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            j_pass = tmp_path / "audit" / "judgments_pass.jsonl"
            for r in rows:
                r.update(problem_valid=1, reasoning_sound=1, clean_style=1, uncontaminated_novel=1)
            j_pass.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep_pass = score_audit_judgments(j_pass, key_path, output_dir=tmp_path / "audit_pass")
            self.assertTrue(rep_pass["gate_pass"])
            self.assertEqual(rep_pass["gate_status"], "PASS")
            self.assertEqual(rep_pass["all4_precision"], 1.0)

            # 3. Even 19/20 (95%) with 1 contamination suspect -> REJECT!
            rows[0]["uncontaminated_novel"] = 0
            j_contam = tmp_path / "audit" / "judgments_contam.jsonl"
            j_contam.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep_contam = score_audit_judgments(j_contam, key_path)
            self.assertFalse(rep_contam["gate_pass"])
            self.assertEqual(rep_contam["gate_status"], "REJECT")
            self.assertEqual(rep_contam["contamination_suspect_count"], 1)

            # 4. Verify downstream compatibility with resolve_branch_ratios & pack_shards
            ratios = resolve_branch_ratios(
                replay_ratio=0.0,
                enabled_branches=["branch_backflow_clean", "branch_rewrite_verified"],
            )
            self.assertAlmostEqual(sum(ratios.values()), 1.0, places=5)
            tok = Qwen3CpuTokenizer()
            tids, ospans, _ = tok.tokenize_records(all_recs)
            sampled, b_rep = sample_by_token_budget(
                all_recs,
                tids,
                ospans,
                total_token_budget=4000,
                branch_ratios=ratios,
                enforce_epoch_gate=True,
            )
            self.assertTrue(b_rep["epoch_gate_all_pass"])
            packed_rows, p_stats = pack_sequences_best_fit(sampled, seq_len=1024)
            self.assertGreater(len(packed_rows), 0)
            self.assertEqual(p_stats["cu_seqlens_self_consistent_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
