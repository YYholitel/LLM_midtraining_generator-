"""Unit tests for the 4-Pillar Meta-Reasoning Evaluation Suite (`eval_pipeline/meta_reasoning_eval.py`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval_pipeline.meta_reasoning_eval import (
    build_meta_reasoning_scorecard,
    build_process_error_prompt,
    build_turn2_neutral_correction_prompt,
    parse_first_error_prediction,
    score_adaptive_compute,
    score_intrinsic_self_correction,
    score_osa_control_gap,
    score_process_error_localization,
    spearman_corr,
)


class TestMetaReasoningEvalSuite(unittest.TestCase):
    def test_prompt_builders_and_first_error_parser(self) -> None:
        t2 = build_turn2_neutral_correction_prompt("Solve x+1=2", "x = 2 \\boxed{2}")
        self.assertIn("Previous Attempt:", t2)
        self.assertIn("Carefully review your previous derivation", t2)

        pb = build_process_error_prompt("Solve x+1=2", ["Subtract 1", "Get x=3"])
        self.assertIn("Step 1: Subtract 1", pb)
        self.assertIn("Step 2: Get x=3", pb)

        # 1-indexed boxed -> 0-indexed ProcessBench label
        self.assertEqual(parse_first_error_prediction("The error occurs in step 2: \\boxed{2}", num_steps=4), 1)
        self.assertEqual(parse_first_error_prediction("Every step is valid. \\boxed{-1}", num_steps=4), -1)
        self.assertEqual(parse_first_error_prediction("The first error occurs at step 3.", num_steps=4), 2)
        self.assertEqual(parse_first_error_prediction("All steps are correct and verified.", num_steps=4), -1)
        # Out-of-bounds step index -> None (parse failure)
        self.assertIsNone(parse_first_error_prediction("\\boxed{9}", num_steps=4))
        self.assertIsNone(parse_first_error_prediction("I am not sure.", num_steps=4))

    def test_osa_control_gap_scorer(self) -> None:
        rows = [
            {"problem_id": "p1", "unprompted_accept": 1, "prompted_accept": 1},
            {"problem_id": "p1", "unprompted_accept": 0, "prompted_accept": 1},  # planning gap
            {"problem_id": "p2", "unprompted_accept": 0, "prompted_accept": 1},  # planning gap
            {"problem_id": "p2", "unprompted_accept": 0, "prompted_accept": 0},
        ]
        res = score_osa_control_gap(rows)
        self.assertEqual(res["n_states"], 4)
        self.assertEqual(res["n_problems"], 2)
        self.assertAlmostEqual(res["unprompted_acc"], 0.25)
        self.assertAlmostEqual(res["prompted_acc"], 0.75)
        self.assertAlmostEqual(res["planning_gap_rate"], 0.50)
        self.assertEqual(res["contingency_2x2"]["prompted_only_planning_gap"], 2)

    def test_intrinsic_self_correction_w2r_and_overcorrection(self) -> None:
        # 20 items: 10 right at t1 (0 flipped -> R->W=0%), 10 wrong at t1 (4 recovered -> W->R=40%)
        rows = [{"t1_correct": 1, "t2_correct": 1} for _ in range(10)]
        rows += [{"t1_correct": 0, "t2_correct": 1} for _ in range(4)]
        rows += [{"t1_correct": 0, "t2_correct": 0} for _ in range(6)]
        res = score_intrinsic_self_correction(rows)
        self.assertAlmostEqual(res["acc_t1"], 0.50)
        self.assertAlmostEqual(res["acc_t2"], 0.70)
        self.assertAlmostEqual(res["net_correction_gain"], 0.20)
        self.assertAlmostEqual(res["w2r_recovery_rate"], 0.40)
        self.assertAlmostEqual(res["r2w_overcorrection_rate"], 0.0)
        self.assertTrue(res["overcorrection_guard_pass"])

        # High over-correction case -> guard must FAIL
        bad_rows = [{"t1_correct": 1, "t2_correct": 0} for _ in range(3)]
        bad_rows += [{"t1_correct": 1, "t2_correct": 1} for _ in range(7)]
        bad_rows += [{"t1_correct": 0, "t2_correct": 1} for _ in range(4)]
        bad_res = score_intrinsic_self_correction(bad_rows)
        self.assertAlmostEqual(bad_res["r2w_overcorrection_rate"], 0.30)
        self.assertFalse(bad_res["overcorrection_guard_pass"])

    def test_process_error_localization_harmonic_f1(self) -> None:
        rows = [
            # 4 erroneous items: 3 exact, 1 off-by-1
            {"label": 1, "num_steps": 5, "response_text": "Mistake in step 2. \\boxed{2}"},
            {"label": 2, "num_steps": 5, "response_text": "Mistake in step 3. \\boxed{3}"},
            {"label": 0, "num_steps": 5, "response_text": "Mistake in step 1. \\boxed{1}"},
            {"label": 3, "num_steps": 5, "response_text": "Mistake in step 3. \\boxed{3}"},  # pred=2, off by 1
            # 4 all-correct items: 2 exact, 1 false positive, 1 unparseable
            {"label": -1, "num_steps": 5, "response_text": "All valid. \\boxed{-1}"},
            {"label": -1, "num_steps": 5, "response_text": "All steps are correct."},
            {"label": -1, "num_steps": 5, "response_text": "Wrong step 2. \\boxed{2}"},
            {"label": -1, "num_steps": 5, "response_text": "Unclear output without answer."},
        ]
        res = score_process_error_localization(rows)
        self.assertAlmostEqual(res["acc_erroneous"], 0.75)
        self.assertAlmostEqual(res["acc_correct"], 0.50)
        expected_f1 = round(2 * 0.75 * 0.50 / (0.75 + 0.50), 4)
        self.assertAlmostEqual(res["processbench_f1"], expected_f1)
        self.assertAlmostEqual(res["within_1_step_acc"], 1.0)
        self.assertAlmostEqual(res["parse_failure_rate"], 0.125)

    def test_adaptive_compute_and_scorecard_export(self) -> None:
        ac_rows = [
            {"difficulty_level": 1, "gen_tokens": 120, "is_correct": 1, "response_text": "Direct answer \\boxed{2}."},
            {"difficulty_level": 2, "gen_tokens": 180, "is_correct": 1, "response_text": "Factor and finish \\boxed{3}."},
            {"difficulty_level": 3, "gen_tokens": 350, "is_correct": 1, "response_text": "Check sign carefully \\boxed{4}."},
            {"difficulty_level": 4, "gen_tokens": 600, "is_correct": 1, "response_text": "Let us verify domain constraints \\boxed{5}."},
            {"difficulty_level": 5, "gen_tokens": 900, "is_correct": 0, "response_text": "Wait, let us recheck and substitute back \\boxed{6}."},
        ]
        ac = score_adaptive_compute(ac_rows)
        self.assertAlmostEqual(ac["easy_mean_tokens"], 150.0)
        self.assertAlmostEqual(ac["hard_mean_tokens"], 750.0)
        self.assertAlmostEqual(ac["hard_to_easy_token_ratio"], 5.0)
        self.assertAlmostEqual(ac["difficulty_token_spearman"], 1.0)
        self.assertAlmostEqual(ac["self_check_rate_easy"], 0.0)
        self.assertAlmostEqual(ac["self_check_rate_hard"], 1.0)
        self.assertAlmostEqual(spearman_corr([1, 2, 3], [3, 2, 1]), -1.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            card = build_meta_reasoning_scorecard(
                {
                    "B2-Clean": {
                        "osa_paired": [{"problem_id": "p1", "unprompted_accept": 0, "prompted_accept": 1}],
                        "self_correction": [{"t1_correct": 1, "t2_correct": 1}, {"t1_correct": 0, "t2_correct": 0}],
                        "processbench": [{"label": -1, "pred": -1}, {"label": 1, "pred": 0}],
                        "adaptive_compute": ac_rows,
                    },
                    "Ours-v2": {
                        "osa_paired": [{"problem_id": "p1", "unprompted_accept": 1, "prompted_accept": 1}],
                        "self_correction": [{"t1_correct": 1, "t2_correct": 1}, {"t1_correct": 0, "t2_correct": 1}],
                        "processbench": [{"label": -1, "pred": -1}, {"label": 1, "pred": 1}],
                        "adaptive_compute": ac_rows,
                    },
                },
                output_dir=out_dir,
            )
            self.assertIn("Ours-v2", card["arms"])
            self.assertTrue((out_dir / "meta_reasoning_scorecard.json").exists())
            md_txt = (out_dir / "meta_reasoning_scorecard.md").read_text(encoding="utf-8")
            self.assertIn("ProcessBench F1", md_txt)
            self.assertIn("Ours-v2", md_txt)


if __name__ == "__main__":
    unittest.main()
