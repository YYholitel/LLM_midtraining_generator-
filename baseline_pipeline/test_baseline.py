"""Verify packed accounting and the independent-state scorer on CPU fixtures."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import alignment
from .alignment import packed_row_counts
from .choice_eval import development, render, summarize
from .ours_ledger import index_lineage, measure, receipt_totals


class BaselineChecks(unittest.TestCase):
    def test_ours_requires_explicit_origins_and_cost_receipts(self):
        model_event = {"actor": "model", "step_origin": "model_initiated",
                       "guidance": "", "request_id": "visible-unhinted-fixture"}
        doc = {"doc_id": "d", "domain": "math", "step_origin": "prompt_guided",
               "meta": {"problem_id": "p", "verdict": {"accept": 1}, "steps": [model_event]}}
        self.assertEqual(index_lineage([doc]), {"d": ("p", "d")})
        model_event["guidance"] = "Check both roots."
        with self.assertRaisesRegex(ValueError, "captured unhinted"):
            index_lineage([doc])
        with self.assertRaisesRegex(ValueError, "Missing phase measurements"):
            receipt_totals([])

    def test_ours_ledger_counts_trajectory_once_across_packed_chunks(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {"input_ids": [1, 2, 151643, 3, 4, 151643], "valid_token_len": 6,
                   "seq_len_capacity": 4096, "cu_seqlens": [0, 3, 6],
                   "doc_boundaries": [[0, 3], [3, 6]], "loss_mask_spans": [[4, 5]],
                   "doc_ids": ["d#chunk0", "d#chunk1"]}
            pq.write_table(pa.Table.from_pylist([row]), root / "ours.parquet")
            doc = {"doc_id": "d", "domain": "math", "step_origin": "prompt_guided",
                   "meta": {"problem_id": "p", "verdict": {"accept": 1},
                            "steps": [{"step_origin": "prompt_guided"}]}}
            receipts = [
                {"receipt_id": "g", "phase": "generation", "device": "cpu", "wall_seconds": 4,
                 "input_tokens": 2, "output_tokens": 3},
                {"receipt_id": "x", "phase": "execution", "device": "cpu", "wall_seconds": 1},
                {"receipt_id": "v", "phase": "verification", "device": "cpu", "wall_seconds": 1},
            ]
            result = measure(root, ["ours.parquet"], [doc], receipts)
            self.assertEqual(result["math_trajectories_by_problem"], {"p": 1})
            self.assertEqual(result["tokens_after_env_mask"], 5)
            self.assertEqual(result["causal_loss_targets"], 3)
            self.assertEqual(result["seconds_per_effective_token"], 2.0)

    def test_document_starts_and_environment_are_excluded(self):
        row = {"input_ids": [1, 2, 151643, 3, 4, 151643], "valid_token_len": 6,
               "seq_len_capacity": 4096, "cu_seqlens": [0, 3, 6],
               "doc_boundaries": [[0, 3], [3, 6]], "loss_mask_spans": [[4, 5]]}
        self.assertEqual(packed_row_counts(row), (6, 5, 3))
        with self.assertRaisesRegex(ValueError, "escapes"):
            packed_row_counts({**row, "loss_mask_spans": [[2, 4]]})

    def test_prompt_uses_only_public_fields(self):
        cases, private = development()
        poisoned = {**cases[0], "reference_operation": "PRIVATE", "future_feedback": "OUTCOME"}
        self.assertEqual(render(poisoned), render(cases[0]))
        self.assertNotIn(private[0]["reference_operation"], render(cases[0]))
        guided = render(cases[0], private[0]["reference_operation"])
        self.assertNotIn("x² − x − 6", guided)
        self.assertNotIn(private[0]["expected_transition"], guided)

    def test_requires_same_panel_and_weights_each_problem_equally(self):
        cases = [
            {"problem_id": p, "state_id": s} for p, s in (("a", "1"), ("a", "2"), ("b", "3"))
        ]
        labels = [{"arm": "A", "condition": "unguided", "state_id": c["state_id"],
                   "accept": int(c["problem_id"] == "b"), "reason": "fixture"} for c in cases]
        self.assertEqual(summarize(cases, labels, draws=10)["rates"]["A"]["unguided"]["estimate"], 0.5)
        with self.assertRaisesRegex(ValueError, "same complete panel"):
            summarize(cases, labels[:-1], draws=10)

    def test_alignment_checks_shard_bytes_and_recounts_tokens(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            packets = {}
            for i, name in enumerate((*alignment.COMPONENTS, "different_graph")):
                filename = f"{name}.parquet"
                row = {"input_ids": [i, 2, 3, 4, 5, 151643], "valid_token_len": 6,
                       "seq_len_capacity": 4096, "cu_seqlens": [0, 6],
                       "doc_boundaries": [[0, 6]], "loss_mask_spans": [[2, 3]]}
                pq.write_table(pa.Table.from_pylist([row]), root / filename)
                packets[name] = {"files": [filename], "sha256": alignment.digest_files(root, [filename]),
                                 "tokens": 6, "loss_tokens": 4}
            manifest = {
                "model": alignment.MODEL,
                "math_pool_sha256": "fixture",
                "training_config_sha256": "fixture",
                "hygiene_packing_sha256": "fixture",
                "components": {k: packets[k] for k in alignment.COMPONENTS},
                "math_trajectories_by_problem": {"test_only": 1},
                "math_production_cost": {"generated_tokens": 8, "generation_seconds": 1,
                                         "execution_seconds": 0, "verification_seconds": 1,
                                         "gpu_card_hours": 0},
            }
            arms = {arm: deepcopy(manifest) for arm in alignment.TRAIN_ARMS}
            with patch.object(alignment, "TOTAL", 24), patch.object(alignment, "REPLAY", 6):
                self.assertTrue(alignment.validate_arms(arms, root)["aligned"])
                arms["Ours"]["components"]["math"]["loss_tokens"] = 5
                with self.assertRaisesRegex(ValueError, "actual packed tokens"):
                    alignment.validate_arms(arms, root)
                arms["Ours"]["components"]["math"]["loss_tokens"] = 4
                arms["Ours"]["components"]["graph_pathfinding"] = packets["different_graph"]
                with self.assertRaisesRegex(ValueError, "shared bytes"):
                    alignment.validate_arms(arms, root)


if __name__ == "__main__":
    unittest.main()
