"""Run the local CPU freeze checks and write the layered pruner manifest."""

from __future__ import annotations

import importlib.abc
import json
import sys
import unittest
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .build_dataset import OUT, read_jsonl, sha, write_json
from .extractors import GRAPH, NFA, extract_final_answer
from .pruner import (
    DEFAULT_HEAD,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DOMAIN_MAX_TOKENS,
    MATH_THRESHOLD,
    MAX_LOOP_NGRAM,
    MIN_LOOP_REPEATS,
    MIN_LOOP_TOKENS,
    MULTIDOMAIN_HEAD,
    Pruner,
    check_circuit_breaker,
)


SOLVER_MODULES = {"sources", "menv_v2", "eval_pipeline", "reasoning_core"}
TEST_NAMES = {
    "test_math_interface": "math_interface",
    "test_solver_independence": "solver_independence",
    "test_circuit_breaker": "circuit_breaker",
    "test_extractors": "extractors",
}


class NoSolverImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in SOLVER_MODULES:
            raise ImportError(f"Unexpected task solver import: {fullname}")
        return None


class FreezeChecks(unittest.TestCase):
    def test_math_interface(self):
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        scorer = Pruner(device="cpu")
        self.assertEqual(scorer.head_path, DEFAULT_HEAD)
        self.assertEqual(scorer.prune_node, 256)
        self.assertEqual(scorer.threshold_for(), MATH_THRESHOLD)
        self.assertEqual(scorer.threshold_for("math"), MATH_THRESHOLD)
        self.assertEqual(scorer.domain_prune_thresholds, {})
        self.assertEqual(scorer.weights.shape, (4096,))
        prompt = "Simplify x+x."
        text = "Combine equal terms to get 2x."
        plain = scorer(prompt, text)
        explicit = scorer(prompt, text, domain="math")
        self.assertEqual(plain, explicit)
        self.assertGreaterEqual(plain["score"], 0)
        self.assertLessEqual(plain["score"], 1)
        self.assertEqual(plain["decision"], "prune" if plain["score"] < MATH_THRESHOLD else "keep")
        self.assertEqual(scorer.model.device.type, "cpu")
        self.assertTrue(all(not value.requires_grad for value in scorer.model.parameters()))
        with self.assertRaisesRegex(ValueError, "frozen mathematical head"):
            Pruner(threshold=.5)

    def test_solver_independence(self):
        self.assertTrue(any(isinstance(guard, NoSolverImports) for guard in sys.meta_path))
        self.assertFalse({name.split(".", 1)[0] for name in sys.modules} & SOLVER_MODULES)
        scorer = Pruner(device="cpu")
        self.assertEqual(scorer("Route from node 2 to 5", "The last edge leads to node 5.", domain=GRAPH)["decision"], "keep")
        self.assertEqual(scorer("A future structure", "A candidate partial trace.", domain="future_reasoning_core")["decision"], "keep")
        self.assertIsNone(scorer._backbone)
        self.assertFalse({name.split(".", 1)[0] for name in sys.modules} & SOLVER_MODULES)

    def test_circuit_breaker(self):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        loops = (
            (" retry" * 24, GRAPH),
            (" !?" * 24, GRAPH),
            ("Return to the previous state and retry.\n" * 8, NFA),
            ("First recompute the current step. " + "Recheck the same edge 3 to 4. " * 8 + " Now continue.", GRAPH),
            ("操作失败，重新尝试。" * 12, "future_reasoning_core"),
        )
        for text, domain in loops:
            with self.subTest(reason="repeated_ngram", domain=domain, text=text[:60]):
                actual = check_circuit_breaker(text, domain)
                self.assertEqual((actual["decision"], actual["reason"]), ("prune", "repeated_ngram"))
        full = "\n".join(f"Evaluate transition from {i} to {i*i+1} on symbol z." for i in range(95))
        ids = tokenizer.encode(full, add_special_tokens=False).ids
        middle = tokenizer.decode(ids[:570])
        count = len(tokenizer.encode(middle, add_special_tokens=False).ids)
        self.assertTrue(512 < count < 640)
        length_cases = (
            (full, GRAPH, None),
            (middle, NFA, None),
            (full, "future_reasoning_core", None),
            (middle, GRAPH, count - 1),
        )
        for text, domain, limit in length_cases:
            with self.subTest(reason="token_limit", domain=domain, max_tokens=limit):
                actual = check_circuit_breaker(text, domain, max_tokens=limit)
                self.assertEqual((actual["decision"], actual["reason"]), ("prune", "token_limit"))
        self.assertEqual(check_circuit_breaker(middle, GRAPH)["decision"], "keep")
        self.assertEqual(check_circuit_breaker(middle, NFA, max_tokens=640)["decision"], "keep")
        self.assertEqual(check_circuit_breaker(middle, GRAPH, max_tokens=count)["decision"], "keep")
        self.assertEqual(check_circuit_breaker("Visit 1, then 2, then 1, then 3.", GRAPH)["decision"], "keep")

    def test_extractors(self):
        count_query = "Compute the number of accepting states that are active (reachable) after reading the input."
        distinct_query = "Compute the number of distinct states that are active after reading the input."
        max_query = "Compute the largest accepting state that is active after reading the input."
        examples = (
            (r"Final answer: \boxed{3 \rightarrow 7, 8}", GRAPH, "", "3 7 8"),
            ("The shortest path is node 3 → node 7 → node 8.", GRAPH, "", "3 7 8"),
            ("The path was not determined; edge 7 -> 8 has cost 3.", GRAPH, "", None),
            ("There are two accepting states active after reading the entire input word 'aaabb'.", NFA, count_query, "2"),
            ("There are two accepting states active after reading the entire input word 'aaabb'.", NFA, distinct_query, None),
            ("The largest accepting state that is active is state 4.", NFA, max_query, "4"),
            ("The largest accepting state that is active is state 4.", NFA, count_query, None),
            ("Current state: 4", NFA, max_query, None),
            (r"Final answer: \boxed{4}" + "\nAnswer: 3", NFA, count_query, None),
        )
        for text, domain, prompt, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(extract_final_answer(text, domain, prompt=prompt).answer, expected)
        self.assertEqual(extract_final_answer(r"\boxed{1}" + "\nAnswer: 2", NFA).error_tag, "AMBIGUOUS_FINAL")
        self.assertEqual(extract_final_answer("5", "other_core").error_tag, "UNSUPPORTED_DOMAIN")
        recovered = Counter()
        for row in read_jsonl(OUT / "pruner_v1_multidomain/trajectories.jsonl"):
            if "normalized_answer" in row:
                actual = extract_final_answer(row["output"], row["domain"], prompt=row["prompt"])
                self.assertEqual(actual.answer, row["normalized_answer"], row["example_id"])
                self.assertEqual(actual.parse_mode, row["parse_mode"], row["example_id"])
                recovered[row["domain"]] += 1
        self.assertTrue(all(recovered[domain] for domain in (GRAPH, NFA)))
        print(f"Extractor historical recovery replay: {dict(recovered)}", flush=True)


def manifest(status):
    candidate = json.loads((OUT / "step3a_phase1/candidate_status.json").read_text(encoding="utf-8"))["math_candidate"]
    interface = json.loads((OUT / "interface_check.json").read_text(encoding="utf-8"))["full"]["overall"]
    old_joint = json.loads((OUT / "pruner_v1_multidomain/gate_metrics.json").read_text(encoding="utf-8"))
    archived_report = MULTIDOMAIN_HEAD.with_name("pruner_v1_gate_report.md")
    frozen = all(value == "PASS" for value in status.values())
    math_policy = {
        "strategy": "frozen_single_domain_linear_head",
        "backbone": DEFAULT_MODEL.name,
        "head_path": DEFAULT_HEAD.relative_to(OUT.parent.parent).as_posix(),
        "head_sha256": sha(DEFAULT_HEAD),
        "prune_node": 256,
        "prune_threshold": MATH_THRESHOLD,
        "historical_validation": {
            "full_auroc": round(interface["auroc"], 4),
            "full_precision": round(interface["precision"], 4),
            "false_prune_rate": round(candidate["false_prune_rate"], 4),
            "token_savings_rate": round(candidate["token_savings_rate"], 4),
            "zero_false_prune_oracle_rate": .1565,
            "fraction_of_oracle": round(candidate["token_savings_rate"] / .1565, 3),
            "full_metrics_source": "outputs/interface_check.json",
            "prune_metrics_source": "outputs/step3a_phase1/candidate_status.json",
        },
    }
    return {
        "version": "pruner_v1.0",
        "variant": "layered",
        "status": "frozen" if frozen else "selfcheck_failed",
        "frozen_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds") if frozen else None,
        "compute": "CPU",
        "default_domain": "math",
        "math": math_policy,
        "symbolic": {
            "strategy": "cpu_circuit_breaker_then_offline_deterministic_verifier",
            "graph_pathfinding_max_tokens": DOMAIN_MAX_TOKENS[GRAPH],
            "finite_automaton_execution_max_tokens": DOMAIN_MAX_TOKENS[NFA],
            "other_reasoning_core_max_tokens": DEFAULT_MAX_TOKENS,
            "max_tokens_override": True,
            "tokenizer": "Qwen3-1.7B-Base",
            "repeat_rule": {
                "max_ngram_tokens": MAX_LOOP_NGRAM,
                "min_repeats": MIN_LOOP_REPEATS,
                "min_repeated_tokens": MIN_LOOP_TOKENS,
            },
            "extractor": "pruning_pipeline/extractors.py",
            "historical_validation_parse_rate": {
                GRAPH: old_joint["metrics"][GRAPH]["validation"]["parse_rate"],
                NFA: old_joint["metrics"][NFA]["validation"]["parse_rate"],
            },
        },
        "multidomain_ablation": {
            "head_path": MULTIDOMAIN_HEAD.relative_to(OUT.parent.parent).as_posix(),
            "head_sha256": sha(MULTIDOMAIN_HEAD),
            "report_path": archived_report.relative_to(OUT.parent.parent).as_posix(),
            "report_sha256": sha(archived_report),
            "default_load": False,
            "historical_math_baseline_auroc": round(interface["auroc"], 4),
            "joint_probe_validation_auroc": {
                name: round(group["validation"]["auroc"], 4) for name, group in old_joint["metrics"].items()
            },
        },
        "selfcheck": status,
    }


def main():
    guard = NoSolverImports()
    sys.meta_path.insert(0, guard)
    try:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(FreezeChecks)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    finally:
        sys.meta_path.remove(guard)
    failed = {getattr(test, 'test_case', test)._testMethodName
              for test, _ in result.errors + result.failures + result.skipped}
    status = {name: "FAIL" if method in failed else "PASS" for method, name in TEST_NAMES.items()}
    write_json(OUT / "pruner_v1_freeze_manifest.json", manifest(status))
    print(json.dumps(status), flush=True)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
