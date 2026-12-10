"""CPU regression tests for the frozen development set and math preparation inputs."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from freeze_baseline import CONFIG, DEV, PROMPTS, PROMPT_FIELDS, digest, generation_jobs, load_frozen
from run_cpu_pilot import ASSIGNED, B2_INSTRUCTION, BASE, INSTRUCTION, MATH_HOLDOUT, POOL, RC_HOLDOUT, read_jsonl, render_eval

BUNDLE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("BASELINE_TEST_PROJECT", str(BUNDLE.parent))).resolve()


class FrozenBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_frozen(BUNDLE)
        cls.dev = json.loads((BUNDLE / DEV).read_bytes())
        cls.pool = read_jsonl(BUNDLE / PROMPTS)

    def test_development_size_and_state_format(self):
        self.assertEqual(self.config["state_eval"]["max_new_tokens"], 384)
        self.assertEqual(len(self.dev), 8)
        self.assertEqual(sum(len(task["states"]) for task in self.dev), 16)
        self.assertEqual(len({task["template_hash"] for task in self.dev}), 8)
        for task in self.dev:
            for state in task["states"]:
                self.assertTrue(state["acceptable"] and state["reject"])
                self.assertEqual(
                    render_eval(task, state, False),
                    f"{INSTRUCTION}\n\n题目：{task['problem']}\n当前进度：{state['state']}",
                )
                self.assertTrue(render_eval(task, state, True).startswith(render_eval(task, state, False) + "\n"))

    def test_archived_b0_prompts_unchanged(self):
        archive = json.loads((BUNDLE / "B0_smoke.json").read_bytes())
        self.assertEqual(archive["max_new_tokens"], 112)
        rendered = {(task["problem_id"], state["state_id"]): render_eval(task, state, False)
                    for task in self.dev for state in task["states"]}
        for row in archive["rows"]:
            self.assertEqual(rendered[row["problem_id"], row["state_id"]], row["input"])

    def test_prompt_only_pool(self):
        expected = json.loads((BUNDLE / "eligible_math_pool.json").read_bytes())["problems"]
        self.assertEqual(len(self.pool), 715)
        self.assertEqual({r["problem_id"] for r in self.pool}, {r["problem_id"] for r in expected})
        self.assertEqual(len({r["template_hash"] for r in self.pool}), 715)
        self.assertTrue(all(set(r) == PROMPT_FIELDS for r in self.pool))
        self.assertEqual(self.config["formal_math_pool"]["legacy_fallback_4b_transcripts_excluded"], 146)
        self.assertEqual(self.config["formal_math_pool"]["legacy_transcripts_carried"], 0)
        self.assertEqual(digest(PROJECT / POOL), self.config["formal_math_pool"]["source_pool_sha256"])

    def test_both_formal_arms_use_same_questions(self):
        b2 = list(generation_jobs(BUNDLE, "B2"))
        polya = list(generation_jobs(BUNDLE, "Polya-adapted"))
        self.assertEqual(len(b2), 715)
        self.assertEqual(len(polya), 1430)
        expected = {r["problem_id"]: r for r in self.pool}
        by_id = {r["problem_id"]: r for r in b2}
        self.assertEqual(by_id.keys(), expected.keys())
        methods = {pid: set() for pid in by_id}
        for row in b2:
            self.assertIsNone(row["strategy"])
            self.assertEqual(row["teacher_model"], BASE)
            self.assertEqual(row["input"], B2_INSTRUCTION + expected[row["problem_id"]]["problem"])
        for row in polya:
            pid = row["problem_id"]
            self.assertEqual(row["teacher_model"], BASE)
            self.assertTrue(row["input"].startswith(by_id[pid]["input"] + "\n"))
            methods[pid].add(row["strategy"])
        for pid, choices in methods.items():
            self.assertEqual(choices, set(ASSIGNED[expected[pid]["family"]]))

    def test_reject_wrong_model_and_uncontrolled_arm(self):
        for arm in ("B2", "Polya-adapted"):
            with self.assertRaisesRegex(ValueError, "frozen 1.7B"):
                list(generation_jobs(BUNDLE, arm, "Qwen3-4B-Base"))
        with self.assertRaisesRegex(ValueError, "Formal generation requires"):
            list(generation_jobs(BUNDLE, "Ours"))

    def test_detect_post_freeze_changes(self):
        with tempfile.TemporaryDirectory(prefix="baseline_freeze_test_") as tmp:
            target = Path(tmp)
            for filename in (CONFIG, DEV, PROMPTS):
                shutil.copyfile(BUNDLE / filename, target / filename)
            with (target / DEV).open("ab") as file:
                file.write(b"\n")
            with self.assertRaisesRegex(ValueError, "Frozen SHA-256 mismatch"):
                load_frozen(target)
            shutil.copyfile(BUNDLE / DEV, target / DEV)
            config = json.loads((target / CONFIG).read_bytes())
            config["state_eval"]["max_new_tokens"] = 112
            (target / CONFIG).write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid frozen"):
                load_frozen(target)

    def test_real_holdout_protection(self):
        sys.path.insert(0, str(PROJECT))
        from corpus_v1.decontaminate import Decontaminator, extract_13grams, extract_core_problem_body

        held = Decontaminator()
        self.assertEqual(held.register_blacklist_jsonl(PROJECT / MATH_HOLDOUT), 241)
        self.assertEqual(held.register_blacklist_jsonl(PROJECT / RC_HOLDOUT), 500)
        train = read_jsonl(PROJECT / POOL)
        train_ngrams = set().union(*(extract_13grams(r["prompt"]) for r in train))
        train_bodies = {extract_core_problem_body(r["prompt"]).lower() for r in train}
        train_hashes = {r["template_hash"] for r in train}
        train_ids = {r["problem_id"] for r in train}
        overlap_frames = [(r["template_hash"], r["problem"]) for r in self.pool + self.dev]
        for template_hash, question in overlap_frames:
            self.assertNotIn(template_hash, held.blacklist_hashes)
            self.assertNotIn(extract_core_problem_body(question).lower(), held.blacklist_bodies)
            self.assertFalse(extract_13grams(question) & held.blacklist_ngrams.keys())
        for item in self.dev:
            self.assertNotIn(item["problem_id"], train_ids)
            self.assertNotIn(item["template_hash"], train_hashes)
            self.assertNotIn(extract_core_problem_body(item["problem"]).lower(), train_bodies)
            self.assertFalse(extract_13grams(item["problem"]) & train_ngrams)

    def test_added_reference_math(self):
        from sympy import Abs, Rational, atan, diff, exp, expand, limit, log, simplify, solve, sqrt, symbols

        x, a = symbols("x a", real=True)
        self.assertEqual(solve(x*x - 1 - 2**3, x), [-3, 3])
        self.assertEqual(simplify(diff(atan(x**3 + 2*x), x) - (3*x*x + 2)/(1 + (x**3 + 2*x)**2)), 0)
        self.assertEqual(simplify(diff(log(1+x*exp(x)), x) - (x + 1)*exp(x)/(1+x*exp(x))), 0)
        self.assertEqual(simplify((2-x) + (x+1)), 3)
        original = Abs(x-2) + Abs(x+1)
        self.assertEqual([original.subs(x, val) for val in (-2, 3)], [5, 5])
        self.assertEqual(limit((sqrt(1+3*x)-1)/x, x, 0), Rational(3, 2))
        residual = expand((a-1)*(x+2) - (a+1)*(2*x-1))
        self.assertEqual(simplify(residual + (a+3)*x - (3*a-1)), 0)
        self.assertEqual(residual.subs(a, -3), -10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
