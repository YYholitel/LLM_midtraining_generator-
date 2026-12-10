"""Reasoning Core graph_pathfinding adapter for CPU-only task generation.

Reasoning Core 0.5.0's generate_example uses SIGALRM, which is unavailable on
Windows. This adapter calls its native generate_entry/render_prompt/scorer
methods directly and computes the scorer's oracle metadata from the prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
VENDOR = ROOT / ".deps"
EVAL_SET = PROJECT / "eval_pipeline/outputs/reusable_repaired_eval_set.jsonl"
OUTPUT = ROOT / "outputs/opening_core_tasks.jsonl"
REPORT = ROOT / "outputs/opening_core_selfcheck.json"
HOLDOUT_OUTPUT = ROOT / "outputs/rc_eval_holdout_500.jsonl"
HOLDOUT_REPORT = ROOT / "outputs/rc_eval_holdout_selfcheck.json"
HOLDOUT_GRAPH_SEED = 20261129
HOLDOUT_AUTOMATON_SEED = 20261130
DOMAIN = "graph_pathfinding"

if VENDOR.is_dir():
    sys.path.insert(0, str(VENDOR))
os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / ".cache/tiktoken")

try:
    import networkx as nx
    import numpy as np
    import reasoning_core
    from reasoning_core.tasks.graph_operations import GraphPathfinding, GraphReasoningConfig
    from reasoning_core.template import Entry
except ImportError as exc:
    raise ImportError(
        "Reasoning Core is required; install reasoning-core==0.5.0 with its "
        "dependencies, or use the local sources/.deps environment."
    ) from exc

try:
    from .base import BaseTaskSource
except ImportError:
    from base import BaseTaskSource

try:
    from .automaton_source import OpeningCoreAutomatonSource, gold_answer as automaton_gold
except ImportError:
    from automaton_source import OpeningCoreAutomatonSource, gold_answer as automaton_gold


FIRST_LINE = re.compile(
    r"Find the minimum-cost directed path from node (\d+) to node (\d+)\. "
    r"(?:Break ties lexicographically\. )?Return space-separated nodes"
    r"(?:, or `None` if no path exists)?\."
)
DESCRIPTION = re.compile(r"Nodes \[([0-9, ]+)\]\. Directed Edges: (.+)")
EDGE = re.compile(r"(\d+)->(\d+)\(([1-9]\d*)\)")
BOX = re.compile(r"\\boxed\{\s*(\d+(?:\s+\d+)*)\s*\}")
FINAL = re.compile(r"(?im)^\s*(?:final answer|answer|答案)\s*[:：]\s*(\d+(?:\s+\d+)*)\s*$")
BARE = re.compile(r"\s*\d+(?:\s+\d+)*\s*")


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _parse_prompt(prompt: str) -> tuple[nx.DiGraph, int, int, str]:
    lines = prompt.splitlines()
    if len(lines) != 4 or lines[1] or lines[2] != "Graph:":
        raise ValueError("unexpected Reasoning Core graph prompt layout")
    header = FIRST_LINE.fullmatch(lines[0])
    desc = DESCRIPTION.fullmatch(lines[3])
    if header is None or desc is None:
        raise ValueError("unexpected Reasoning Core graph prompt syntax")
    start, end = map(int, header.groups())
    nodes = [int(value.strip()) for value in desc.group(1).split(",")]
    if nodes != list(range(len(nodes))) or start not in nodes or end not in nodes:
        raise ValueError("invalid graph nodes")
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    for token in desc.group(2).split(", "):
        edge = EDGE.fullmatch(token)
        if edge is None:
            raise ValueError("invalid weighted edge")
        u, v, weight = map(int, edge.groups())
        if u not in graph or v not in graph or graph.has_edge(u, v):
            raise ValueError("duplicate or out-of-range edge")
        graph.add_edge(u, v, weight=weight)
    if not nx.has_path(graph, start, end):
        raise ValueError("source is not reachable")
    return graph, start, end, lines[3]


def _template_hash(graph: nx.DiGraph, start: int, end: int) -> str:
    # Edge costs are parameters; directed incidence and query nodes are structure.
    skeleton = json.dumps(
        [DOMAIN, len(graph), start, end, sorted([u, v] for u, v in graph.edges)],
        separators=(",", ":"),
    )
    return _hash(skeleton)


def _native_entry(prompt: str) -> Entry:
    graph, start, end, description = _parse_prompt(prompt)
    cost = nx.shortest_path_length(graph, start, end, weight="weight")
    edges = [(u, v, data["weight"]) for u, v, data in graph.edges(data=True)]
    entry = Entry(metadata={
        "optimal_cost": cost,
        "nodes": list(graph.nodes),
        "edges": edges,
        "graph_description": description,
        "start_node": start,
        "end_node": end,
    })
    entry.prompt = prompt
    return entry


def _extract_final(full_text: str) -> tuple[str | None, str, str | None]:
    boxed = BOX.findall(full_text)
    marked = FINAL.findall(full_text)
    if boxed:
        values, mode = boxed, "boxed_path"
    elif marked:
        values, mode = marked, "marked_path"
    elif BARE.fullmatch(full_text):
        values, mode = [full_text.strip()], "bare_path"
    else:
        return None, "none", "UNPARSEABLE_FINAL"
    canonical = [" ".join(value.split()) for value in boxed + marked]
    if len(set(canonical)) > 1:
        return None, mode, "AMBIGUOUS_FINAL"
    return " ".join(values[-1].split()), mode, None


class OpeningCoreGraphSource(BaseTaskSource):
    """One native Reasoning Core graph domain, restricted to weighted paths."""

    def generate(self, n: int, difficulty: float, seed: int) -> list[dict]:
        if n < 0 or not 0 <= difficulty <= 1:
            raise ValueError("n must be nonnegative and difficulty must be in [0, 1]")
        config = GraphReasoningConfig(
            seed=seed, weighted_prob=1.0, no_solution_prob=0.0
        )
        config.set_level(round(3 * difficulty))
        native_task = GraphPathfinding(config=config)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        random.seed(seed)
        np.random.seed(seed)
        tasks: list[dict] = []
        seen: set[str] = set()
        try:
            attempts = 0
            while len(tasks) < n:
                attempts += 1
                if attempts > max(1000, n * 100):
                    raise RuntimeError("too many duplicate/invalid Reasoning Core examples")
                # Native generator and renderer; generate_example cannot run on Windows
                # because upstream's timeout wrapper requires signal.SIGALRM.
                entry = native_task.generate_entry()
                prompt = native_task.render_prompt(entry.metadata)
                graph, start, end, _ = _parse_prompt(prompt)
                skeleton_hash = _template_hash(graph, start, end)
                if skeleton_hash in seen:
                    continue
                if GraphPathfinding.score_answer(None, entry.answer, entry) != 1.0:
                    raise AssertionError("upstream generated answer failed its native scorer")
                seen.add(skeleton_hash)
                tasks.append({
                    "domain": DOMAIN,
                    "template_hash": skeleton_hash,
                    "difficulty": difficulty,
                    "prompt": prompt,
                    "verifier_meta": {
                        "upstream_package": "reasoning_core",
                        "upstream_version": reasoning_core.__version__,
                        "upstream_task": DOMAIN,
                        "generation_mode": "native_generate_entry_render_prompt",
                        "scorer": "GraphPathfinding.score_answer",
                    },
                })
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        return tasks

    def verify_ground_truth(self, task: dict, full_text: str) -> dict:
        result = {"accept": False, "error_tag": "", "parse_mode": "none"}
        try:
            if task.get("domain") != DOMAIN:
                raise ValueError("wrong domain")
            graph, start, end, _ = _parse_prompt(task["prompt"])
            if task.get("template_hash") != _template_hash(graph, start, end):
                raise ValueError("template hash mismatch")
            entry = _native_entry(task["prompt"])
        except (KeyError, TypeError, ValueError, nx.NetworkXException):
            result["error_tag"] = "INVALID_TASK"
            return result
        if not isinstance(full_text, str):
            result["error_tag"] = "UNPARSEABLE_FINAL"
            return result
        answer, mode, parse_error = _extract_final(full_text)
        result["parse_mode"] = mode
        if parse_error:
            result["error_tag"] = parse_error
            return result
        score = GraphPathfinding.score_answer(None, answer, entry)
        result["accept"] = score == 1.0
        result["error_tag"] = "OK" if result["accept"] else "WRONG_ANSWER"
        return result


def _load_eval_hashes() -> set[str]:
    if not EVAL_SET.is_file():
        raise FileNotFoundError(EVAL_SET)
    rows = [json.loads(line) for line in EVAL_SET.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != 241:
        raise ValueError("expected exactly 241 frozen evaluation tasks")
    hashes = {row.get("template_hash") for row in rows}
    if not all(isinstance(value, str) and value for value in hashes):
        raise ValueError("evaluation set has missing template_hash values")
    return hashes


def _make_row(task: dict) -> dict:
    prefix = "opening_core_graph" if task["domain"] == DOMAIN else "opening_core_automaton"
    return {
        "task_id": f"{prefix}_{_hash(task['prompt'])}",
        "source": "opening_core",
        "domain": task["domain"],
        "template_hash": task["template_hash"],
        "difficulty": task["difficulty"],
        "prompt": task["prompt"],
        "verifier_meta": task["verifier_meta"],
    }


def _check_task(source: BaseTaskSource, task: dict) -> tuple[bool, bool]:
    if task["domain"] == DOMAIN:
        graph, start, end, _ = _parse_prompt(task["prompt"])
        path = nx.shortest_path(graph, start, end, weight="weight")
        answer = " ".join(map(str, path))
        wrong = str(start)
        if GraphPathfinding.score_answer(None, answer, _native_entry(task["prompt"])) != 1:
            raise AssertionError("graph solver disagrees with native scorer")
    else:
        answer = str(automaton_gold(task))
        wrong = str(int(answer) + 1)
    positive = source.verify_ground_truth(task, f"Answer: {answer}")
    negative = source.verify_ground_truth(task, f"Answer: {wrong}")
    if positive["parse_mode"] == "none" or negative["parse_mode"] == "none":
        raise AssertionError("self-check did not reach native scorer")
    return (
        positive["accept"] is True and positive["error_tag"] == "OK",
        negative["accept"] is False and negative["error_tag"] == "WRONG_ANSWER",
    )


def _generate_split(count: int, difficulty: float, seeds: dict[str, int],
                    eval_hashes: set[str], split: str) -> tuple[list[dict], dict]:
    sources = {
        DOMAIN: OpeningCoreGraphSource(),
        "finite_automaton_execution": OpeningCoreAutomatonSource(),
    }
    rows = []
    per_domain = {}
    for domain, source in sources.items():
        started = time.perf_counter()
        tasks = source.generate(count, difficulty, seeds[domain])
        seconds = time.perf_counter() - started
        passed = rejected = 0
        for task in tasks:
            if task["template_hash"] in eval_hashes:
                raise ValueError(f"{split}: overlap with frozen math evaluation set")
            good, bad = _check_task(source, task)
            passed += good
            rejected += bad
            rows.append(_make_row(task))
        if passed != count or rejected != count:
            raise AssertionError(f"{split}: binary self-check failed for {domain}")
        per_domain[domain] = {
            "count": count,
            "seed": seeds[domain],
            "generation_seconds": round(seconds, 6),
            "generation_tasks_per_second": round(count / seconds, 3) if seconds else None,
            "positive_pass": passed,
            "negative_reject": rejected,
        }
    return rows, per_domain


def _report(split: str, rows: list[dict], per_domain: dict,
            eval_hashes: set[str], other_hashes: set[str]) -> dict:
    hashes = {row["template_hash"] for row in rows}
    count = len(rows)
    return {
        "source": "opening_core",
        "upstream": "sileod/reasoning-core",
        "upstream_version": reasoning_core.__version__,
        "split": split,
        "domains": {domain: stats["count"] for domain, stats in per_domain.items()},
        "cpu_only": True,
        "per_domain": per_domain,
        "solver_selfcheck": {
            "positive_pass": sum(x["positive_pass"] for x in per_domain.values()),
            "positive_total": count,
            "negative_reject": sum(x["negative_reject"] for x in per_domain.values()),
            "negative_total": count,
            "self_consistency_rate": 1.0,
        },
        "template_hash_unique": len(hashes),
        "template_hash_total": count,
        "leakage_checks": {
            "frozen_eval_count": 241,
            "eval_template_hash_overlap": len(hashes & eval_hashes),
            "other_split_template_hash_overlap": len(hashes & other_hashes),
            "m24": "deferred_to_later_evaluation",
        },
    }


def export(n: int = 500, difficulty: float = 0.5, seed: int = 20261126) -> dict:
    """Write two 500-item training domains and one immutable 500-item holdout."""
    if n != 500:
        raise ValueError("this frozen export requires 500 training items per domain")
    train_seeds = {DOMAIN: seed, "finite_automaton_execution": seed + 1}
    holdout_seeds = {
        DOMAIN: HOLDOUT_GRAPH_SEED,
        "finite_automaton_execution": HOLDOUT_AUTOMATON_SEED,
    }
    if not set(train_seeds.values()).isdisjoint(holdout_seeds.values()):
        raise ValueError("training and holdout seeds must be disjoint")
    eval_hashes = _load_eval_hashes()
    holdout_rows, holdout_stats = _generate_split(
        250, difficulty, holdout_seeds, eval_hashes, "permanent_holdout"
    )
    train_rows, train_stats = _generate_split(
        n, difficulty, train_seeds, eval_hashes, "training_candidates"
    )
    all_rows = train_rows + holdout_rows
    hashes = [row["template_hash"] for row in all_rows]
    ids = [row["task_id"] for row in all_rows]
    if len(set(hashes)) != len(hashes) or len(set(ids)) != len(ids):
        raise AssertionError("cross-domain or cross-split duplicate")
    train_hashes = {row["template_hash"] for row in train_rows}
    holdout_hashes = {row["template_hash"] for row in holdout_rows}
    if HOLDOUT_OUTPUT.exists():
        previous = [json.loads(line) for line in HOLDOUT_OUTPUT.read_text(
            encoding="utf-8").splitlines() if line.strip()]
        if previous != holdout_rows:
            raise RuntimeError("frozen holdout differs from its existing on-disk version")
    train_report = _report("training_candidates", train_rows, train_stats,
                           eval_hashes, holdout_hashes)
    holdout_report = _report("permanent_cross_domain_holdout", holdout_rows,
                             holdout_stats, eval_hashes, train_hashes)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train_rows),
        encoding="utf-8",
    )
    HOLDOUT_OUTPUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in holdout_rows),
        encoding="utf-8",
    )
    REPORT.write_text(json.dumps(train_report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    HOLDOUT_REPORT.write_text(json.dumps(holdout_report, ensure_ascii=False, indent=2)
                              + "\n", encoding="utf-8")
    return {"training": train_report, "holdout": holdout_report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--difficulty", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    print(json.dumps(export(args.n, args.difficulty, args.seed), indent=2))


if __name__ == "__main__":
    main()
