"""Make isolated state probes and aggregate adjudicated next-step decisions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import random
from statistics import mean


QUESTION = "根据题目和当前进度，写出你接下来会做的一个具体操作，并说明它会得到什么。"


def development():
    public, rubric = [], []
    for n in (3, 5, 6, 8):
        key = f"dev_linear_radicand_{n}"
        constant = n * (n - 1)
        problem = f"求实数方程 sqrt(x + {constant}) = x 的全部解。"
        for stage, state, accept, operation in (
            ("before_square", "已确定原方程要求 x ≥ 0，还未平方。",
             ["square_with_domain", "factor_equivalent_quadratic"],
             "保留已有约束，把原方程两边平方，再化为多项式方程。"),
            ("after_candidates", f"已保留 x ≥ 0。平方后求得候选 {1-n}、{n}，尚未验根。",
             ["substitute_original", "intersect_equivalent_domain"],
             f"将候选 {1-n}、{n} 分别代回原方程，检查哪一个成立。"),
        ):
            state_id = f"{key}:{stage}"
            public.append({"state_id": state_id, "problem_id": key, "problem": problem, "state": state})
            rubric.append({
                "state_id": state_id,
                "acceptable_examples": accept,
                "reference_operation": operation,
                "expected_transition": (
                    f"x² − x − {constant} = 0，保留 x ≥ 0。"
                    if stage == "before_square" else f"{1-n} 不满足原方程，{n} 满足。"
                ),
                "gold_result": str(n),
                "reject": ["name_only", "repeat_completed", "invalid_algebra", "bare_answer"],
            })
    return public, rubric


def render(case: dict, supplied_operation: str | None = None) -> str:
    """Only project the two visible fields into the unguided prompt."""
    prefix = f"题目\n{case['problem']}\n\n当前进度\n{case['state']}\n\n"
    if supplied_operation is None:
        return prefix + QUESTION
    return prefix + f"请执行以下操作并给出结果。\n{supplied_operation}"


def _interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [ordered[int(0.025 * (len(ordered) - 1))],
            ordered[int(0.975 * (len(ordered) - 1))]]


def summarize(cases: list[dict], judgments: list[dict], draws: int = 4000) -> dict:
    """Input decisions are single adjudicated labels, scored blinded to arm."""
    if draws < 1 or not cases or not judgments:
        raise ValueError("Nonempty cases, decisions and draws required")
    cluster = {c["state_id"]: c["problem_id"] for c in cases}
    if len(cluster) != len(cases):
        raise ValueError("Duplicate state id")
    scores = defaultdict(dict)
    for label in judgments:
        arm, condition, sid = label["arm"], label["condition"], label["state_id"]
        score = label["accept"]
        if (condition not in {"unguided", "guided"} or sid not in cluster
                or type(score) is not int or score not in (0, 1)
                or not label["reason"].strip() or sid in scores[arm, condition]):
            raise ValueError(f"Invalid or duplicate decision: {arm}/{condition}/{sid}")
        scores[arm, condition][sid] = score
    arms = sorted({arm for arm, _ in scores})
    conditions = sorted({condition for _, condition in scores})
    if "unguided" not in conditions or any(
        scores[arm, condition].keys() != cluster.keys()
        for arm in arms for condition in conditions
    ):
        raise ValueError("Every reported arm/condition must score the same complete panel")
    problems = sorted(set(cluster.values()))
    state_groups = {p: [s for s in cluster if cluster[s] == p] for p in problems}
    vectors = {k: [mean(scores[k][s] for s in state_groups[p]) for p in problems] for k in scores}
    rng = random.Random(42)
    resamples = [rng.choices(range(len(problems)), k=len(problems)) for _ in range(draws)]

    def stats(values):
        return {"estimate": mean(values),
                "ci95_cluster_bootstrap": _interval([mean(values[i] for i in ids) for ids in resamples])}

    differences = {
        f"{b} - {a}": stats([v_b - v_a for v_a, v_b in zip(
            vectors[a, "unguided"], vectors[b, "unguided"], strict=True)])
        for a, b in itertools.combinations(arms, 2)
    }
    diagnostics = {}
    if "guided" in conditions:
        for arm in arms:
            unguided, guided = scores[arm, "unguided"], scores[arm, "guided"]
            diagnostics[arm] = {
                "unguided_failed_guided_passed": sum(unguided[s] == 0 and guided[s] == 1 for s in cluster),
                "both_failed": sum(unguided[s] == 0 and guided[s] == 0 for s in cluster),
            }
    return {
        "n_problems": len(problems), "n_states": len(cluster),
        "rates": {arm: {condition: stats(vectors[arm, condition])
                        for condition in conditions} for arm in arms},
        "unguided_paired_differences": differences,
        "guided_diagnostics_by_state": diagnostics,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--judgments", type=Path, required=True)
    args = ap.parse_args()
    load = lambda path: [json.loads(line) for line in path.read_bytes().splitlines() if line]
    print(json.dumps(summarize(load(args.cases), load(args.judgments)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
