"""Offline checks for the paper. No model calls or changes to benchmark scores.

Run from the repository root with python paper/scripts/audit_pairs.py.
Pass --raw for another unpacked A100 return directory, --out for a new CSV.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

PAPER = Path(__file__).resolve().parents[1]
BENCH = PAPER.parent / "benchmark/reasoning_control_bench"
sys.path.insert(0, str(BENCH))
from metrics import score_step_suite  # noqa: E402

SUITES = {"original_step": 100, "extension_step": 200, "multistep_sixdomain": 120}
STAGES = ("stage1_core", "stage6_backflow_sft/post_stage1_core")


def multistep_controls(rows):
    """Restrict the negative pool, then repeat the main contrast omitting each domain."""
    labels = {}
    for r in rows:
        label = (r["family"], r["template"])
        if labels.setdefault(r["pair_id"], label) != label:
            raise ValueError("inconsistent pair metadata")
    positive = [r for r in rows if r["truth"]]
    negative = [r for r in rows if not r["truth"]]

    def compare(x, y):
        return (x["score"] > y["score"]) + 0.5 * (x["score"] == y["score"])

    off = [
        (a, b, compare(a, b))
        for a in positive
        for b in negative
        if a["pair_id"] != b["pair_id"]
    ]
    same_domain = [(a, b, w) for a, b, w in off if a["family"] == b["family"]]
    same_template = [w for a, b, w in same_domain if a["template"] == b["template"]]
    assert len(same_domain) == 120 * 19 and len(same_template) == 120 * 4
    result = {
        "same_domain_cross": mean(w for _, _, w in same_domain),
        "same_template_cross": mean(same_template),
    }
    for domain in sorted({a["family"] for a in positive}):
        within = [
            compare(a, b)
            for a in positive
            if a["family"] != domain
            for b in negative
            if a["pair_id"] == b["pair_id"]
        ]
        across = [w for a, b, w in off if domain not in (a["family"], b["family"])]
        assert len(within) == 100 and len(across) == 100 * 99
        result["gap_without_" + domain] = mean(within) - mean(across)
    return result


def audit(folder, suite, reference):
    rows = [
        json.loads(line)
        for line in (folder / (suite + ".jsonl")).read_bytes().splitlines()
    ]
    pairs = {}
    for r in rows:
        i, sign = r["pair_id"], r["truth"]
        if type(sign) is not bool or sign in pairs.setdefault(i, {}):
            raise ValueError(f"Invalid or duplicate label for {i}")
        assert math.isfinite(r["score"])
        pairs[i][sign] = r["score"]
    n = SUITES[suite]
    assert len(pairs) == n and len(rows) == 2 * n
    t, f = zip(*[(p[True], p[False]) for p in pairs.values()])
    m = score_step_suite(rows)
    for k in (
        "pairwise_rank",
        "indep_0",
        "oracle_calib_b",
        "oof_5fold_cv",
        "auroc",
        "accept_right",
        "reject_wrong",
        "icc_drift_share",
    ):
        assert m[k] == reference[k], (folder, suite, k)
    rank = sum(x > y for x, y in zip(t, f))
    ties = sum(x == y for x, y in zip(t, f))
    joint = sum(x > 0 > y for x, y in zip(t, f))
    straddle = joint + sum(x < 0 < y for x, y in zip(t, f))
    # Conditional on unordered pair scores, average over both possible orientations.
    null = (n - ties - straddle) / (2 * n)
    cross = sum(
        (x > y) + 0.5 * (x == y)
        for i, x in enumerate(t)
        for j, y in enumerate(f)
        if i != j
    ) / (n * (n - 1))
    within = (rank + 0.5 * ties) / n
    assert abs((within + (n - 1) * cross) / n - m["auroc"]) <= 0.0000500001
    assert joint == m["indep_0"] <= m["oracle_calib_b"] <= rank == m["pairwise_rank"]
    return dict(
        n=n,
        ranked=rank,
        tied=ties,
        joint=joint,
        straddling=straddle,
        accept_right=m["accept_right"],
        reject_wrong=m["reject_wrong"],
        oracle=m["oracle_calib_b"],
        oof=m["oof_5fold_cv"],
        variance_ratio=m["icc_drift_share"],
        matched=within,
        unmatched=cross,
        matched_minus_unmatched=within - cross,
        balanced_zero=(m["accept_right"] + m["reject_wrong"]) / (2 * n),
        gap=(rank - joint) / n,
        swap_null_gap=null,
        above_swap=(rank - joint) / n - null,
        **(multistep_controls(rows) if suite == "multistep_sixdomain" else {}),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raw", type=Path, default=PAPER.parent / "outputs/a100_return_20261229"
    )
    ap.add_argument("--out", type=Path, default=PAPER / "tables/pair_controls.csv")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable the full audit.")
    records = []
    for stage in STAGES:
        results = json.loads(
            (BENCH / "results_a100_20261229" / stage / "summary.json").read_bytes()
        )
        ref = {
            (r["name"], r["protocol"]): r["metrics"]
            for r in results
            if r["protocol"].endswith("_logit")
        }
        seen = set()
        for folder in sorted((args.raw / stage / "raw").glob("*_logit")):
            meta = json.loads((folder / "meta.json").read_bytes())
            key = meta["name"], meta["protocol"]
            assert key not in seen
            seen.add(key)
            for suite in SUITES:
                record = audit(folder, suite, ref[key][suite])
                records.append(
                    dict(
                        stage=stage,
                        model=key[0],
                        protocol=key[1],
                        suite=suite,
                        **record,
                    )
                )
        assert seen == set(ref)
    assert len(records) == 63
    with args.out.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in records for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(records)
    ms = [
        r
        for r in records
        if r["suite"] == "multistep_sixdomain" and r["stage"] == STAGES[0]
    ]
    for k in ms[0]:
        if k.startswith(("same_", "gap_without_")):
            print(k, round(100 * mean(r[k] for r in ms), 3))
    for suite in SUITES:
        group = [r for r in records if r["stage"] == STAGES[0] and r["suite"] == suite]
        print(suite, "n protocols", len(group), "ties", sum(r["tied"] for r in group))
        print("mean joint", mean(100 * r["joint"] / r["n"] for r in group))
        for k in (
            "matched",
            "unmatched",
            "matched_minus_unmatched",
            "balanced_zero",
            "gap",
            "swap_null_gap",
            "above_swap",
        ):
            values = [r[k] * 100 for r in group]
            print("mean", k, round(mean(values), 3))
            print(
                k,
                "min/median/max",
                *(round(q, 2) for q in (min(values), median(values), max(values))),
            )
    for r in records:
        if r["suite"] == "multistep_sixdomain" and (
            r["stage"] == STAGES[1] or "Qwen3-14" in r["model"]
        ):
            print(
                r["model"],
                r["protocol"],
                *[
                    round(r[k] * 100, 3)
                    for k in (
                        "matched",
                        "unmatched",
                        "balanced_zero",
                        "gap",
                        "swap_null_gap",
                        "above_swap",
                    )
                ],
            )


if __name__ == "__main__":
    main()
