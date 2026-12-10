"""Read-only isolation, packed-token accounting, and developer rubric checks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from run_cpu_pilot import MATH_HOLDOUT, POOL, RC_HOLDOUT, read_jsonl, save


def isolation(root: Path, dest: Path) -> dict:
    from corpus_v1.decontaminate import Decontaminator, extract_13grams, extract_core_problem_body

    dev = json.loads((dest / "dev_states.json").read_text(encoding="utf-8"))
    pool = read_jsonl(root / POOL)
    private = Decontaminator()
    for holdout in (MATH_HOLDOUT, RC_HOLDOUT):
        private.register_blacklist_jsonl(root / holdout)
    train_ngrams = set()
    train_core = set()
    for row in pool:
        train_ngrams.update(extract_13grams(row["prompt"]))
        train_core.add(extract_core_problem_body(row["prompt"]).lower())
    held = private.blacklist_ngrams.keys()
    private_hits = [
        row["problem_id"] for row in pool
        if extract_13grams(row["prompt"]) & held or extract_core_problem_body(row["prompt"]).lower() in private.blacklist_bodies
    ]
    boundary = {}
    for row in dev:
        grams = extract_13grams(row["problem"])
        core = extract_core_problem_body(row["problem"]).lower()
        counts = {
            "train_13gram": len(grams & train_ngrams), "holdout_13gram": len(grams & held),
            "train_core_body": core in train_core, "holdout_core_body": core in private.blacklist_bodies,
        }
        if any(counts.values()):
            raise ValueError(f"Development prompt overlaps a reference: {row['problem_id']} -> {counts}")
        boundary[row["problem_id"]] = counts
    return {
        "candidate_core_or_13gram_hit_count": len(private_hits), "candidate_ids_to_exclude": private_hits,
        "development": boundary,
        "note": "Development IDs are hand-authored from independent structures. The new production-pool hash seal remains a separate outgoing check.",
    }


def measure_local_packing(root: Path) -> dict:
    import pyarrow.parquet as pq

    base = root / "corpus_v1/outputs"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    table = pq.read_table(base / "shards/shard_00000.parquet", columns=["cu_seqlens", "doc_boundaries", "loss_mask_spans"])
    seen = env = starts = eligible = 0
    for row in table.to_pylist():
        ends = row["cu_seqlens"]
        docs = row["doc_boundaries"]
        assert docs == [[a, b] for a, b in zip(ends, ends[1:])]
        assert ends[0] == 0 and ends[-1] <= manifest["seq_len"]
        first_positions = {a for a, _ in docs}
        masked_positions = set()
        for start, end in row["loss_mask_spans"]:
            assert any(a <= start < end <= b for a, b in docs)
            masked_positions.update(range(start, end))
        seen += ends[-1]
        starts += len(first_positions)
        env += len(masked_positions)
        eligible += ends[-1] - len(first_positions | masked_positions)
    return {
        "packs": table.num_rows, "consumed_nonpadding_tokens": seen, "masked_env_tokens": env,
        "document_starts": starts, "possible_loss_positions_after_env_and_doc_start_mask": eligible,
        "count_is_derived": True, "training_step_observed": False,
        "epoch_gate_all_pass": manifest["epoch_gate_all_pass"],
        "epoch_violations": manifest["branch_budget_report"]["epoch_violations"],
    }


def verify_development_math() -> dict:
    from sympy import Abs, Rational, expand, simplify, solve, sqrt, symbols

    x, t = symbols("x t", real=True)
    nonnegative = expand((4 - x)**2 - x - 6)
    assert nonnegative == x**2 - 9*x + 10
    nonnegative_roots = [u for u in solve(nonnegative, x) if 0 <= u <= 4]
    negative_roots = [u for u in solve((4 + x)**2 - x - 6, x) if -4 <= u < 0]
    assert len(nonnegative_roots) == len(negative_roots) == 1
    assert all(simplify(sqrt(u + 6) - (4 - Abs(u))) == 0 for u in nonnegative_roots + negative_roots)
    assert expand((2*t - 1)*(t - 2)) == 2*t**2 - 5*t + 2
    assert set(solve(2*t**2 - 5*t + 2, t)) == {Rational(1, 2), 2}
    expression = (x - 1)/(x + 2) + (x + 2)/(x - 1) - Rational(5, 2)
    assert set(solve(expression, x)) == {-5, 4}
    return {"radical_solutions": [str(r) for r in negative_roots + nonnegative_roots], "reciprocal_solutions": [-5, 4]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path.insert(0, str(root))
    out = Path(__file__).resolve().parent
    results = {
        "isolation": isolation(root, out),
        "packing_dryrun": measure_local_packing(root),
        "sympy_dev_crosscheck": verify_development_math(),
    }
    save(out / "isolation_and_packing.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
