"""Record observed smoke costs and unevaluated 200M arm accounting separately."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from run_cpu_pilot import BASE, POOL, SELECTED, read_jsonl, save


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    dest = Path(__file__).resolve().parent

    def local(name):
        return json.loads((dest / name).read_text(encoding="utf-8"))

    boundary = local("isolation_and_packing.json")
    excluded = set(boundary["isolation"]["candidate_ids_to_exclude"])
    assert not excluded.intersection(SELECTED)
    pool = read_jsonl(args.project / POOL)
    eligible = [r for r in pool if r["problem_id"] not in excluded]
    clean_solve = read_jsonl(args.project / "corpus_v1/branches/branch_solve/clean_pool.jsonl")
    clean_ids = {r["meta"]["orig_problem_id"] for r in clean_solve}
    save(dest / "eligible_math_pool.json", {
        "problem_count": len(eligible), "fixed_prompt_eligibility_only": True,
        "candidate_source": POOL,
        "historical_ours_1p7b_and_clean_solve_overlap": sum(
            r["problem_id"] in clean_ids and r["repaired_model"] == BASE for r in eligible
        ),
        "historical_ours_clean_solve_overlap": sum(r["problem_id"] in clean_ids for r in eligible),
        "problems": [{k:r[k] for k in ("problem_id","template_hash","family")} for r in eligible],
    })
    labels_path = dest / "development_judgments.json"
    judged = local(labels_path.name) if labels_path.exists() else {}
    observed = {"B0": {"training_trajectories": 0}, "Ours": {
        "candidate_type": "historical_solve_only",
        "questions_with_one_retained_trajectory": len(SELECTED),
        "logged_continuation_tokens": sum(r["logged_generated_tokens"] for r in local("ours_historical_sample.json")),
        "generation_seconds": None, "execution_seconds": None, "verification_seconds": None,
        "cost_per_qualified_trajectory": None, "cost_per_million_effective_tokens": None,
        "effective_loss_tokens_after_packing": None,
    }}
    replay_path = dest / "ours_verifier_replay.json"
    if replay_path.exists():
        replay = local(replay_path.name)
        observed["Ours"]["current_verifier_replay_cpu_seconds"] = replay["verification_cpu_seconds"]
        observed["Ours"]["replayed_final_correct"] = sum(r["final_correct"] for r in replay["rows"])
    for arm in ("B2", "Polya-adapted"):
        raw = dest / f"{arm}_smoke.json"
        if not raw.exists():
            observed[arm] = {"status": "sampling_pending"}
            continue
        result = local(raw.name)
        samples = result["rows"]
        final_ok = [r for r in samples if r["final_correct"]]
        adherence = judged.get("polya_adherence", {})
        if arm == "B2":
            qualified = final_ok
        elif not final_ok or all(f"{r['problem_id']}|{r['strategy']}" in adherence for r in final_ok):
            qualified = [r for r in final_ok if adherence[f"{r['problem_id']}|{r['strategy']}"]["accept"]]
        else:
            qualified = None
        n = len(qualified) if qualified is not None else None
        generation = result["generation_batch_seconds"]
        verification = result["final_verification_seconds"]
        prompt_tokens = sum(r["prompt_tokens"] for r in samples)
        generated_tokens = sum(r["continuation_tokens"] for r in samples)
        observed[arm] = {
            "attempts": len(samples),
            "attempted_distinct_problems": len({r["problem_id"] for r in samples}),
            "outcome_correct_attempts": len(final_ok),
            "final_grades": dict(Counter(r["final_grade"] for r in samples)),
            "qualified_trajectories": n,
            "retained_counts_by_problem": dict(Counter(r["problem_id"] for r in qualified)) if qualified is not None else None,
            "measured_generation_batch_cpu_seconds": generation,
            "measured_execution_cpu_seconds": result["execution_environment_seconds"],
            "measured_final_verifier_cpu_seconds": verification,
            "attempted_prompt_tokens": prompt_tokens, "attempted_continuation_tokens": generated_tokens,
            "generation_and_verification_seconds_per_qualified_trajectory": (generation + verification)/n if n else None,
            "attempted_tokens_per_qualified_trajectory": (prompt_tokens + generated_tokens)/n if n else None,
            "effective_loss_tokens_after_packing": None,
            "cost_per_million_effective_tokens": None,
        }
        continuation_path = dest / f"{arm}_continuation_smoke.json"
        if continuation_path.exists():
            resumed = local(continuation_path.name)
            probe, = resumed["rows"]
            strategy_label = judged.get("polya_recovery_adherence")
            eligible_recovery = probe["final_correct"] and (
                arm == "B2" or bool(strategy_label and strategy_label["accept"])
            )
            time_all = generation + verification + resumed["generation_batch_seconds"] + resumed["final_verification_seconds"]
            tokens_all = prompt_tokens + generated_tokens + probe["prompt_tokens"] + probe["continuation_tokens"]
            observed[arm]["separate_continuation_check"] = {
                "problem_id": probe["problem_id"], "additional_attempts": 1,
                "outcome_correct": probe["final_correct"], "final_grade": probe["final_grade"],
                "strategy_adherence": strategy_label if arm == "Polya-adapted" else None,
                "qualifies_for_smoke": eligible_recovery,
                "additional_prefill_tokens": probe["prompt_tokens"],
                "additional_continuation_tokens": probe["continuation_tokens"],
                "combined_retained_continuation_tokens": probe["combined_generated_tokens"] if eligible_recovery else 0,
                "additional_generation_cpu_seconds": resumed["generation_batch_seconds"],
                "additional_final_verifier_cpu_seconds": resumed["final_verification_seconds"],
                "all_attempts_input_output_tokens_per_qualified": tokens_all if eligible_recovery and n == 0 else None,
                "all_attempts_generation_verification_cpu_seconds_per_qualified": time_all if eligible_recovery and n == 0 else None,
                "formal_effective_loss_tokens_after_packing": None,
            }
    model_rows = {}
    for arm in ("B0", "B0_told"):
        if (dest / f"{arm}_smoke.json").exists():
            model_rows[arm] = local(f"{arm}_smoke.json")["rows"]
    observed["B0"]["dev_prompt_counts"] = {k:len(v) for k,v in model_rows.items()}
    observed["B0"]["dev_blind_or_annotated_scores"] = judged.get("b0_state_scores")
    if judged.get("b0_state_scores"):
        state_scores = judged["b0_state_scores"].values()
        pairs = Counter((r["unhinted"], r["told_execution"]) for r in state_scores)
        observed["B0"]["dev_pair_counts"] = {f"{int(a)},{int(b)}": pairs[a,b] for a in (False,True) for b in (False,True)}

    formal = {
        "total_raw_nonpadding_tokens": 200_000_000, "shared_replay_tokens": 60_000_000,
        "graph_tokens": None, "automaton_tokens": None,
        "joint_non_replay_budget": 140_000_000,
        "math_budget_formula": "140_000_000 - graph_tokens - automaton_tokens",
        "fixed_manifest_hashes": {"replay": None,"graph": None,"automaton": None,"training_config": None},
        "execution_ready": False,
        "arm_ledgers": {
            arm: {
                "planned_consumed_tokens": 0 if arm == "B0" else 200_000_000,
                "actual_distinct_math_problems": None, "actual_trajectories_per_question": None,
                "actual_consumed_nonpadding_tokens": None, "actual_loss_tokens": None,
                "env_observation_masked_tokens": None, "cost_per_qualified_trajectory": None,
                "cost_per_million_effective_tokens": None,
            }
            for arm in ("B0", "B2", "Polya-adapted", "Ours")
        },
        "nonpadding_definition": "Packed non-padding tokens, including EOS and masked observation tokens.",
        "loss_definition": "Count actual non-ignore next-token labels after document-boundary and environment masks.",
        "cost_components": ["all generation attempts and their prompt/output tokens", "environment execution", "answer verification", "strategy or provenance review"],
        "undefined_cost_rule": "Keep null if no accepted denominator or no measured phase. Distinguish CPU seconds and GPU-card seconds.",
    }
    save(dest / "budget_ledger.json", {
        "status": "smoke_and_preparation_only", "student_base": BASE,
        "matched_math_pool_size_after_holdout_locks": len(eligible),
        "packing_dryrun_not_an_arm": boundary["packing_dryrun"],
        "observed": observed, "formal_200m": formal,
    })


if __name__ == "__main__":
    main()
