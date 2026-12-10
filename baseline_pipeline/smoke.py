"""Replay the decision-to-packing contract on four CPU development records."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from . import choice_eval
from .alignment import MODEL, REPLAY, TOTAL, file_sha, packed_row_counts


MATH_HOLDOUT = "eval_pipeline/outputs/reusable_repaired_eval_set.jsonl"
RC_HOLDOUT = "sources/outputs/rc_eval_holdout_500.jsonl"
TRAIN = "eval_pipeline/outputs/repaired_train_candidates.jsonl"
CANONICAL = "eval_pipeline/outputs/generated_3000_problems_seed2026.jsonl"
BASELINE = "eval_pipeline/outputs/real_3000/B0_auto_cue_verified.jsonl"
CORE_POOL = "sources/outputs/opening_core_tasks.jsonl"
STRATEGIES = {
    "transcendental_sub_integral": (
        "拆解被积式的结构，明确各部分的关系。", "从可能的原函数逆推并用求导验证。"),
    "domain_constrained_eq": (
        "拆解为约束、候选解和检验三个子问题。", "引入辅助量并保留原条件，以便解释转化后的结果。"),
    "parametric_simplification": (
        "分开处理条件和待化简的各项。", "设置中间表达式，说明如何消去它并验证结果。"),
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def jsonl(path: Path, rows: list[dict]):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def json_report(path: Path, doc: dict):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def binary(accept, tag):
    if type(accept) is not bool or not isinstance(tag, str) or not tag:
        raise ValueError(f"Expected a Boolean verdict and nonempty tag, got {accept!r}, {tag!r}")
    return {"accept": int(accept), "reject_tag": "NONE" if accept else tag}


def terminal_verdict(task: dict, output: str, verifier, blocked: set[str], **generation) -> dict:
    """Project the frozen math and symbolic oracles onto one binary contract."""
    if not task.get("template_hash"):
        raise ValueError("Task needs a template_hash")
    if task["template_hash"] in blocked:
        return binary(False, "HOLDOUT_TEMPLATE")
    domain = task.get("domain", "math")
    if domain == "math":
        from menv_v2.schemas import ProblemSpec

        result = verifier.verify(ProblemSpec.from_dict(task), output, **generation)
        return binary(result.accept, result.reject_tag)
    if domain == "graph_pathfinding":
        from sources.opening_core_adapter import OpeningCoreGraphSource

        oracle = OpeningCoreGraphSource()
    elif domain == "finite_automaton_execution":
        from sources.automaton_source import OpeningCoreAutomatonSource

        oracle = OpeningCoreAutomatonSource()
    else:
        raise ValueError(f"Unsupported verifier domain: {domain}")
    answer = oracle.verify_ground_truth(task, output)
    return binary(answer["accept"], answer["error_tag"])


def step(state: str, action: str, feedback: str, next_state: str, origin: str, actor: str) -> dict:
    if origin not in {"model_initiated", "prompt_guided", "env_triggered"}:
        raise ValueError(f"Unknown origin: {origin}")
    if origin == "model_initiated" and actor != "model":
        raise ValueError("Autonomous model actions require a captured model event")
    return {"state": state, "action": action, "feedback": feedback, "next_state": next_state,
            "step_origin": origin, "actor": actor}


def equation_trace(task: dict, use_environment: bool) -> tuple[str, list[dict], str | None]:
    """Execute a fixed math routine on a canonical radical equation. No model code runs."""
    import sympy as sp
    from menv_v2.verifier import parse_math_expr

    equation = re.search(r"\$\$(.+?)\$\$", task["prompt"], re.S)[1]
    lhs, rhs = [parse_math_expr(part, ("x",))[0] for part in equation.split("=")]
    if lhs is None or rhs is None or len(lhs.free_symbols | rhs.free_symbols) != 1:
        raise ValueError("Expected a canonical one-variable radical equation")
    (x,) = lhs.free_symbols | rhs.free_symbols
    inequality = sp.solve_univariate_inequality(rhs >= 0, x, relational=True)
    squared = sp.expand(rhs**2 - lhs**2)
    candidates = sp.solve(squared, x)
    valid = [c for c in candidates if sp.simplify(lhs.subs(x, c) - rhs.subs(x, c)) == 0]
    if not candidates or not valid:
        raise ValueError("Fixture must contain candidates and a real solution")
    constraint = sp.latex(inequality)
    derivation = rf"For the original square root, require ${constraint}$. Squaring under this restriction gives ${sp.latex(squared)} = 0$."
    work = f"Solving the polynomial produces candidates {', '.join(map(str, candidates))}."
    observation = None
    details = [
        step("Original equation.", "Separate the sign constraint from the squared equation.",
             derivation, "Constraint and polynomial recorded.", "prompt_guided", "programmatic_reference"),
        step("Constraint and polynomial recorded.", "Solve the polynomial.", work,
             "Candidate roots available.", "prompt_guided", "programmatic_reference"),
    ]
    lines = [derivation, work]
    if use_environment:
        evaluations = "; ".join(
            f"x={c}, lhs={sp.simplify(lhs.subs(x, c))}, rhs={sp.simplify(rhs.subs(x, c))}"
            for c in candidates
        )
        # End with a numeral so the frozen tokenizer can mask the exact observation
        # without pulling in the next newline as part of a bracket token.
        observation = f"Observation: {evaluations}"
        lines.extend(["Check each candidate in the original equation.", observation])
        details.append(step("Candidate roots available.", "Substitute both candidates into the original equation.",
                            observation, "The two sides are known at both candidates.",
                            "env_triggered", "sympy_fixed_operation"))
    conclusion = f"Retain only the original-equation solution(s): {', '.join(map(str, valid))}."
    lines.extend([f"Correction: {conclusion}" if use_environment else conclusion,
                  r"\boxed{\{" + ",".join(map(str, valid)) + r"\}}"])
    details.append(step("Candidate roots available." if observation is None else details[-1]["next_state"],
                        "Apply the original equation constraint.", conclusion, "Final solution set.",
                        "prompt_guided", "programmatic_reference"))
    return "\n".join(lines), details, observation


def generation_requests(candidates: list[dict], output: Path):
    b2, polya = [], []
    for task in sorted(candidates, key=lambda item: item["problem_id"]):
        for sample, strategy in enumerate(STRATEGIES[task["family"]]):
            common = {"problem_id": task["problem_id"], "sample_index": sample,
                      "model": MODEL, "seed": 42, "max_tokens": 2048,
                      "temperature": 0.6, "top_p": 0.95}
            problem = task["prompt"]
            b2.append({**common, "prompt": "请解答下面的问题，写出解题过程和最终答案。" + problem})
            polya.append({**common, "prompt": "请解答下面的问题，写出解题过程和最终答案。"
                           + f"请采用以下方法：{strategy}\n{problem}"})
    jsonl(output / "b2_requests.jsonl", b2)
    jsonl(output / "polya_adapted_requests.jsonl", polya)
    return {"B2": len(b2), "Polya-adapted": len(polya), "generated_this_run": 0}


def force(ok: bool, detail):
    if not ok:
        raise AssertionError(detail)


def run(project: Path, output: Path, data_root: Path | None) -> dict:
    import yaml
    import pyarrow.parquet as pq
    from corpus_v1.clean_and_dedup import clean_and_deduplicate
    from corpus_v1.decontaminate import Decontaminator
    from corpus_v1.deshell import deshell_corpus
    from corpus_v1.pack_shards import (Qwen3CpuTokenizer, pack_sequences_best_fit,
                                       verify_parquet_env_obs_loss_mask, write_parquet_shards)
    from corpus_v1.schema import CorpusRecord
    from menv_v2.verifier import MathVerifier
    from sources.opening_core_adapter import OpeningCoreGraphSource, _check_task
    from sources.automaton_source import OpeningCoreAutomatonSource

    config = project / "configs/exp_config_v1.yaml"
    protected = [config, project / "menv_v2/verifier.py", project / MATH_HOLDOUT, project / RC_HOLDOUT]
    before = [file_sha(p) for p in protected]
    gate = yaml.safe_load(config.read_bytes())["verifier"]
    force(gate.get("frozen") is True and gate["version"] == MathVerifier.version == "verifier_v1.0", gate)
    verifier = MathVerifier()
    decon = Decontaminator()
    counts = {name: decon.register_blacklist_jsonl(project / name, key)
              for name, key in ((MATH_HOLDOUT, "math241"), (RC_HOLDOUT, "rc500"))}
    force(list(counts.values()) == [241, 500] and len(decon.blacklist_hashes) == 741, counts)
    blacklist = set(decon.blacklist_hashes)
    math_pool = read_jsonl(project / TRAIN)
    canon = {r["problem_id"]: r for r in read_jsonl(project / CANONICAL)}
    core = read_jsonl(project / CORE_POOL)
    for row in math_pool:
        force(row["template_hash"] == canon[row["problem_id"]]["template_hash"]
              and row["prompt"] == canon[row["problem_id"]]["prompt"], row["problem_id"])
    force(not {x["template_hash"] for x in math_pool + core} & blacklist, "Pool overlaps holdout")

    pos = canon["menv2_B_291_092a3516"]
    good = terminal_verdict(pos, r"\boxed{6}", verifier, blacklist)
    bad = terminal_verdict(pos, r"\boxed{2}", verifier, blacklist)
    collision = terminal_verdict({**pos, "template_hash": sorted(blacklist)[0]},
                                 r"\boxed{6}", verifier, blacklist)
    force([good["accept"], bad["accept"], collision["accept"]] == [1, 0, 0], (good, bad, collision))
    force(collision["reject_tag"] == "HOLDOUT_TEMPLATE", collision)
    symbolic = {}
    for domain, oracle in (("graph_pathfinding", OpeningCoreGraphSource()),
                           ("finite_automaton_execution", OpeningCoreAutomatonSource())):
        example = next(r for r in core if r["domain"] == domain)
        checked = _check_task(oracle, example)
        force(checked == (True, True), (domain, checked))
        symbolic[domain] = {"positive_accepted": checked[0], "negative_rejected": checked[1]}

    repair = {r["problem_id"]: r for r in math_pool}["menv2_B_301_a72f524a"]
    old = next(row for row in read_jsonl(project / BASELINE) if row["problem_id"] == repair["problem_id"])
    old_result = old["verification_record"]
    force(old_result["accept"] is False and repair["repaired_accept"] is True, old_result)
    fixtures = [
        ("branch_decomp", "menv2_B_291_092a3516"),
        ("branch_env", "menv2_B_976_6cc1bff9"),
        ("branch_solve", "menv2_B_954_b97969c9"),
        ("branch_self_verify", repair["problem_id"]),
    ]
    records = []
    for branch, pid in fixtures:
        task = canon[pid]
        start = perf_counter()
        obs = None
        if branch in {"branch_decomp", "branch_env"}:
            answer, events, obs = equation_trace(task, branch == "branch_env")
        elif branch == "branch_solve":
            answer = task["certificate"]["reference_solution"]
            events = [step("Original rational equation.",
                           "Apply the denominator constraints and solve the cleared polynomial.",
                           answer, "Verified solution set.", "prompt_guided", "reference_certificate")]
        else:
            answer = repair["repaired_output"]
            note = "Recheck the domain and test any candidate roots in the original equation before concluding."
            force(note in repair["repair_prompt"], "Repair is not the expected neutral prompt")
            events = [step(f"Prior sampled attempt ended with {old_result['outcome_grade']}.",
                           note, "Archived revision was sampled following the check instruction.",
                           "Revised solution submitted to the frozen verifier.", "prompt_guided", "model")]
            events[0]["prior_attempt_sha256"] = hashlib.sha256(old["raw_output"].encode()).hexdigest()
        assembly_seconds = perf_counter() - start
        start = perf_counter()
        verdict = terminal_verdict(task, answer, verifier, blacklist)
        force(verdict["accept"] == 1, (pid, verdict))
        verification_seconds = perf_counter() - start
        text = "Problem:\n" + task["prompt"] + "\n\nSolution:\n" + answer
        spans = None if obs is None else [[text.index(obs), text.index(obs) + len(obs)]]
        records.append(CorpusRecord(
            doc_id=f"smoke:{branch}:{pid}", source="decision_cpu_development",
            domain="math", branch=branch, difficulty=0.5, template_hash=task["template_hash"],
            sha256="", token_len=0, text=text, step_origin=events[-1]["step_origin"],
            env_obs_spans=spans,
            env_feedback_events=[event for event in events if event["step_origin"] == "env_triggered"],
            meta={"problem_id": pid, "prompt": task["prompt"], "steps": events,
                  "verdict": verdict, "env_obs": obs, "difficulty_is_placeholder": True,
                  "cpu_assembly_seconds": assembly_seconds, "cpu_verification_seconds": verification_seconds},
        ))

    jsonl(output / "smoke_traces_before_corpus.jsonl", [r.to_dict() for r in records])
    clean, hygiene = clean_and_deduplicate(records)
    clean, audit = decon.filter_and_audit(clean, audit_report_path=output / "decon_audit_report.json")
    clean, shells = deshell_corpus(clean)
    force(len(clean) == 4 and audit["post_decon_verification"]["zero_overlap_verified"]
          and shells["all_clean_verified"], (hygiene, audit, shells))
    for record in clean:
        if record.branch == "branch_env":
            force([record.text[a:b] for a, b in record.env_obs_spans] == [record.meta["env_obs"]],
                  "Character spans changed the observation")
    tok_path = project / "models/Qwen3-1.7B-Base/tokenizer.json"
    tokenizer = Qwen3CpuTokenizer(tok_path)
    ids, spans, elapsed = tokenizer.tokenize_records(clean)
    packed, pack_stats = pack_sequences_best_fit(list(zip(clean, ids, spans, strict=True)))
    shards = output / "smoke_shards"
    force(not shards.exists(), "Use an empty output directory for smoke shards")
    write_parquet_shards(packed, shards)
    mask = verify_parquet_env_obs_loss_mask(shards, tok_path)
    expected_obs = [r.meta["env_obs"] for r in clean if r.branch == "branch_env"]
    observed_obs = []
    after_env = causal_loss = 0
    for path in sorted(shards.glob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            observed_obs.extend(tokenizer.tokenizer.decode(row["input_ids"][a:b], skip_special_tokens=False)
                                for a, b in row["loss_mask_spans"])
            _, row_after_env, row_causal_loss = packed_row_counts(row)
            after_env += row_after_env
            causal_loss += row_causal_loss
    force(mask["pass"] and observed_obs == expected_obs, (mask, observed_obs, expected_obs))
    force(pack_stats["cu_seqlens_self_consistent_rate"] == 1.0, pack_stats)
    force(all(v == 1 for v in Counter(r.doc_id for r in clean).values()), "Smoke reused a source document")
    jsonl(output / "smoke_traces_ready_for_packing.jsonl", [r.to_dict() for r in clean])

    cases, rubric = choice_eval.development()
    existing_prompts = {r["prompt"] for r in canon.values()} | {r["prompt"] for r in core}
    for case in cases:
        force(case["problem"] not in existing_prompts, "Development prompt matches a canonical task")
        probe = CorpusRecord(case["state_id"], "development", "math", "branch_solve", 0.5, "",
                             "", 0, choice_eval.render(case), meta={"prompt": case["problem"]})
        force(decon.inspect_record(probe)[0] is False, "Development problem intersects holdout blacklist")
    jsonl(output / "choice_dev_public.jsonl", [{**c, "prompt": choice_eval.render(c)} for c in cases])
    jsonl(output / "choice_dev_private_rubric.jsonl", rubric)
    jsonl(output / "choice_dev_guided_diagnostic.jsonl", [
        {"state_id": case["state_id"], "prompt": choice_eval.render(case, label["reference_operation"])}
        for case, label in zip(cases, rubric, strict=True)])
    # Synthetic adjudications exercise paired aggregation, not a model measurement.
    fixtures_for_agg = [{"arm": arm, "condition": mode, "state_id": c["state_id"],
                         "accept": int(mode == "guided" or arm == "fixture_pass" or i % 2 == 0),
                         "reason": "scripted aggregation fixture"}
                        for arm in ("fixture_partial", "fixture_pass")
                        for mode in ("unguided", "guided") for i, c in enumerate(cases)]
    agg = choice_eval.summarize(cases, fixtures_for_agg)
    force(next(iter(agg["unguided_paired_differences"].values()))["estimate"] == 0.5, agg)
    force([file_sha(p) for p in protected] == before, "Frozen file changed during CPU smoke")
    inventory_enc = tokenizer.tokenizer.encode_batch(
        ["Problem:\n" + c["prompt"] + "\n\nSolution:\n" + c["repaired_output"] for c in math_pool],
        add_special_tokens=False,
    )
    report = {
        "kind": "CPU development smoke, not a training corpus or an experimental result",
        "candidate_inventory": {
            "math": len(math_pool), "math_template_hashes": len({c["template_hash"] for c in math_pool}),
            "historical_math_raw_tokens_including_eos": sum(len(enc.ids) + 1 for enc in inventory_enc),
            "history_model_mix": dict(Counter(c["repaired_model"] for c in math_pool)),
            "core_by_domain": dict(Counter(r["domain"] for r in core)),
        },
        "frozen_contract": {"model": MODEL, "verifier": gate["version"], "math_pass": good, "math_fail": bad,
                            "hash_collision": collision, "symbolic": symbolic, "holdouts": counts,
                            "protected_hashes_unchanged": True},
        "packed_development_only": {**pack_stats, "records": len(clean), "tokens_after_env_mask": after_env,
                                    "causal_loss_targets": causal_loss,
                                    "tokenization_seconds": elapsed, "mask": mask,
                                    "effective_epochs": {r.branch: 1.0 for r in clean},
                                    "old_hint_triggered_repair_origin": events[0]["step_origin"]},
        "requests": generation_requests(math_pool, output),
        "state_development": {"problems": agg["n_problems"], "states": agg["n_states"],
                              "aggregation_only": agg, "real_model_evaluations": 0},
        "production_readiness": {"data_root": str(data_root) if data_root else None,
                                 "replay_target": REPLAY, "reasoning_target": TOTAL - REPLAY,
                                 "matched_components": "pending production manifests",
                                 "trained": False, "dapo_run": False},
    }
    json_report(output / "smoke_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("MIDTRAIN_DATA_ROOT"))
    args = parser.parse_args()
    source = args.project.resolve(strict=True)
    output = args.output.resolve()
    if output.is_relative_to(source) and not output.is_relative_to(source / "baseline_pipeline"):
        raise ValueError("Smoke output must be external or inside baseline_pipeline")
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(source))
    report = run(source, output, args.data_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
