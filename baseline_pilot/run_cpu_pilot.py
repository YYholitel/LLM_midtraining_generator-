"""Collect small untrained-base and trajectory smoke packets with the frozen verifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

BASE = "Qwen3-1.7B-Base"
POOL = "eval_pipeline/outputs/repaired_train_candidates.jsonl"
MATH_HOLDOUT = "eval_pipeline/outputs/reusable_repaired_eval_set.jsonl"
RC_HOLDOUT = "sources/outputs/rc_eval_holdout_500.jsonl"
SELECTED = ("menv2_A_254_cdbf9124", "menv2_B_305_42ca67d7", "menv2_C_137_2bf5bc0c")
INSTRUCTION = "根据题目和当前进度，写出你接下来会做的一个具体操作，并说明它会得到什么。"
B2_INSTRUCTION = "请解答下面的问题，写出解题过程和最终答案。"
STRATEGIES = {
    "auxiliary": "引入一个辅助量，写清其定义，并用它改写原式再继续求解。",
    "backward": "从所求结论或候选表达式反推能够验证它的关系，再给出推导和核验。",
    "decompose": "把原题拆成至少两个可分别解决的子问题，给出子问题的结果及如何合并。",
}
ASSIGNED = {
    "transcendental_sub_integral": ("auxiliary", "backward"),
    "domain_constrained_eq": ("decompose", "backward"),
    "parametric_simplification": ("auxiliary", "decompose"),
}
SEED = 42


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def save(path: Path, obj: dict | list) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def snapshot(root: Path, destination: Path) -> tuple[list[dict], list[dict]]:
    requested = root / "eval_pipeline/outputs/repair_funnel_v2/repaired_train_candidates.jsonl"
    pool_path = requested if requested.is_file() else root / POOL
    pool = read_jsonl(pool_path)
    math = read_jsonl(root / MATH_HOLDOUT)
    rc = read_jsonl(root / RC_HOLDOUT)

    def templates(rows):
        return {row["template_hash"] for row in rows}

    overlap = {"math": len(templates(pool) & templates(math)), "reasoning_core": len(templates(pool) & templates(rc))}
    if len(pool) != 724 or len(templates(pool)) != 724 or (len(math), len(rc)) != (241, 500) or any(overlap.values()):
        raise ValueError(f"Unexpected source membership or template overlap: {overlap}")
    by_id = {row["problem_id"]: row for row in pool}
    selection = [by_id[problem_id] for problem_id in SELECTED]
    if not all(row["repaired_model"] == BASE and row["repaired_accept"] for row in selection):
        raise ValueError("Selected historical examples must be accepted 1.7B outputs")

    branches = {}
    domain_split = Counter()
    for f in sorted((root / "corpus_v1/branches").glob("*/clean_pool.jsonl")):
        rows = read_jsonl(f)
        histories = Counter(row.get("source") for row in rows)
        domain_split.update(row.get("domain") for row in rows)
        branches[f.parent.name] = {
            "records": len(rows), "stored_token_len_sum": sum(row["token_len"] for row in rows),
            "env_mask_records": sum(bool(row.get("env_obs_spans")) for row in rows),
            "source_counts": dict(histories), "meta_fields": sorted({k for row in rows for k in (row.get("meta") or {})}),
        }
    dev = json.loads((destination / "dev_states.json").read_text(encoding="utf-8"))
    eval_ids = {r["problem_id"] for r in math + pool} | {r["task_id"] for r in rc}
    if any(task["problem_id"] in eval_ids for task in dev):
        raise ValueError("Development ID collision")
    known_questions = [r["prompt"] for r in pool + math + rc]
    def compact(text):
        return re.sub(r"\s+", "", text).lower()
    if {compact(task["problem"]) for task in dev} & {compact(q) for q in known_questions}:
        raise ValueError("Development problem text collision")

    audit = {
        "pool_source": pool_path.relative_to(root).as_posix(),
        "requested_nested_pool_exists": requested.is_file(),
        "pool_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(),
        "pool_rows": len(pool), "pool_templates": len(templates(pool)),
        "teacher_counts": dict(Counter(r["repaired_model"] for r in pool)),
        "family_counts": dict(Counter(r["family"] for r in pool)),
        "holdout_counts": {"math": len(math), "reasoning_core": len(rc)},
        "pool_template_overlap": overlap,
        "branches": branches, "branch_domains": dict(domain_split),
        "development_checks": ["exact_id", "normalized_exact_prompt"],
        "development_checks_scope": "Local custom examples, no use of held-out labels. Not a production template/13-gram seal.",
        "data_root_configured": bool(os.environ.get("MIDTRAIN_DATA_ROOT")),
    }
    save(destination / "source_audit.json", audit)
    return selection, dev


def training_prompt(problem: str) -> str:
    # Only remove the final format/method directive, leaving mathematical premises intact.
    premise, separator, directive = problem.rpartition("\n")
    if not separator or not directive.startswith(("Show ", "State ", "Explicitly state ", "Use the domain sign condition ")) or r"\boxed{...}" not in directive:
        raise ValueError("Unexpected task suffix, refusing to strip any mathematical premise")
    return premise + "\n请将最终结果放入 \\boxed{...}。"


def render_eval(task: dict, state: dict, directly_told: bool) -> str:
    prompt = f"{INSTRUCTION}\n\n题目：{task['problem']}\n当前进度：{state['state']}"
    if directly_told:
        prompt += f"\n在这个配对诊断中，请执行这一操作：{state['assigned_action']}"
    return prompt


def jobs_for(selected: list[dict], dev: list[dict]) -> dict[str, list[dict]]:
    jobs = {"B0": [], "B0_told": [], "B2": [], "Polya-adapted": []}
    for task in dev:
        for state in task["states"]:
            for arm, directly_told in (("B0", False), ("B0_told", True)):
                jobs[arm].append({
                    "problem_id": task["problem_id"], "state_id": state["state_id"],
                    "input": render_eval(task, state, directly_told),
                })
    for row in selected:
        p = training_prompt(row["prompt"])
        direct = B2_INSTRUCTION + p
        jobs["B2"].append({"problem_id": row["problem_id"], "input": direct, "strategy": None})
        for key in ASSIGNED[row["family"]]:
            jobs["Polya-adapted"].append({
                "problem_id": row["problem_id"], "strategy": key,
                "input": direct + "\n这次解题请实际使用这一操作方式：" + STRATEGIES[key],
            })
    return jobs


def historical(selected: list[dict], destination: Path) -> None:
    rows = []
    for row in selected:
        rows.append({
            "problem_id": row["problem_id"], "family": row["family"], "branch": "solve",
            "model": row["repaired_model"], "visible_problem": row["prompt"],
            "visible_repair_prompt": row["repair_prompt"], "text": row["repaired_output"],
            "logged_generated_tokens": row["gen_tokens"], "retained_by_original_pipeline": row["repaired_accept"],
            "outer_action_origin": "prompt_assigned", "inner_action_origin": "unknown",
            "feedback": "The repair prompt supplies a diagnostic note before the response.",
            "missing_evidence": ["step_action_origin", "action_trigger_event", "environment_observation_link", "sample_wall_seconds"],
        })
    save(destination / "ours_historical_sample.json", rows)


def run_batches(
    root: Path, dest: Path, selected: list[dict], jobs: dict, arms: list[str], *,
    eval_cap: int | None = None, eval_sample: bool = False,
) -> None:
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    from menv_v2.schemas import ProblemSpec
    from menv_v2.verifier import MathVerifier

    config = yaml.safe_load((root / "configs/exp_config_v1.yaml").read_text(encoding="utf-8"))
    assert config["verifier"]["frozen"] is True and config["verifier"]["version"] == "verifier_v1.0"
    torch.set_num_threads(min(6, torch.get_num_threads()))
    model_dir = root / "models" / BASE
    t = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, dtype=torch.float32)
    model.eval()
    model.config.use_cache = True
    load_s = time.perf_counter() - t
    assert next(model.parameters()).device.type == "cpu"

    class EndAfterBox(StoppingCriteria):
        def __init__(self, offset):
            self.offset = offset

        def __call__(self, input_ids, scores, **kwargs):
            hit = []
            for text in tokenizer.batch_decode(input_ids[:, self.offset:], skip_special_tokens=True):
                done = False
                for marker in re.finditer(r"\\boxed\s*\{", text):
                    depth = 1
                    for end in range(marker.end(), len(text)):
                        if end and text[end - 1] == "\\":
                            continue
                        depth += (text[end] == "{") - (text[end] == "}")
                        if depth == 0:
                            answer = text[marker.end():end].strip()
                            done = bool(answer and answer not in {"...", r"\dots", r"\cdots"})
                            break
                    if done:
                        break
                hit.append(done)
            return torch.tensor(hit, dtype=torch.bool, device=input_ids.device)

    problems = {r["problem_id"]: ProblemSpec.from_dict({**r, "certificate": {}, "provenance": {}}) for r in selected}
    verifier = MathVerifier()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id, tokenizer.pad_token_id}
    for arm in arms:
        recovery = arm.endswith("_continuation")
        training = arm in {"B2", "Polya-adapted"} or recovery
        spec = jobs[arm]
        cap = 176 if recovery else 288 if training else eval_cap
        if cap is None:
            raise ValueError("State evaluation requires the frozen generation cap")
        batch = tokenizer([j["input"] for j in spec], padding=True, add_special_tokens=False, return_tensors="pt")
        width = batch.input_ids.shape[1]
        stops = StoppingCriteriaList([EndAfterBox(width)]) if training else None
        run_seed = SEED + int(recovery)
        torch.manual_seed(run_seed)
        t = time.perf_counter()
        print(f"Generating {arm} ({len(spec)} prompts, cap {cap})", flush=True)
        with torch.inference_mode():
            generated = model.generate(
                **batch, max_new_tokens=cap, do_sample=training, temperature=0.6 if training else None,
                top_p=0.95 if training else None, top_k=0 if training else None,
                stopping_criteria=stops, pad_token_id=tokenizer.pad_token_id,
            ).tolist()
        generation_s = time.perf_counter() - t
        rows = []
        verify_s = 0.0
        for job, prompt_length, sequence in zip(spec, batch.attention_mask.sum(dim=1).tolist(), generated, strict=True):
            tokens = sequence[width:]
            ending = next((i for i, token in enumerate(tokens) if token in eos), None)
            reason = "length" if ending is None and len(tokens) == cap else "stop"
            if ending is not None:
                tokens = tokens[:ending]
            continuation = tokenizer.decode(tokens, skip_special_tokens=True)
            output = job.get("prior_text", "") + continuation
            total_tokens = job.get("prior_tokens", 0) + len(tokens)
            entry = {**job, "text": output, "prompt_tokens": int(prompt_length), "continuation_tokens": len(tokens), "stop_reason": reason}
            if recovery:
                entry.update(resumed_output=continuation, combined_generated_tokens=total_tokens)
            if training:
                t = time.perf_counter()
                grade = verifier.verify(
                    problems[job["problem_id"]], output, model_ckpt=BASE,
                    seed=run_seed, max_tokens=job.get("prior_tokens", 0) + cap, gen_tokens=total_tokens, stop_reason=reason,
                )
                verify_s += time.perf_counter() - t
                entry.update(final_correct=grade.is_outcome_correct, final_grade=grade.outcome_grade, parse_mode=grade.parse_mode, verification_detail=grade.error_detail)
            rows.append(entry)
        result_name = f"{arm}_smoke.json" if training else f"{arm}_{cap}_{'spotcheck' if eval_sample else 'smoke'}.json"
        save(dest / result_name, {
            "arm": arm, "model": BASE, "device": "cpu", "seed": run_seed,
            "execution_environment_seconds": 0.0, "model_load_seconds": load_s,
            "generation_batch_seconds": generation_s, "final_verification_seconds": verify_s,
            "max_new_tokens": cap, "rows": rows,
        })
        print(f"Saved {arm} in {generation_s:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=("B0", "B0_told", "B2", "Polya-adapted"))
    parser.add_argument("--dev-problem", action="append", help="Limit a frozen B0 state check to this problem ID")
    parser.add_argument("--recovery", action="store_true", help="Continue the two saved C-trial truncations for a separate smoke test")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    eval_arms = {"B0", "B0_told"}
    eval_cap = None
    if eval_arms.intersection(args.arms or []):
        from freeze_baseline import load_frozen

        eval_cap = load_frozen(out)["state_eval"]["max_new_tokens"]
    elif args.dev_problem:
        parser.error("--dev-problem requires B0 or B0_told")

    eval_only = bool(args.arms) and eval_arms.issuperset(args.arms) and not args.recovery
    if eval_only:
        chosen = []
        dev = json.loads((out / "dev_states.json").read_text(encoding="utf-8"))
    else:
        chosen, dev = snapshot(project, out)
    if args.dev_problem:
        selected_ids = set(args.dev_problem)
        dev = [task for task in dev if task["problem_id"] in selected_ids]
        if selected_ids != {task["problem_id"] for task in dev}:
            parser.error("Unknown frozen development problem ID")
    jobs = jobs_for(chosen, dev)
    if not eval_only:
        save(out / "sampler_inputs.json", jobs)
        historical(chosen, out)
    if args.arms:
        run_batches(project, out, chosen, jobs, args.arms, eval_cap=eval_cap, eval_sample=bool(args.dev_problem))
    if args.recovery:
        recovery_jobs = {}
        for arm, strategy in (("B2", None), ("Polya-adapted", "decompose")):
            result = json.loads((out / f"{arm}_smoke.json").read_text(encoding="utf-8"))
            row = next(r for r in result["rows"] if r["problem_id"] == SELECTED[-1] and r["strategy"] == strategy)
            if row["stop_reason"] != "length" or r"\boxed{" in row["text"]:
                raise ValueError(f"{arm}: recovered trial requires a truncated response without an answer box")
            recovery_jobs[arm + "_continuation"] = [{
                "problem_id": row["problem_id"], "strategy": strategy, "input": row["input"] + row["text"],
                "prior_tokens": row["continuation_tokens"], "prior_text": row["text"],
            }]
        run_batches(project, out, chosen, recovery_jobs, list(recovery_jobs))


if __name__ == "__main__":
    main()
