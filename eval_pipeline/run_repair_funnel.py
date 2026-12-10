"""Run de-anchored repair with a screened small-model first pass and 4B fallback."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


base = importlib.import_module(
    f"{__package__}.run_one_round_repair" if __package__ else "run_one_round_repair"
)
OUT = base.OUTPUT_DIR
ROOT = OUT / "repair_funnel_v2"
SMALL, LARGE = "Qwen3-1.7B-Base", "Qwen3-4B-Base"
PILOT_N = {"A": 58, "B": 24, "C": 18}
CONTEXT = 2560
STOPS = [r for r in base.STOP_STRINGS if r != "\n---\n"]
HINTS = {
    "derivative_constant_mismatch": "Check the constant factor and sign in du by differentiating your antiderivative.",
    "derivative_mismatch": "Check your substitution and back-substitution by differentiating your antiderivative.",
    "truncated_A": "Use one main substitution and finish the integral in at most five steps.",
    "truncated": "Keep the key check and derivation brief enough to finish with a boxed answer.",
    "format_check": "Put the complete mathematical answer in the box without a placeholder.",
    "process_check": "Check the domain, signs, and consistency of the intermediate steps.",
    "recheck_empty_set": "Recheck the domain and test any candidate roots in the original equation before concluding.",
    "recheck_missing_roots": "Check the factorization for missing candidates and test each in the original equation.",
    "recheck_extra_roots": "Test every candidate in the original equation and discard extraneous roots.",
    "recheck_equation": "Check the domain and factorization, then test each candidate in the original equation.",
    "recheck_sign": "Check the sign of each term using the given interval before removing absolute values or radicals.",
}


def diagnostic_note(row):
    reason = row["diagnostic_reason"]
    if reason.startswith("derivative_check_") or reason == "candidate_parse_failed":
        reason = "derivative_mismatch"
    if reason == "truncated" and base.FAMILIES[row["family"]] == "A":
        reason = "truncated_A"
    return HINTS[reason]


def read(path):
    return base.read_rows(path)


def write(path, rows):
    base.write_rows(path, rows)


def audit_initial(rows, target, clean_prompts):
    new = [r for r in rows if r["orig_reject_tag"] != "INFRA_FAIL" and r["repaired_reject_tag"] == "INFRA_FAIL"]
    exited = sum(r["orig_reject_tag"] == "INFRA_FAIL" and r["repaired_reject_tag"] != "INFRA_FAIL" for r in rows)
    counts = Counter(r["repaired_outcome_grade"] for r in new)
    lines = [
        "# 初版修复 Prompt 与新增格式失败审计", "",
        f"新增 INFRA_FAIL {len(new)} 条，{exited} 条转出。新增错因 {dict(counts)}。", "",
        "旧 Prompt 把完整旧解放在原题和 Solution 之间，个别旧解本身带有 Solution 标题。"
        "开场白停机样本只记录了 stop，无法区分 EOS 与具体停词。重复推导和框内残留积分分别见下例。", "",
        "新 Prompt 仅拼接原题、单句英文检查和固定解答前缀；保留下一道 Problem 的停词，移除可能出现在解答中的水平分隔线停词，记录实际 stop_detail。", "",
    ]
    clean = base.index_rows(clean_prompts)
    for grade in ("FORMAT_FAIL", "TRUNCATED"):
        for row in [r for r in new if r["repaired_outcome_grade"] == grade][:2]:
            lines.extend([
                f"## {row['problem_id']} · {grade} · {row['gen_tokens']} tokens", "",
                "实际旧 Prompt", "", "~~~~text", row["repair_prompt"], "~~~~", "",
                "完整旧修复作答", "", "~~~~text", row["repaired_output"], "~~~~", "",
                "同题实际新 Prompt", "", "~~~~text", clean[row["problem_id"]]["repair_prompt"], "~~~~", "",
            ])
    target.write_text("\n".join(lines), encoding="utf-8")


def prepare(args):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    initial = read(base.RUN_DIR / "repair_verified.jsonl")
    public = base.index_rows(read(base.PUBLIC_PATH))
    if Counter(base.FAMILIES[r["family"]] for r in initial) != base.EXPECTED_FAILURES:
        raise ValueError("Incorrect original failure cohort")
    histories = base.index_rows(initial)
    groups = defaultdict(list)
    prompts = []
    for pid, row in histories.items():
        problem = public[pid]
        if problem["family"] != row["family"]:
            raise ValueError(f"Public family mismatch: {pid}")
        note = diagnostic_note(row)
        prompt = f"Problem:\n{problem['prompt']}\n\nCheck: {note}\n\nSolution:\n{base.CUE}"
        if "<previous_attempt>" in prompt or prompt.count("\nSolution:\n") != 1:
            raise ValueError(f"Invalid clean prompt: {pid}")
        item = {"problem_id": pid, "family": row["family"], "repair_prompt": prompt}
        groups[base.FAMILIES[row["family"]]].append(item)
        prompts.append(item)
    rng = random.Random(base.SEED)
    pilot = []
    for label, count in PILOT_N.items():
        pilot.extend(rng.sample(sorted(groups[label], key=lambda r: r["problem_id"]), count))
    write(args.run_dir / "clean_all.jsonl", prompts)
    write(args.run_dir / "clean_pilot.jsonl", pilot)
    audit_initial(initial, args.run_dir / "anchoring_audit.md", prompts)
    base.write_json(args.run_dir / "protocol.json", {
        "seed": base.SEED, "budget": base.BUDGET, "temperature": base.TEMPERATURE, "top_p": base.TOP_P,
        "cue": base.CUE, "pilot_counts": PILOT_N, "k_small": 4, "k_fallback": 4,
        "pilot_gate": {"overall_min_rate": 0.15, "family_a_min_rate": 0.10,
                       "wilson_lower_bound_must_exceed": 0.01},
        "prompt_packet_sha256": {name: base.file_sha(args.run_dir / name)
                                 for name in ("clean_all.jsonl", "clean_pilot.jsonl")},
    })
    print("Prepared 999 clean prompts, fixed 100-item pilot, and archived prompt audit.", flush=True)


def public_rows(path):
    rows = read(path)
    base.index_rows(rows)
    if not rows or any(set(r) != base.PROMPT_KEYS or not r["repair_prompt"].endswith(f"Solution:\n{base.CUE}")
                       for r in rows):
        raise ValueError(f"Invalid public inference packet: {path}")
    return rows


def worker(args):
    import torch
    from vllm import LLM, SamplingParams

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.isdecimal() or torch.cuda.device_count() != 1:
        raise RuntimeError("Worker requires one explicitly pinned physical GPU")
    expected = os.environ["REPAIR_GPU_UUID"].removeprefix("GPU-")
    actual = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    if actual and str(actual).removeprefix("GPU-") != expected:
        raise RuntimeError(f"GPU UUID mismatch: {actual} vs {expected}")

    prompts = public_rows(args.prompts)[args.shard::args.shards]
    engine = LLM(model=str(args.model), dtype="bfloat16", tensor_parallel_size=1, max_model_len=CONTEXT,
                 gpu_memory_utilization=0.72, max_num_seqs=128, enforce_eager=True,
                 trust_remote_code=False, seed=base.SEED)
    tokenizer = engine.get_tokenizer()
    cue_ids = tokenizer.encode(base.CUE, add_special_tokens=False)
    params = SamplingParams(n=args.k, seed=base.SEED, temperature=base.TEMPERATURE, top_p=base.TOP_P,
                            stop=STOPS, max_tokens=base.BUDGET - len(cue_ids))
    completed = []
    for start in range(0, len(prompts), 64):
        batch = prompts[start:start + 64]
        tokenized = [tokenizer.encode(r["repair_prompt"][:-len(base.CUE)], add_special_tokens=False) + cue_ids
                     for r in batch]
        if max(map(len, tokenized)) + params.max_tokens > CONTEXT:
            raise ValueError("Clean prompts exceed the configured context")
        results = engine.generate([{"prompt_token_ids": p} for p in tokenized], params, use_tqdm=False)
        for spec, result in zip(batch, results, strict=True):
            choices = sorted(result.outputs, key=lambda c: c.index)
            if [candidate.index for candidate in choices] != list(range(args.k)):
                raise ValueError(f"Invalid sample indexes for {spec['problem_id']}")
            for candidate in choices:
                completed.append({
                    "problem_id": spec["problem_id"], "family": spec["family"], "model": args.model.name,
                    "sample_index": candidate.index, "repaired_output": base.CUE + candidate.text,
                    "gen_tokens": len(cue_ids) + len(candidate.token_ids),
                    "stop_reason": candidate.finish_reason, "stop_detail": candidate.stop_reason,
                })
        write(args.output / f"shard_{args.shard}.jsonl", completed)
        print(f"{args.model.name} shard {args.shard}: {len(completed)}/{len(prompts)*args.k} candidates", flush=True)


def launch(args):
    rows = public_rows(args.prompts)
    if not 1 <= args.max_gpus <= 4 or not 1 <= args.k <= 8:
        raise ValueError("Use 1–4 physical GPUs and k in [1, 8]")
    gpus = base.idle_gpus()[-min(len(rows), args.max_gpus):]
    if not gpus:
        raise RuntimeError("No idle RTX 3090")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    jobs = []
    print(f"Starting {args.model.name} k={args.k} on physical GPUs {[g['id'] for g in gpus]}", flush=True)
    for index, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu["id"]), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "REPAIR_GPU_UUID": gpu["uuid"], "HF_HUB_OFFLINE": "1", "VLLM_PLUGINS": "", "OMP_NUM_THREADS": "1"}
        cmd = [sys.executable, "-u", __file__, "worker", "--prompts", str(args.prompts), "--model", str(args.model),
               "--output", str(args.output), "--k", str(args.k), "--shard", str(index), "--shards", str(len(gpus))]
        with (args.output / f"worker_gpu_{gpu['id']}.log").open("w", encoding="utf-8") as log:
            jobs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    exits = [job.wait() for job in jobs]
    manifest = {"host": socket.gethostname(), "gpus": gpus, "model": args.model.name, "k": args.k,
                "prompt_sha256": base.file_sha(args.prompts), "elapsed_sec": round(time.monotonic()-started, 2),
                "rows": len(rows), "worker_exit_codes": exits}
    base.write_json(args.output / "manifest.json", manifest)
    if any(exits):
        raise RuntimeError(f"Worker failure: {exits}, see {args.output}")
    candidates = defaultdict(list)
    for index in range(len(gpus)):
        for row in read(args.output / f"shard_{index}.jsonl"):
            candidates[row["problem_id"]].append(row)
    if set(candidates) != {r["problem_id"] for r in rows} or any(len(c) != args.k for c in candidates.values()):
        raise ValueError("Incomplete or duplicated generation")
    write(args.output / "candidates.jsonl", [c for r in rows for c in candidates[r["problem_id"]]])
    print(f"Generated {len(rows)*args.k} candidates in {manifest['elapsed_sec']:.2f}s", flush=True)


def score_one(task):
    from menv_v2.verifier import MathVerifier

    problem, candidate = task
    record = MathVerifier().verify(
        problem, candidate["repaired_output"], model_ckpt=candidate["model"], seed=base.SEED,
        max_tokens=base.BUDGET, gen_tokens=candidate["gen_tokens"], stop_reason=candidate["stop_reason"],
    )
    return {**candidate, "accept": record.accept, "reject_tag": record.reject_tag,
            "outcome_grade": record.outcome_grade, "extracted_ans": record.extracted_ans}


def score(args):
    from menv_v2 import verifier
    from menv_v2.schemas import ProblemSpec

    started = time.monotonic()
    rows = public_rows(args.prompts)
    by_id = base.index_rows(rows)
    manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
    if base.file_sha(args.prompts) != manifest["prompt_sha256"] or any(manifest["worker_exit_codes"]):
        raise ValueError("Candidate generation manifest mismatch")
    problems = {p.problem_id: p for p in (ProblemSpec.from_dict(r) for r in read(args.dataset))}
    candidates = read(args.output / "candidates.jsonl")
    if len(candidates) != len(rows)*manifest["k"]:
        raise ValueError("Unexpected candidate count")
    for row in candidates:
        if (row["family"] != by_id[row["problem_id"]]["family"] or row["model"] != manifest["model"]
                or not row["repaired_output"].startswith(base.CUE) or not 0 <= row["gen_tokens"] <= base.BUDGET):
            raise ValueError(f"Invalid candidate provenance: {row['problem_id']}")
    scores = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = ((problems[r["problem_id"]], r) for r in candidates)
        for graded in pool.map(score_one, tasks, chunksize=8):
            scores.append(graded)
            if len(scores) % 500 == 0:
                print(f"{manifest['model']}: scored {len(scores)}/{len(candidates)}", flush=True)
    grouped = defaultdict(list)
    for r in scores:
        grouped[r["problem_id"]].append(r)
    selected, choose_fallback = [], []
    for row in rows:
        choices = sorted(grouped[row["problem_id"]], key=lambda r: r["sample_index"])
        if [r["sample_index"] for r in choices] != list(range(manifest["k"])):
            raise ValueError(f"Missing or duplicated sample indexes for {row['problem_id']}")
        winner = next((r for r in choices if r["accept"]), None)
        if winner is None:
            choose_fallback.append(row)
            winner = next((r for r in choices if r["reject_tag"] != "INFRA_FAIL"), choices[0])
        selected.append({
            **winner, "repair_prompt": row["repair_prompt"], "template_hash": problems[row["problem_id"]].template_hash,
            "first_accept": choices[0]["accept"], "first_reject_tag": choices[0]["reject_tag"],
            "n_candidates": len(choices),
        })
    write(args.output / "scored.jsonl", scores)
    write(args.output / "selected.jsonl", selected)
    write(args.output / "unrecovered.jsonl", choose_fallback)
    base.write_json(args.output / "scoring.json", {
        "verifier_sha256": base.file_sha(Path(verifier.__file__)), "dataset_sha256": base.file_sha(args.dataset),
        "elapsed_sec": round(time.monotonic()-started, 2), "accepted": sum(r["accept"] for r in selected),
        "n_scored": len(scores), "host": socket.gethostname(),
    })
    print(f"{manifest['model']}: accepted {sum(r['accept'] for r in selected)}/{len(rows)}", flush=True)


def combined(small, fallback):
    fallback = base.index_rows(fallback)
    if set(fallback) != {r["problem_id"] for r in small if not r["accept"]}:
        raise ValueError("4B must see exactly the unrecovered 1.7B prompts")
    return [r if r["accept"] else fallback[r["problem_id"]] for r in small]


def pilot_report(args):
    small = read(args.run_dir / "pilot_small_selected.jsonl")
    fallback = read(args.run_dir / "pilot_large_selected.jsonl")
    cascade = combined(small, fallback)
    old = base.index_rows(read(base.RUN_DIR / "repair_verified.jsonl"))
    if Counter(base.FAMILIES[row["family"]] for row in small) != PILOT_N:
        raise ValueError("Pilot results differ from the frozen cohort")
    models = {
        "旧版 1.7B k=1": [(old[r["problem_id"]]["repaired_accept"], old[r["problem_id"]]["repaired_reject_tag"])
                           for r in small],
        "干净 1.7B 第 1 个样本": [(r["first_accept"], r["first_reject_tag"]) for r in small],
        "干净 1.7B k=4": [(r["accept"], r["reject_tag"]) for r in small],
        "干净 1.7B k=4 + 4B k=4": [(r["accept"], r["reject_tag"]) for r in cascade],
    }
    with (args.run_dir / "protocol.json").open(encoding="utf-8") as stream:
        protocol = json.load(stream)
    lines = ["# 固定 100 题修复策略对照", "",
             "| 策略 | 总通过 | A/58 | B/24 | C/18 | INFRA_FAIL |", "|---|---:|---:|---:|---:|---:|"]
    summary = {}
    for name, results in models.items():
        counts = Counter(base.FAMILIES[row["family"]] for row, (ok, _) in zip(small, results, strict=True) if ok)
        infra = sum(tag == "INFRA_FAIL" for _, tag in results)
        summary[name] = {"accepted": sum(counts.values()), "families": dict(counts), "infra": infra}
        lines.append(f"| {name} | {sum(counts.values())}/100 | {counts['A']} | {counts['B']} | {counts['C']} | {infra} |")
    total = sum(r["accept"] for r in cascade)
    a_rate = sum(r["accept"] and base.FAMILIES[r["family"]] == "A" for r in cascade)/PILOT_N["A"]
    p, z, n = total/100, 1.95996398454, 100
    lower = (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
    gate = protocol["pilot_gate"]
    passed = p >= gate["overall_min_rate"] and a_rate >= gate["family_a_min_rate"] and lower > gate["wilson_lower_bound_must_exceed"]
    lines.extend(["", f"试点放行={passed}，漏斗的整体 Wilson 95% 下界为 {lower:.2%}。"
                  "胜出策略按先采 1.7B、失败再采 4B 执行。", ""])
    (args.run_dir / "pilot_report.md").write_text("\n".join(lines), encoding="utf-8")
    base.write_json(args.run_dir / "pilot_result.json",
                    {"passed": passed, "lower_wilson_95": lower, "family_a_rate": a_rate, "arms": summary})
    print("\n".join(lines), flush=True)
    return 0 if passed else 1


def stage_sets(args):
    from eval_pipeline.build_reusable_repair_eval import EVAL_NAME, TRAIN_NAME, freeze_eval, split_repairs
    from menv_v2 import verifier

    dirpath = args.run_dir
    if not json.loads((dirpath / "pilot_result.json").read_text(encoding="utf-8"))["passed"]:
        raise RuntimeError("Full rebuild requires a passing pilot")
    old = base.index_rows(read(base.RUN_DIR / "repair_verified.jsonl"))
    prompts = public_rows(dirpath / "clean_all.jsonl")
    pilot = public_rows(dirpath / "clean_pilot.jsonl")
    problems = base.index_rows(read(args.dataset))
    small = read(dirpath / "full_small" / "selected.jsonl")
    fallback = read(dirpath / "full_large" / "selected.jsonl")
    if set(base.index_rows(small)) != set(old) or set(base.index_rows(prompts)) != set(old):
        raise ValueError("Full run does not match the original 999 problem IDs")
    for arm, model in (("full_small", SMALL), ("full_large", LARGE)):
        meta = json.loads((dirpath / arm / "manifest.json").read_text(encoding="utf-8"))
        score_meta = json.loads((dirpath / arm / "scoring.json").read_text(encoding="utf-8"))
        if (meta["model"] != model or meta["k"] != 4 or any(meta["worker_exit_codes"])
                or score_meta["verifier_sha256"] != base.file_sha(Path(verifier.__file__))
                or score_meta["dataset_sha256"] != base.file_sha(args.dataset)):
            raise ValueError(f"Full run provenance mismatch: {arm}")
    selected = combined(small, fallback)
    repairs = [{
        **r, "repaired_model": r["model"], "repaired_accept": r["accept"],
        "repaired_reject_tag": r["reject_tag"], "repaired_outcome_grade": r["outcome_grade"],
        "orig_reject_tag": old[r["problem_id"]]["orig_reject_tag"],
        "orig_outcome_grade": old[r["problem_id"]]["orig_outcome_grade"],
    } for r in selected]
    archive = dirpath / "v1_snapshot"
    old_eval = read((archive if (archive / EVAL_NAME).exists() else args.artifact_dir) / EVAL_NAME)
    old_train = read((archive if (archive / TRAIN_NAME).exists() else args.artifact_dir) / TRAIN_NAME)
    holdout, train = split_repairs(repairs, problems, eval_tag="repaired_v2",
                                   exclude_from_holdout=[r["problem_id"] for r in pilot + old_train],
                                   retain_in_holdout=[r["problem_id"] for r in old_eval])
    stage = dirpath / "validated"
    stage.mkdir(exist_ok=True)
    freeze_eval(stage / EVAL_NAME, holdout)
    write(stage / TRAIN_NAME, train)
    write(dirpath / "full_funnel_verified.jsonl", repairs)
    print(f"Staged {len(holdout)} holdout / {len(train)} train; 0 overlapping hashes or pilot IDs.", flush=True)


def publish(args):
    from eval_pipeline.build_reusable_repair_eval import EVAL_NAME, TRAIN_NAME

    directory = args.run_dir
    stage = directory / "validated"
    archive = directory / "v1_snapshot"
    archive.mkdir(exist_ok=True)
    output = args.artifact_dir
    fixtures = (EVAL_NAME, TRAIN_NAME, "b0_repaired_summary.json", "b0_repaired_budget2048.jsonl")
    holdout, train = read(stage / EVAL_NAME), read(stage / TRAIN_NAME)
    outcomes = read(directory / "full_funnel_verified.jsonl")
    replay = read(stage / "b0_repaired_budget2048.jsonl")
    summary = json.loads((stage / "b0_repaired_summary.json").read_text(encoding="utf-8"))
    holdout_ids, train_ids = set(base.index_rows(holdout)), set(base.index_rows(train))
    pilot_ids = set(base.index_rows(read(directory / "clean_pilot.jsonl")))
    overlap = {r["template_hash"] for r in holdout} & {r["template_hash"] for r in train}
    if (overlap or holdout_ids & (train_ids | pilot_ids)
            or holdout_ids | train_ids != {r["problem_id"] for r in outcomes if r["accept"]}
            or holdout_ids != set(base.index_rows(replay)) or summary["backend"] != "offline_replay"):
        raise ValueError("Publication validation failed")
    baseline = base.index_rows(read(base.BASELINE_PATH))
    if any(r["raw_output"] != baseline[r["problem_id"]]["raw_output"] for r in replay):
        raise ValueError("Replay contains an output other than the original B0 answer")
    summary["dataset_path"] = str(output / EVAL_NAME)
    summary["output_files"] = {"2048": str(output / "b0_repaired_budget2048.jsonl")}
    payloads = {name: (stage / name).read_bytes() for name in fixtures}
    payloads["b0_repaired_summary.json"] = (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode()
    for name in fixtures:
        target, backup = output / name, archive / name
        if target.exists() and target.read_bytes() != payloads[name]:
            # A v1 artifact can be archived once. Subsequent inconsistent changes require review.
            if backup.exists() and base.file_sha(backup) != base.file_sha(target):
                raise FileExistsError(f"Unexpected active artifact: {target}")
            if not backup.exists():
                shutil.copyfile(target, backup)
        if not backup.exists():
            raise FileNotFoundError(f"No prior artifact to preserve: {name}")
    for name in fixtures:
        target = output / name
        if not target.exists() or target.read_bytes() != payloads[name]:
            temporary = target.with_suffix(".funnel_v2.tmp")
            temporary.write_bytes(payloads[name])
            temporary.replace(target)
    write_funnel_report(directory, output, outcomes, holdout, train, summary)


def write_funnel_report(directory, output, outcomes, holdout, train, summary):
    lines = [
        "# 修复漏斗 v2", "", "只向推理进程提供原题、单句无泄露检查和冻结前缀。",
        "每题先由 1.7B 采样 4 次，四条均未通过才由 4B 采样 4 次。采用最早通过判分的轨迹。", "",
    ]
    patch_dir = directory / "neutral_empty46"
    patch_path = patch_dir / "refresh.json"
    correction = json.loads(patch_path.read_text(encoding="utf-8")) if patch_path.exists() else None
    if correction:
        lines.extend([
            f"中性提示勘误只重跑 Family B 的 {correction['rerun_rows']} 条原 EMPTY。"
            f"修复通过 {correction['rerun_accept']}/{correction['rerun_rows']}。"
            f"同一批输出同步刷新试点中重叠的 {correction['pilot_rows']} 条，"
            "原推理清单保留历史批次的时间和哈希。永久留出及训练候选的成员保持原样。", "",
            "逐条证据与合并口径见 repair_funnel_v2/neutral_empty46/refresh.json。", "",
        ])
    lines.extend((directory / "pilot_report.md").read_text(encoding="utf-8").splitlines()[2:])
    lines.extend(["", "## 全量 999 题", "",
                  "| 题型 | N | 1.7B 恢复 | 4B 额外恢复 | 合计恢复 | INFRA_FAIL |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label in ("整体", "A", "B", "C"):
        cohort = [r for r in outcomes if label == "整体" or base.FAMILIES[r["family"]] == label]
        recovered = Counter(r["model"] for r in cohort if r["accept"])
        n_ok = sum(recovered.values())
        infra = sum(r["reject_tag"] == "INFRA_FAIL" for r in cohort)
        lines.append(f"| {label} | {len(cohort)} | {recovered[SMALL]} | {recovered[LARGE]} | "
                     f"{n_ok} ({n_ok/len(cohort):.2%}) | {infra} |")
    lines.extend(["", "没有通过候选时，结果表优先列出同阶段最早的非格式失败候选。这个规则用于表示拒绝原因。",
                  "", "| 裁决 | 原版修复 | 新漏斗 |", "|---|---:|---:|"])
    previous = Counter(r["repaired_reject_tag"] for r in read(base.RUN_DIR / "repair_verified.jsonl"))
    current = Counter(r["reject_tag"] for r in outcomes)
    for tag in ("NONE", "PROCESS_FAIL", "MATH_FAIL", "INFRA_FAIL"):
        lines.append(f"| {tag} | {previous[tag]} | {current[tag]} |")
    remaining = Counter(r["outcome_grade"] for r in outcomes if not r["accept"])
    details = "，".join(f"{grade} {n}" for grade, n in sorted(remaining.items()))
    lines.extend(["", f"剩余拒绝的细分为 {details}。"])
    lines.extend(["", "## 全量执行与留出评测", ""])
    gpu_seconds = 0.0
    for arm in ("pilot_small", "pilot_large", "full_small", "full_large"):
        path = directory / arm / "manifest.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        cards = ", ".join(str(g["id"]) for g in info["gpus"])
        gpu_seconds += info["elapsed_sec"]
        infra = sum(r["reject_tag"] == "INFRA_FAIL" for r in read(directory / arm / "scored.jsonl"))
        lines.append(f"- {arm} 使用 GPU {cards}，推理 {info['elapsed_sec']:.2f} 秒，"
                     f"候选阶段共有 {infra} 条 INFRA_FAIL。")
    if correction:
        lines.extend(["",
                      f"原四轮推理累计 {gpu_seconds:.2f} 秒。中性提示重跑使用 GPU "
                      f"{', '.join(map(str, correction['gpu_ids']))}，推理 {correction['inference_sec']:.2f} 秒，"
                      f"CPU 判分 {correction['score_sec']:.2f} 秒。"])
    else:
        lines.extend(["", f"四轮推理墙钟累计 {gpu_seconds:.2f} 秒，试点协议落盘到发布用时"
                      f" {time.time() - (directory / 'protocol.json').stat().st_mtime:.2f} 秒。"])
    lines.extend([
                  f"永久留出 {len(holdout)} 条，训练候选 {len(train)} 条，模板哈希交集 0，留出中的试点题 0。",
                  "原始 3/7 切分和原回放已归档。旧留出题通过时仍保留在留出侧，旧训练候选不能进入新版留出。"
                  "新版回放使用冻结的 B0_auto_cue 原始作答。", "",
                  summary["summary_table_markdown"], ""])
    report_path = output / "repair_funnel_v2_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(report_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "launch", "worker", "score", "pilot-report", "stage-sets", "publish"))
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", type=Path, default=base.DATASET_PATH)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--artifact-dir", type=Path, default=OUT)
    args = parser.parse_args()
    return {"prepare": prepare, "launch": launch, "worker": worker, "score": score,
            "pilot-report": pilot_report, "stage-sets": stage_sets, "publish": publish}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
