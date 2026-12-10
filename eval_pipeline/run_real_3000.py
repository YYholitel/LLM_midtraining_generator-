"""Run the frozen three-arm inference and paired audit of the 3000 MENV-v2 prompts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from configs.loader import load_exp_config
from eval_pipeline.run_b0_eval import token_percentile
from eval_pipeline.run_cue_paired_eval import mcnemar
from eval_pipeline.select_and_freeze_cue import FAMILY_TYPES, load_prompt_rows
from eval_pipeline.select_cue_labelfree import SEED, TEMPERATURE, TOP_P, generate, open_engine
from menv_v2.schemas import OutcomeGrade, ProblemSpec, RejectTag, read_jsonl, write_jsonl
from menv_v2.verifier import MathVerifier


BUDGET = 2048
FAMILIES = dict(zip(FAMILY_TYPES, ("A", "B", "C"), strict=True))
BAD_TYPES = ("PROCESS_FAIL", "EXTRA", "PARTIAL", "EMPTY", "WRONG", "FORMAT_FAIL", "TRUNCATED")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def commit_rows(path, rows):
    temp = path.with_suffix(".tmp")
    write_jsonl(rows, temp)
    temp.replace(path)


def frozen_arms(args):
    config = load_exp_config(args.config_path, require_frozen_cue=True)
    protocol = config["eval_protocol"]
    if (protocol["seed"], protocol["temperature"], protocol["top_p"]) != (SEED, TEMPERATURE, TOP_P) or BUDGET not in protocol["budgets"]:
        raise ValueError("Run constants and frozen evaluation protocol differ")
    selection = json.loads((args.output_dir / "cue_selection.json").read_text(encoding="utf-8"))
    cue = config["prefix_cue_frozen"]
    if cue["auto_best_cue"] != selection["auto_best_cue"] or sha(args.prompt_path) != selection["prompt_sha256"]:
        raise ValueError("Frozen cue or prompts differ from the calibration record")
    return config, {"B0_raw": "", "B0_auto_cue": cue["auto_best_cue"], "B0_structured_cue": cue["structured_cue"]}


def infer(args):
    _, arms = frozen_arms(args)
    rows = read_jsonl(args.prompt_path)
    load_prompt_rows(rows)
    subset = rows[args.shard_index::args.shard_count]
    engine = open_engine(args.model_path)
    for arm, cue in arms.items():
        all_rows = []
        for start in range(0, len(subset), 256):
            batch = subset[start:start + 256]
            path = args.output_dir / f"{arm}_shard{args.shard_index}_part{start}.jsonl"
            generated = read_jsonl(path) if path.exists() else list(generate(engine, batch, cue, BUDGET))
            if [r["problem_id"] for r in generated] != [r["problem_id"] for r in batch]:
                raise ValueError(f"Invalid or out-of-order batch: {path}")
            for row in generated:
                if row["cue"] != cue or not row["raw_output"].startswith(cue) or not 0 <= row["gen_tokens"] <= BUDGET:
                    raise ValueError(f"Invalid cue or generated token count: {arm}/{row['problem_id']}")
                row.update(arm=arm, max_tokens=BUDGET, seed=SEED, temperature=TEMPERATURE, top_p=TOP_P)
            commit_rows(path, generated)
            all_rows.extend(generated)
            print(f"{arm}: {len(all_rows)}/{len(subset)} rows on shard {args.shard_index}", flush=True)
        commit_rows(args.output_dir / f"{arm}_shard{args.shard_index}.jsonl", all_rows)


def idle_gpus():
    inventory = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits",
    ], text=True)
    active = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader",
    ], text=True).splitlines()
    return [
        {"id": int(index), "uuid": uuid, "name": name}
        for raw in csv.reader(inventory.splitlines())
        for index, uuid, name, memory, util in [[field.strip() for field in raw]]
        if "RTX 3090" in name and uuid not in active and int(memory) <= 64 and int(util) == 0
    ]


def launch(args):
    config, _ = frozen_arms(args)
    gpu_limit = config["compute"]["max_gpus"]
    gpus = idle_gpus()[:gpu_limit]
    if not gpus:
        raise RuntimeError("No eligible idle RTX 3090")
    started = time.time()
    manifest_path = args.output_dir / "inference_manifest.json"
    manifest = {
        "gpus": gpus, "elapsed_sec": None, "started_unix": started,
        "config_sha256": sha(args.config_path), "prompt_sha256": sha(args.prompt_path),
        "dataset_sha256": sha(args.dataset_path), "model_path": str(args.model_path),
        "verifier_sha256": sha(Path(__file__).resolve().parents[1] / "menv_v2" / "verifier.py"),
        "schema_sha256": sha(Path(__file__).resolve().parents[1] / "menv_v2" / "schemas.py"),
    }
    if manifest_path.exists():
        raise FileExistsError(f"Output directory already has {manifest_path.name}")
    write_json(manifest_path, manifest)
    print(f"Starting paired inference on physical GPUs {[gpu['id'] for gpu in gpus]}", flush=True)
    jobs = []
    for shard_index, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu["id"]),
               "SKIP_EXP_GPU_UUID": gpu["uuid"], "HF_HUB_OFFLINE": "1", "VLLM_PLUGINS": "",
               "OMP_NUM_THREADS": "1"}
        cmd = [sys.executable, "-u", "-m", __spec__.name, "infer", "--shard-index", str(shard_index),
               "--shard-count", str(len(gpus)), "--model-path", str(args.model_path),
               "--output-dir", str(args.output_dir), "--prompt-path", str(args.prompt_path),
               "--config-path", str(args.config_path)]
        with (args.output_dir / f"infer_shard{shard_index}.log").open("w", encoding="utf-8") as log:
            jobs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    manifest["worker_exit_codes"] = [job.wait() for job in jobs]
    manifest["elapsed_sec"] = round(time.time() - started, 2)
    write_json(manifest_path, manifest)
    if any(manifest["worker_exit_codes"]):
        raise RuntimeError(f"Paired inference worker failed: {manifest['worker_exit_codes']}")
    report(args)


def verify(task):
    problem, row, timeout_sec, model = task
    try:
        record = MathVerifier(timeout_sec).verify(
            problem, row["raw_output"], model_ckpt=model, seed=row["seed"], max_tokens=BUDGET,
            gen_tokens=row["gen_tokens"], stop_reason=row["stop_reason"],
        )
        return {**row, "verification_record": record.to_dict()}
    except Exception as exc:
        return {**row, "verification_exception": {"type": type(exc).__name__, "message": str(exc)}}


def summarize(records, arm, family):
    scores = [r["verification_record"] for r in records]
    tokens = [r["gen_tokens"] for r in records]
    tags = Counter(r["reject_tag"] for r in scores)
    grades = Counter(r["outcome_grade"] for r in scores)
    return {"arm": arm, "family": family, "n": len(scores), "accept": sum(r["accept"] for r in scores),
            "equiv": grades["EQUIV"], "has_not_found_gate": sum(r["has_not_found_gate"] for r in scores),
            "P50_tokens": token_percentile(tokens, 50), "P90_tokens": token_percentile(tokens, 90),
            "reject_tags": {tag.value: tags[tag.value] for tag in RejectTag},
            "outcomes": {grade.value: grades[grade.value] for grade in OutcomeGrade}}


def render_summary(data):
    lines = ["# 3000 题冻结 Cue 配对实验", "",
             "前填词计入 2048 token 预算。各占比用对应题型及实验臂的全部样本作分母。", "",
             "| 题型 | 实验臂 | N | accept | EQUIV | P50 | P90 | NONE | PROCESS_FAIL | MATH_FAIL | INFRA_FAIL |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in data["summaries"]:
        n = row["n"]
        counts = [row["accept"], row["equiv"]]
        rates = [f"{count}/{n} ({count/n:.2%})" for count in counts]
        tags = " | ".join(f"{row['reject_tags'][tag.value]/n:.2%}" for tag in RejectTag)
        lines.append(f"| {row['family']} | {row['arm']} | {n} | {' | '.join(rates)} | "
                     f"{row['P50_tokens']} | {row['P90_tokens']} | {tags} |")
    lines.extend(["", "## 双侧精确 McNemar 检验", "",
                  "改善表示 Raw 未通过、Cue 通过，退化表示相反。p 值未做多重比较校正。"
                  "总体与题型分项都包含参与无标签校准的 30 题。", "",
                  "| 题型 | 对照 | 指标 | N | 改善 | 退化 | p |", "|---|---|---|---:|---:|---:|---:|"])
    for row in data["mcnemar"]:
        lines.append(f"| {row['family']} | {row['arm']} vs Raw | {row['metric']} | {row['n_pairs']} | "
                     f"{row['rescued']} | {row['regressed']} | {row['p_value']:.6g} |")
    return "\n".join(lines) + "\n"


def render_bad_cases(buckets, arms, problem_map):
    explanations = {
        "PROCESS_FAIL": "终值等价，但可识别的过程表达式触发 Gate FAIL。",
        "EXTRA": "预测解集含全部金标准根，同时含额外根。",
        "PARTIAL": "预测解集仅覆盖部分金标准根。",
        "EMPTY": "Verifier 得到空预测集合，而金标准集合非空。",
        "WRONG": "可解析的预测终值与参考终值不等价。",
        "FORMAT_FAIL": "答案提取或数学表达式解析失败。",
        "TRUNCATED": "达到生成长度上限，按协议归为截断。",
    }
    lines = ["# 3000 题真实模型 Bad Cases", "",
             "统计单位为单题单臂输出，共 9000 条输出。根因先按 Verifier 的可观察证据记录。", "",
             "| 错因 | " + " | ".join(arms) + " | 总计 |", "|---|---:|---:|---:|---:|"]
    for kind, rows in buckets.items():
        counts = Counter(row["arm"] for row in rows)
        lines.append(f"| {kind} | " + " | ".join(str(counts[arm]) for arm in arms) + f" | {len(rows)} |")
    for kind, rows in buckets.items():
        lines.extend(["", f"## {kind}（{len(rows)} 条）", "", explanations[kind], ""])
        examples = []
        seen = set()
        for arm in arms:
            candidate = next((r for r in rows if r["arm"] == arm and r["problem_id"] not in seen), None)
            if candidate is not None:
                examples.append(candidate)
                seen.add(candidate["problem_id"])
        examples.extend(row for row in rows if row not in examples)
        for row in examples[:3]:
            score = row["verification_record"]
            problem = problem_map[row["problem_id"]]
            evidence = {"extracted_ans": score["extracted_ans"], "gold_answer": problem.gold_answer,
                        "stop_reason": row["stop_reason"], "error_detail": score["error_detail"],
                        "gate_results": score["gate_results"]}
            lines.extend([f"### {row['problem_id']} · {row['arm']} · {row['gen_tokens']} tokens", "",
                          "题面", "~~~~text", problem.prompt, "~~~~", "",
                          "判分证据", "~~~~json", json.dumps(evidence, ensure_ascii=False, indent=2), "~~~~", "",
                          "完整模型输出", "~~~~text", row["raw_output"], "~~~~", ""])
    return "\n".join(lines) + "\n"


def report(args):
    started = time.time()
    config, arms = frozen_arms(args)
    manifest = json.loads((args.output_dir / "inference_manifest.json").read_text(encoding="utf-8"))
    if (manifest["config_sha256"] != sha(args.config_path) or manifest["dataset_sha256"] != sha(args.dataset_path)
        or manifest["verifier_sha256"] != sha(Path(__file__).resolve().parents[1] / "menv_v2" / "verifier.py")
        or manifest["schema_sha256"] != sha(Path(__file__).resolve().parents[1] / "menv_v2" / "schemas.py")):
        raise ValueError("Inference input or verifier changed after the experiment started")
    problems = read_jsonl(args.dataset_path, cls=ProblemSpec)
    problem_map = {p.problem_id: p for p in problems}
    if len(problems) != 3000 or len(problem_map) != 3000 or Counter(p.family for p in problems) != dict.fromkeys(FAMILIES, 1000):
        raise ValueError("The gold dataset must contain 3000 unique problems, 1000 per family")
    buckets = {kind: [] for kind in BAD_TYPES}
    rows_by_arm = {}
    timeout = config["verifier"]["sympy_timeout_sec"]
    with ProcessPoolExecutor(max_workers=args.score_workers) as pool:
        for arm in arms:
            rows = [row for i in range(len(manifest["gpus"]))
                    for row in read_jsonl(args.output_dir / f"{arm}_shard{i}.jsonl")]
            keyed = {r["problem_id"]: r for r in rows}
            if len(rows) != len(keyed) or keyed.keys() != problem_map.keys():
                raise ValueError(f"Incomplete or duplicate paired results for {arm}")
            ordered = [keyed[pid] for pid in problem_map]
            commit_rows(args.output_dir / f"{arm}_raw.jsonl", ordered)
            scored = list(pool.map(verify, ((p, keyed[pid], timeout, config["models"]["pilot_base"])
                                           for pid, p in problem_map.items()), chunksize=12))
            commit_rows(args.output_dir / f"{arm}_verified.jsonl", scored)
            exceptions = [row for row in scored if "verification_exception" in row]
            if exceptions:
                raise RuntimeError(f"{arm}: {len(exceptions)} grader exceptions recorded in verified JSONL")
            rows_by_arm[arm] = scored
            for row in scored:
                score = row["verification_record"]
                if not score["accept"]:
                    bucket = "PROCESS_FAIL" if score["reject_tag"] == "PROCESS_FAIL" else score["outcome_grade"]
                    buckets[bucket].append(row)
            print(f"Verified {arm}: {len(scored)}", flush=True)

    summaries = []
    comparisons = []
    for family, label in ((None, "总体"), *FAMILIES.items()):
        maps = {}
        for arm, rows in rows_by_arm.items():
            cohort = [row for row in rows if family is None or row["family"] == family]
            summaries.append(summarize(cohort, arm, label))
            maps[arm] = {r["problem_id"]: r["verification_record"] for r in cohort}
        metrics = {"accept": lambda r: r["accept"], "EQUIV": lambda r: r["outcome_grade"] == "EQUIV"}
        for arm in ("B0_auto_cue", "B0_structured_cue"):
            for metric, predicate in metrics.items():
                comparisons.append({"family": label, "arm": arm, "metric": metric,
                                    **mcnemar(maps["B0_raw"], maps[arm], predicate)})
    selection = json.loads((args.output_dir / "cue_selection.json").read_text(encoding="utf-8"))
    scoring_elapsed = round(time.time() - started, 2)
    data = {"summaries": summaries, "mcnemar": comparisons, "bad_case_counts": {k: len(v) for k, v in buckets.items()},
            "calibration": selection, "inference": manifest, "scoring_elapsed_sec": scoring_elapsed,
            "total_active_elapsed_sec": round(selection["elapsed_sec"] + manifest["elapsed_sec"] + scoring_elapsed, 2)}
    (args.output_dir / "real_3000_paired_summary.md").write_text(render_summary(data), encoding="utf-8")
    (args.output_dir / "real_3000_bad_cases.md").write_text(render_bad_cases(buckets, arms, problem_map), encoding="utf-8")
    write_json(args.output_dir / "real_3000_summary.json", data)
    print("Saved real_3000_summary.json and both reports", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "infer", "report"))
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--prompt-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--score-workers", type=int, default=8)
    args = parser.parse_args()
    if args.command in {"launch", "infer"} and args.model_path is None:
        parser.error("--model-path is required for inference")
    if args.command in {"launch", "report"} and args.dataset_path is None:
        parser.error("--dataset-path is required for verification")
    {"launch": launch, "infer": infer, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
