"""Prepare public-only repair prompts, run one vLLM round, and score with the frozen verifier."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
RUN_DIR = OUTPUT_DIR / "one_round_repair"
DATASET_PATH = OUTPUT_DIR / "generated_3000_problems_seed2026.jsonl"
BASELINE_PATH = OUTPUT_DIR / "real_3000" / "B0_auto_cue_verified.jsonl"
PUBLIC_PATH = OUTPUT_DIR / "real_3000" / "prompts_only.jsonl"
FAMILIES = {
    "transcendental_sub_integral": "A",
    "domain_constrained_eq": "B",
    "parametric_simplification": "C",
}
EXPECTED_FAILURES = {"A": 575, "B": 243, "C": 181}
PROMPT_KEYS = {"problem_id", "family", "repair_prompt"}
CUE = "Let's"
BUDGET = 2048
SEED = 42
TEMPERATURE = 0.6
TOP_P = 0.95
MODEL = "Qwen3-1.7B-Base"
CONTEXT_LEN = 4608
STOP_STRINGS = ["\n\nProblem:", "\nProblem:", "\n---\n", "<|endoftext|>", "<|im_end|>"]
INTEGRAL = re.compile(r"\$\$\\int\s*(.*?)\s*(?:\\[,;]\s*)?dx\s*\$\$", re.S)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_rows(rows):
    indexed = {row["problem_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate problem_id")
    return indexed


def integral_diagnostic(public_prompt, extracted_answer):
    import sympy as sp
    from menv_v2.verifier import SymPyTimeoutError, parse_math_expr, run_with_timeout

    match = INTEGRAL.search(public_prompt)
    if not match:
        raise ValueError("Family A prompt does not have a recognizable public integrand")
    integrand, error = parse_math_expr(match.group(1), var_names=("x",))
    if integrand is None or integrand == 0:
        raise ValueError(f"Invalid public integrand: {error}")
    candidate, _ = parse_math_expr((extracted_answer or "").rsplit("=", 1)[-1], var_names=("x",))
    if candidate is None:
        return "candidate_parse_failed"
    x = sp.Symbol("x", real=True)

    def compare():
        ratio = sp.simplify(sp.cancel(sp.diff(candidate, x) / integrand))
        if not ratio.free_symbols and ratio.is_finite is True and ratio.is_real is True:
            if sp.simplify(ratio - 1).is_zero is False:
                return "derivative_constant_mismatch"
        return "derivative_mismatch"

    try:
        return run_with_timeout(compare)
    except SymPyTimeoutError:
        return "derivative_check_timeout"
    except (ArithmeticError, ValueError, TypeError, NotImplementedError):
        return "derivative_check_error"


def env_step(family, grade, tag, public_prompt, extracted_answer):
    """Return a fixed diagnostic message. This function has no gold input."""
    if tag == "PROCESS_FAIL":
        return "process_check", "请逐项复查定义域、符号与中间推导的一致性，并验证最后的结果。"
    if family == "A" and grade == "WRONG":
        reason = integral_diagnostic(public_prompt, extracted_answer)
        if reason == "derivative_constant_mismatch":
            return reason, "求导回代与原被积函数相差常数系数或负号，请重新核对 du 系数与符号。"
        return reason, "求导回代不匹配，请重新核对换元与回代步骤。"
    if grade == "TRUNCATED":
        if family == "A":
            return "truncated", r"上轮反复改写导致截断，请直接选定单一主换元并在 5 步内完成积分并给出 \boxed{...}。"
        return "truncated", r"上一轮被截断。请保留必要的检查和中间步骤，在预算内完成并给出 \boxed{...}。"
    if grade == "FORMAT_FAIL":
        return "format_check", r"请重新求解，并在 \boxed{...} 中写出完整最终答案，避免占位符。"
    if family == "B":
        return {
            "EMPTY": ("recheck_empty_set", "原方程存在实根，请复查定义域和验根过程是否误杀有效根。"),
            "PARTIAL": ("recheck_missing_roots", "请核对因式分解是否遗漏候选根，再逐个代回原方程。"),
            "EXTRA": ("recheck_extra_roots", "请核对定义域，并将每个候选根代回原方程，排除增根。"),
            "WRONG": ("recheck_equation", "请核对定义域和因式分解，并将候选根逐一代回原方程验根。"),
        }[grade]
    if family == "C" and grade == "WRONG":
        return "recheck_sign", "请核对给定区间内三角函数的象限符号，以及绝对值或根式去符号后的正负号。"
    raise ValueError(f"Unexpected failure: {family}/{tag}/{grade}")


def prepare(args):
    from eval_pipeline.run_b0_eval import format_unified_prompt

    started = time.time()
    public = index_rows(read_rows(args.public_path))
    baseline = index_rows(read_rows(args.baseline_path))
    if len(public) != 3000 or public.keys() != baseline.keys():
        raise ValueError("Public prompts and the original baseline must match all 3000 IDs")
    prompts, metadata = [], []
    for pid, row in baseline.items():
        old = row["verification_record"]
        if (row["arm"], row["cue"], row["max_tokens"], row["seed"], row["temperature"], row["top_p"]) != (
            "B0_auto_cue", CUE, BUDGET, SEED, TEMPERATURE, TOP_P
        ) or type(old["accept"]) is not bool:
            raise ValueError(f"Invalid frozen baseline provenance for {pid}")
        if old["accept"]:
            continue
        family = row["family"]
        prompt = public[pid]["prompt"]
        if public[pid]["family"] != family or not row["raw_output"].startswith(CUE):
            raise ValueError(f"Invalid public prompt or cue for {pid}")
        reason, hint = env_step(FAMILIES[family], old["outcome_grade"], old["reject_tag"],
                                prompt, old["extracted_ans"])
        context = (
            f"{prompt}\n\nPrevious attempt (model output, for review):\n"
            f"<previous_attempt>\n{row['raw_output']}\n</previous_attempt>\n\n"
            f"Diagnostic feedback:\n{hint}\n\n"
            "Solve the original problem again using the feedback. Give one complete revised solution."
        )
        repair_prompt = format_unified_prompt(SimpleNamespace(prompt=context)) + CUE
        prompts.append({"problem_id": pid, "family": family, "repair_prompt": repair_prompt})
        metadata.append({
            "problem_id": pid, "family": family, "orig_reject_tag": old["reject_tag"],
            "orig_outcome_grade": old["outcome_grade"], "diagnostic_reason": reason, "diagnostic": hint,
            "orig_gen_tokens": row["gen_tokens"],
        })
    if Counter(FAMILIES[row["family"]] for row in prompts) != EXPECTED_FAILURES:
        raise ValueError("Unexpected family failure counts")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = args.run_dir / "repair_prompts.jsonl"
    write_rows(prompt_path, prompts)
    write_rows(args.run_dir / "repair_input_metadata.jsonl", metadata)
    write_json(args.run_dir / "repair_preparation.json", {
        "started_unix": started, "elapsed_sec": round(time.time() - started, 2),
        "prompt_sha256": file_sha(prompt_path), "baseline_sha256": file_sha(args.baseline_path),
        "public_prompt_sha256": file_sha(args.public_path), "diagnostic_counts": dict(
            Counter(row["diagnostic_reason"] for row in metadata)),
    })
    print(f"Prepared {len(prompts)} public-only repair prompts", flush=True)


def public_inputs(path):
    rows = read_rows(path)
    index_rows(rows)
    if len(rows) != sum(EXPECTED_FAILURES.values()) or any(
        set(row) != PROMPT_KEYS or not row["repair_prompt"].endswith(CUE) for row in rows
    ):
        raise ValueError("Invalid public-only repair packet")
    return rows


def idle_gpus():
    query = ["nvidia-smi", "--format=csv,noheader,nounits"]
    inventory = subprocess.check_output(
        [*query, "--query-gpu=index,uuid,name,memory.used,utilization.gpu"], text=True)
    active = set(subprocess.check_output(
        [*query, "--query-compute-apps=gpu_uuid"], text=True).split())
    return [
        {"id": int(index), "uuid": uuid, "name": name}
        for fields in csv.reader(inventory.splitlines())
        for index, uuid, name, memory, utilization in [[field.strip() for field in fields]]
        if "RTX 3090" in name and uuid not in active and int(memory) <= 64 and int(utilization) == 0
    ]


def infer(args):
    import torch
    from vllm import LLM, SamplingParams

    if not re.fullmatch(r"\d+", os.environ.get("CUDA_VISIBLE_DEVICES", "")) or torch.cuda.device_count() != 1:
        raise RuntimeError("Each repair worker requires exactly one pinned CUDA GPU index")
    expected_uuid = os.environ["REPAIR_GPU_UUID"].removeprefix("GPU-")
    actual_uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    if actual_uuid and str(actual_uuid).removeprefix("GPU-") != expected_uuid:
        raise RuntimeError(f"Pinned GPU UUID mismatch: {actual_uuid} != {expected_uuid}")
    rows = public_inputs(args.run_dir / "repair_prompts.jsonl")[args.shard_index::args.shard_count]
    engine = LLM(model=str(args.model_path), dtype="bfloat16", tensor_parallel_size=1,
                 max_model_len=CONTEXT_LEN, gpu_memory_utilization=0.65, max_num_seqs=96,
                 enforce_eager=True, trust_remote_code=False, seed=SEED)
    tokenizer = engine.get_tokenizer()
    cue_ids = tokenizer.encode(CUE, add_special_tokens=False)
    params = SamplingParams(n=1, seed=SEED, temperature=TEMPERATURE, top_p=TOP_P,
                            stop=STOP_STRINGS, max_tokens=BUDGET - len(cue_ids))
    result = []
    max_prompt_tokens = 0
    for start in range(0, len(rows), 128):
        batch = rows[start:start + 128]
        prompts = [
            {"prompt_token_ids": tokenizer.encode(row["repair_prompt"][:-len(CUE)], add_special_tokens=False) + cue_ids}
            for row in batch
        ]
        for row, prompt in zip(batch, prompts, strict=True):
            length = len(prompt["prompt_token_ids"])
            max_prompt_tokens = max(max_prompt_tokens, length)
            if length + params.max_tokens > CONTEXT_LEN:
                raise ValueError(f"Repair context exceeds limit for {row['problem_id']}: {length} tokens")
        outputs = engine.generate(prompts, params, use_tqdm=False)
        for row, output in zip(batch, outputs, strict=True):
            (completion,) = output.outputs
            result.append({
                "problem_id": row["problem_id"], "family": row["family"],
                "repaired_output": CUE + completion.text,
                "gen_tokens": len(cue_ids) + len(completion.token_ids),
                "stop_reason": completion.finish_reason or "stop",
            })
        write_rows(args.run_dir / f"repair_shard_{args.shard_index}.jsonl", result)
        print(f"Shard {args.shard_index}: {len(result)}/{len(rows)}", flush=True)
    print(f"Maximum prompt tokens: {max_prompt_tokens}", flush=True)


def launch(args):
    prompt_path = args.run_dir / "repair_prompts.jsonl"
    rows = public_inputs(prompt_path)
    if not 1 <= args.max_gpus <= 4:
        raise ValueError("The maximum number of GPUs must be in [1, 4]")
    gpus = idle_gpus()[:args.max_gpus]
    if not gpus:
        raise RuntimeError("No idle RTX 3090")
    manifest_path = args.run_dir / "repair_inference_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Choose a fresh remote run directory: {manifest_path}")
    started = time.time()
    manifest = {
        "host": os.uname().nodename, "gpus": gpus, "started_unix": started,
        "prompt_sha256": file_sha(prompt_path), "model_path": str(args.model_path),
        "budget": BUDGET, "seed": SEED, "temperature": TEMPERATURE, "top_p": TOP_P, "cue": CUE,
        "context_len": CONTEXT_LEN,
    }
    write_json(manifest_path, manifest)
    print(f"Repair inference pinned to physical RTX 3090 IDs {[gpu['id'] for gpu in gpus]}", flush=True)
    workers = []
    for idx, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu["id"]), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "REPAIR_GPU_UUID": gpu["uuid"],
               "HF_HUB_OFFLINE": "1", "VLLM_PLUGINS": "", "OMP_NUM_THREADS": "1"}
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "infer", "--run-dir", str(args.run_dir),
               "--shard-index", str(idx), "--shard-count", str(len(gpus)), "--model-path", str(args.model_path)]
        with (args.run_dir / f"repair_gpu_{gpu['id']}.log").open("w", encoding="utf-8") as log:
            workers.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    manifest["worker_exit_codes"] = [worker.wait() for worker in workers]
    manifest["elapsed_sec"] = round(time.time() - started, 2)
    write_json(manifest_path, manifest)
    if any(manifest["worker_exit_codes"]):
        raise RuntimeError(f"Repair worker failed: {manifest['worker_exit_codes']}")
    merged = {}
    for idx in range(len(gpus)):
        shard = read_rows(args.run_dir / f"repair_shard_{idx}.jsonl")
        if [row["problem_id"] for row in shard] != [row["problem_id"] for row in rows[idx::len(gpus)]]:
            raise ValueError(f"Incomplete repair shard {idx}")
        merged.update(index_rows(shard))
    write_rows(args.run_dir / "repair_raw.jsonl", [merged[row["problem_id"]] for row in rows])
    print(f"Generated {len(merged)} repairs in {manifest['elapsed_sec']:.2f}s", flush=True)


def score_one(task):
    from menv_v2.verifier import MathVerifier

    problem, raw = task
    return MathVerifier().verify(
        problem, raw["repaired_output"], model_ckpt=MODEL, seed=SEED, max_tokens=BUDGET,
        gen_tokens=raw["gen_tokens"], stop_reason=raw["stop_reason"],
    ).to_dict()


def score(args):
    from menv_v2.schemas import ProblemSpec
    from menv_v2 import verifier

    started = time.time()
    prompt_path = args.run_dir / "repair_prompts.jsonl"
    manifest = json.loads((args.run_dir / "repair_inference_manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["prompt_sha256"] != file_sha(prompt_path)
        or (manifest["budget"], manifest["seed"], manifest["temperature"], manifest["top_p"], manifest["cue"])
        != (BUDGET, SEED, TEMPERATURE, TOP_P, CUE)
        or Path(manifest["model_path"]).name != MODEL
        or not 1 <= len(manifest["gpus"]) <= 4
        or len(manifest["worker_exit_codes"]) != len(manifest["gpus"])
        or any(manifest["worker_exit_codes"])
    ):
        raise ValueError("Repair manifest does not certify this complete prompt packet")
    prompts = public_inputs(prompt_path)
    metadata = index_rows(read_rows(args.run_dir / "repair_input_metadata.jsonl"))
    raw = index_rows(read_rows(args.run_dir / "repair_raw.jsonl"))
    if raw.keys() != metadata.keys() or raw.keys() != index_rows(prompts).keys():
        raise ValueError("Repair inputs, diagnostic metadata, and outputs do not share the same IDs")
    problems = index_rows(read_rows(args.dataset_path))
    tasks = []
    for prompt in prompts:
        pid = prompt["problem_id"]
        if not 0 <= raw[pid]["gen_tokens"] <= BUDGET or not raw[pid]["repaired_output"].startswith(CUE):
            raise ValueError(f"Invalid repair output for {pid}")
        if not (raw[pid]["family"] == metadata[pid]["family"] == problems[pid]["family"] == prompt["family"]):
            raise ValueError(f"Repair family mismatch for {pid}")
        tasks.append((ProblemSpec.from_dict(problems[pid]), raw[pid]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = list(pool.map(score_one, tasks, chunksize=8))
    rows = []
    for prompt, record in zip(prompts, scores, strict=True):
        pid = prompt["problem_id"]
        rows.append({
            **prompt, **metadata[pid], **raw[pid], "template_hash": problems[pid]["template_hash"],
            "repaired_accept": record["accept"], "repaired_reject_tag": record["reject_tag"],
            "repaired_outcome_grade": record["outcome_grade"], "verification_record": record,
        })
    write_rows(args.run_dir / "repair_verified.jsonl", rows)
    write_json(args.run_dir / "repair_scoring.json", {
        "elapsed_sec": round(time.time() - started, 2), "verifier_sha256": file_sha(Path(verifier.__file__)),
        "dataset_sha256": file_sha(args.dataset_path), "rows": len(rows),
        "host": platform.node(), "platform": sys.platform,
    })
    print(f"Verified {len(rows)} repairs, accepted {sum(row['repaired_accept'] for row in rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "launch", "infer", "score"))
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--baseline-path", type=Path, default=BASELINE_PATH)
    parser.add_argument("--public-path", type=Path, default=PUBLIC_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DATASET_PATH)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.command in {"infer", "launch"} and args.model_path is None:
        parser.error("--model-path is required for GPU inference")
    {"prepare": prepare, "launch": launch, "infer": infer, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
