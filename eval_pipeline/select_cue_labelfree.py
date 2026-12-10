"""Select a prefilled cue using answer agreement on a prompt-only calibration set."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import sympy as sp

from eval_pipeline.run_b0_eval import STOP_STRINGS, format_unified_prompt
from menv_v2.schemas import read_jsonl, write_jsonl
from menv_v2.verifier import _dedup_exprs, _parse_solution_set, extract_answer_layer1, is_expr_zero, parse_math_expr

CUES = ("Alright,", "Let's", "Wait,", "First,")
SEED = 42
TEMPERATURE = 0.6
TOP_P = 0.95


def open_engine(model_path):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not 1 <= len(visible) <= 4 or len(set(visible)) != len(visible) or not all(
        re.fullmatch(r"\d+", device) for device in visible
    ):
        raise RuntimeError(f"Set CUDA_VISIBLE_DEVICES to 1–4 distinct explicit devices: {visible!r}")
    import torch
    from vllm import LLM

    if torch.cuda.device_count() != len(visible):
        raise RuntimeError(f"Expected {len(visible)} visible CUDA devices, got {torch.cuda.device_count()}")
    expected_uuid = os.environ.get("SKIP_EXP_GPU_UUID")
    actual_uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    if expected_uuid and actual_uuid and str(actual_uuid).removeprefix("GPU-") != expected_uuid.removeprefix("GPU-"):
        raise RuntimeError(f"GPU UUID mismatch: {actual_uuid} != {expected_uuid}")

    return LLM(model=str(model_path), dtype="bfloat16", tensor_parallel_size=1,
               max_model_len=2304, gpu_memory_utilization=0.65, max_num_seqs=96,
               enforce_eager=True, trust_remote_code=False, seed=SEED)


def generate(engine, rows, cue, budget, repeats=1):
    from vllm import SamplingParams

    tokenizer = engine.get_tokenizer()
    cue_ids = tokenizer.encode(cue, add_special_tokens=False) if cue else []
    prompts = [
        {"prompt_token_ids": tokenizer.encode(
            format_unified_prompt(SimpleNamespace(prompt=row["prompt"])), add_special_tokens=False,
        ) + cue_ids}
        for row in rows
    ]
    params = SamplingParams(
        n=repeats, seed=SEED, temperature=TEMPERATURE, top_p=TOP_P, stop=STOP_STRINGS,
        max_tokens=budget - len(cue_ids),
    )
    outputs = engine.generate(prompts, params, use_tqdm=True)
    if len(outputs) != len(rows):
        raise RuntimeError(f"vLLM returned {len(outputs)} prompts for {len(rows)} inputs")
    for row, output in zip(rows, outputs, strict=True):
        if len(output.outputs) != repeats:
            raise RuntimeError(f"Unexpected completion count for {row['problem_id']}")
        for completion in output.outputs:
            yield {"problem_id": row["problem_id"], "family": row["family"],
                   "sample_index": completion.index, "cue": cue, "cue_tokens": len(cue_ids),
                   "raw_output": cue + completion.text, "stop_reason": completion.finish_reason or "stop",
                   "gen_tokens": len(cue_ids) + len(completion.token_ids),
                   "continuation_tokens": len(completion.token_ids)}


def normalize_answer(text, stop, answer_type):
    parse_mode, extracted, detail = extract_answer_layer1(text, stop)
    if extracted is None:
        return None, parse_mode, detail
    if answer_type == "set":
        roots, error = _parse_solution_set(extracted)
        if roots is None or any(root.free_symbols or root.is_real is False for root in roots):
            return None, parse_mode, {"reason": error or "root_not_real_constant", "extracted": extracted}
        return tuple(_dedup_exprs(roots, "x", 2.0)), parse_mode, detail
    expr, error = parse_math_expr(extracted.rsplit("=", 1)[-1], var_names=("x",))
    if expr is None:
        return None, parse_mode, {"reason": error, "extracted": extracted}
    allowed = {"x", "C", "c"} if answer_type == "integral" else {"x"}
    if any(symbol.name not in allowed for symbol in expr.free_symbols):
        return None, parse_mode, {"reason": "unexpected_free_symbol", "extracted": extracted}
    if answer_type == "integral":
        expr = sp.diff(expr, sp.Symbol("x", real=True))
    return expr, parse_mode, detail


def equivalent(a, b):
    if isinstance(a, tuple):
        return len(a) == len(b) and all(any(is_expr_zero(x-y)[0] for y in b) for x in a)
    return is_expr_zero(a-b)[0]


def score(rows, answer_type):
    clusters = []
    invalid = 0
    for row in rows:
        answer, mode, detail = normalize_answer(row["raw_output"], row["stop_reason"], answer_type)
        row.update(answer_parse_mode=mode, answer_parse_detail=detail,
                   normalized_answer=str(answer) if answer is not None else None)
        if answer is None:
            invalid += 1
            row["answer_cluster"] = None
            continue
        for index, cluster in enumerate(clusters):
            if equivalent(answer, cluster[0]):
                cluster[1] += 1
                break
        else:
            index = len(clusters)
            clusters.append([answer, 1])
        row["answer_cluster"] = index
    sizes = [count for _, count in clusters]
    n = len(rows)
    agreement = sum(math.comb(count, 2) for count in sizes) / math.comb(n, 2)
    # Invalid responses do not match one another, so each contributes a singleton.
    entropy = -sum(count/n * math.log2(count/n) for count in sizes + [1]*invalid)
    return {"agreement": agreement, "entropy_bits": entropy, "valid": n-invalid, "cluster_sizes": sizes}


def select(engine, prompt_path, output_dir):
    source = read_jsonl(prompt_path)
    families = defaultdict(list)
    for row in source:
        if set(row) != {"problem_id", "family", "prompt", "answer_type"}:
            raise ValueError("Cue selection accepts only prompt metadata and answer type")
        families[row["family"]].append(row)
    if len(families) != 3 or any(len(rows) != 20 for rows in families.values()):
        raise ValueError("Expected three families of twenty prompts")
    rng = random.Random(2026)
    selected = list(itertools.chain.from_iterable(rng.sample(rows, 5) for rows in families.values()))
    types = {row["problem_id"]: row["answer_type"] for row in selected}
    results = {}
    for index, cue in enumerate(CUES):
        print(f"Calibrating {cue!r} on 15 prompts x 8 samples", flush=True)
        samples = list(generate(engine, selected, cue, 1024, repeats=8))
        groups = defaultdict(list)
        for sample in samples:
            groups[sample["problem_id"]].append(sample)
        per_problem = {pid: score(rows, types[pid]) for pid, rows in groups.items()}
        results[cue] = {
            "agreement": sum(r["agreement"] for r in per_problem.values()) / len(selected),
            "entropy_bits": sum(r["entropy_bits"] for r in per_problem.values()) / len(selected),
            "valid_samples": sum(r["valid"] for r in per_problem.values()),
            "prefill_tokens": samples[0]["cue_tokens"], "per_problem": per_problem,
        }
        write_jsonl(samples, output_dir / f"cue_calibration_{index}.jsonl")
    best = max(CUES, key=lambda cue: (results[cue]["agreement"], -results[cue]["entropy_bits"]))
    report = {"auto_best_cue": best, "scores": results, "calibration_ids": list(types),
              "gpu_ids": os.environ["CUDA_VISIBLE_DEVICES"], "gpu_uuid": os.environ.get("SKIP_EXP_GPU_UUID"),
              "samples_per_problem": 8,
              "budget": 1024, "seed": SEED, "temperature": TEMPERATURE, "top_p": TOP_P}
    (output_dir / "cue_selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selected cue: {best!r}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--prompt-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    select(open_engine(args.model_path), args.prompt_path, args.output_dir)


if __name__ == "__main__":
    main()
