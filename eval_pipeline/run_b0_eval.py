"""B0 Baseline Evaluation Pipeline across Token Budgets (Run 1 - Stage B).

Supports vLLM (preferred) with HuggingFace Transformers fallback, full provenance logging,
95% Wilson confidence intervals, full-denominator accounting, and four evaluation suites:
  1. in_domain     : MENV-v2 300 problems (3 families x 100, independent seed)
  2. ood_math      : Local MATH-500 / AIME24 JSONL (Layer 1 & Layer 2 Verifier)
  3. general_probe : Local MMLU-Pro + HumanEval JSONL (200-300 items, <=2pp drop monitor)
  4. repaired      : Frozen repair holdout, with saved B0_auto_cue replay by default

Usage (Smoke Run):
    python -m eval_pipeline.run_b0_eval \
        --model_path models/Qwen3-1.7B-Base \
        --dataset_suite in_domain \
        --n_per_family 20 \
        --budgets 1024,2048 \
        --seed 42 --temperature 0.6 --top_p 0.95
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from menv_v2.generators import generate_all_families
from menv_v2.schemas import (
    VERIFIER_VERSION,
    Decision,
    OutcomeGrade,
    ParseMode,
    ProblemSpec,
    RejectTag,
    VerificationRecord,
    read_jsonl,
    write_jsonl,
)
from menv_v2.verifier import MathVerifier

# ---------------------------------------------------------------------------
# Frozen Evaluation Suite Registry
# ---------------------------------------------------------------------------

FROZEN_SUITE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "in_domain": {
        "description": "MENV-v2 in-domain benchmark (3 families x 100 = 300 problems, independent seed)",
        "default_n_per_family": 100,
        "default_seed": 7777,
        "verifier_layers": ["layer1", "layer2", "layer3"],
    },
    "ood_math": {
        "description": "Out-of-domain MATH-500 / AIME24 JSONL benchmark",
        "expected_fields": ["problem_id", "prompt", "answer"],
        "verifier_layers": ["layer1", "layer2"],
    },
    "general_probe": {
        "description": "Anti-forgetting general probe (MMLU-Pro + HumanEval 200-300 items, max drop <= 2.0pp)",
        "max_regression_pp": 2.0,
        "verifier_layers": ["layer1", "layer2"],
    },
    "repaired": {
        "description": "Frozen template-disjoint repaired evaluation set",
        "verifier_layers": ["layer1", "layer2", "layer3"],
    },
}

STOP_STRINGS = ["\n\nProblem:", "\nProblem:", "\n---\n", "<|endoftext|>", "<|im_end|>"]
PIPELINE_OUTPUTS = Path(__file__).resolve().parent / "outputs"
REPAIRED_SET = PIPELINE_OUTPUTS / "reusable_repaired_eval_set.jsonl"
REPAIRED_BASELINE = PIPELINE_OUTPUTS / "real_3000" / "B0_auto_cue_verified.jsonl"


# ---------------------------------------------------------------------------
# Statistics: 95% Wilson Confidence Interval & Full-Denominator Aggregation
# ---------------------------------------------------------------------------

def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Compute the 95% Wilson score confidence interval [L, U]."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def token_percentile(tokens: Sequence[int], percentile: float) -> float:
    """Linear interpolation between sorted token counts (inclusive endpoints)."""
    if not tokens:
        return 0.0
    ordered = sorted(tokens)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 2)


def summarize_budget_records(
    records: Sequence[VerificationRecord],
    budget: int,
) -> Dict[str, Any]:
    """Compute strict full-denominator metrics for one token budget."""
    n = len(records)
    grade_counts = Counter(r.outcome_grade for r in records)
    parse_counts = Counter(r.parse_mode for r in records)
    decision_counts = Counter(r.decision for r in records)

    equiv_cnt = grade_counts[OutcomeGrade.EQUIV.value]
    faithful_cnt = sum(1 for r in records if r.is_process_faithful)
    soft_cnt = sum(1 for r in records if r.is_soft_accept)
    avg_tokens = round(sum(r.gen_tokens for r in records) / n, 2) if n > 0 else 0.0
    token_counts = [r.gen_tokens for r in records]

    equiv_rate = round(equiv_cnt / n, 4) if n > 0 else 0.0
    faithful_rate = round(faithful_cnt / n, 4) if n > 0 else 0.0
    soft_rate = round(soft_cnt / n, 4) if n > 0 else 0.0
    trunc_rate = round(grade_counts[OutcomeGrade.TRUNCATED.value] / n, 4) if n > 0 else 0.0
    fmt_fail_rate = round(grade_counts[OutcomeGrade.FORMAT_FAIL.value] / n, 4) if n > 0 else 0.0

    decision_dist = {
        d.value: {
            "count": decision_counts[d.value],
            "rate": round(decision_counts[d.value] / n, 4) if n > 0 else 0.0,
        }
        for d in Decision
    }
    error_dist = {
        g.value: {
            "count": grade_counts[g.value],
            "rate": round(grade_counts[g.value] / n, 4) if n > 0 else 0.0,
        }
        for g in OutcomeGrade
    }
    parse_dist = {
        m.value: {
            "count": parse_counts[m.value],
            "rate": round(parse_counts[m.value] / n, 4) if n > 0 else 0.0,
        }
        for m in ParseMode
    }

    return {
        "budget": budget,
        "total": n,
        "equiv_count": equiv_cnt,
        "equiv_rate": equiv_rate,
        "equiv_wilson_95": list(wilson_ci_95(equiv_cnt, n)),
        "process_faithful_count": faithful_cnt,
        "process_faithful_rate": faithful_rate,
        "process_faithful_wilson_95": list(wilson_ci_95(faithful_cnt, n)),
        "soft_accept_count": soft_cnt,
        "soft_accept_rate": soft_rate,
        "truncated_rate": trunc_rate,
        "format_fail_rate": fmt_fail_rate,
        "fallback_warn_count": parse_counts[ParseMode.FALLBACK_WARN.value],
        "avg_gen_tokens": avg_tokens,
        "P50_tokens": token_percentile(token_counts, 50),
        "P90_tokens": token_percentile(token_counts, 90),
        "decision_distribution": decision_dist,
        "grade_distribution": error_dist,
        "parse_mode_distribution": parse_dist,
    }


# ---------------------------------------------------------------------------
# Unified Prompt Builder & Dataset Loaders
# ---------------------------------------------------------------------------

def format_unified_prompt(problem: ProblemSpec, tokenizer: Any = None, use_chat: bool = False) -> str:
    """Unified prompt requiring constraint checks + derivation steps + \\boxed{}."""
    user_msg = (
        "Solve the following mathematics problem step by step.\n"
        "First state any key domain or sign constraints and show your derivation steps clearly, "
        "then write your final answer inside \\boxed{...}.\n\n"
        f"Problem:\n{problem.prompt}"
    )
    if use_chat and tokenizer is not None and getattr(tokenizer, "chat_template", None):
        messages = [
            {
                "role": "system",
                "content": "You are a rigorous mathematics solver. Always check domain/sign constraints before solving and put your final answer inside \\boxed{...}.",
            },
            {"role": "user", "content": user_msg},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    return f"{user_msg}\n\nSolution:\n"


def _load_ood_or_probe_jsonl(path: Path, suite: str) -> List[ProblemSpec]:
    """Adapt external OOD math (MATH-500/AIME24) or general probe JSONL into ProblemSpec."""
    raw_rows = read_jsonl(path)
    problems: List[ProblemSpec] = []
    for idx, row in enumerate(raw_rows):
        if "gold_answer" in row and "node_gates" in row:
            problems.append(ProblemSpec.from_dict(row))
            continue
        pid = str(row.get("problem_id") or row.get("id") or f"{suite}_{idx:04d}")
        prompt = str(row.get("prompt") or row.get("problem") or row.get("question") or "")
        ans = str(row.get("answer") or row.get("gold") or row.get("target") or "")
        if not prompt or not ans:
            raise ValueError(f"Row {idx} in {path} missing prompt/answer fields")
        problems.append(
            ProblemSpec(
                problem_id=pid,
                family=str(row.get("family") or row.get("subject") or suite),
                template_hash=str(row.get("template_hash") or f"{suite}_{idx:04d}"),
                prompt=prompt,
                gold_answer={"type": "expr", "exprs": [ans], "var": "x"},
                node_gates=[],
                certificate={"source_suite": suite, "raw_answer": ans},
                provenance={"source_path": str(path), "index": idx, "suite": suite},
            )
        )
    return problems


def load_evaluation_dataset(
    dataset_suite: str,
    dataset_path: Optional[Path],
    n_per_family: Optional[int],
    in_domain_seed: int,
    output_dir: Path,
) -> Tuple[List[ProblemSpec], Path]:
    """Load or generate the requested evaluation dataset."""
    if dataset_suite == "repaired":
        path = dataset_path if dataset_path is not None else REPAIRED_SET
        rows = read_jsonl(path)
        tags = {row.get("suite_tag") for row in rows}
        if len(tags) != 1 or not tags <= {"repaired_v1", "repaired_v2"}:
            raise ValueError(f"Expected a single supported repaired evaluation suite: {path}")
        (tag,) = tags
        if len({row["problem_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate problem_id in repaired set: {path}")
        # Project to ProblemSpec, leaving diagnostic prompts and repaired outputs out of inference.
        return [
            ProblemSpec.from_dict({**row, "certificate": {}, "provenance": {"suite": tag}})
            for row in rows
        ], path
    if dataset_path is not None:
        if dataset_suite == "in_domain":
            return read_jsonl(dataset_path, cls=ProblemSpec), dataset_path
        return _load_ood_or_probe_jsonl(dataset_path, dataset_suite), dataset_path

    if dataset_suite == "in_domain":
        cfg = FROZEN_SUITE_CONFIGS["in_domain"]
        count = n_per_family if n_per_family is not None else int(cfg["default_n_per_family"])
        problems = generate_all_families(n_per_family=count, seed=in_domain_seed)
        saved_path = output_dir / f"dataset_in_domain_{len(problems)}_seed{in_domain_seed}.jsonl"
        write_jsonl(problems, saved_path)
        return problems, saved_path

    raise ValueError(
        f"dataset_suite={dataset_suite!r} requires --dataset_path pointing to local JSONL."
    )


# ---------------------------------------------------------------------------
# Inference Engines (vLLM primary + HuggingFace Transformers fallback)
# ---------------------------------------------------------------------------

class BaseInferenceEngine:
    def generate_batch(
        self,
        prompts: List[str],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> List[Tuple[str, int, str]]:
        """Return list of `(raw_output, gen_tokens, stop_reason)`."""
        raise NotImplementedError


class VLLMEngine(BaseInferenceEngine):
    def __init__(self, model_path: str) -> None:
        from vllm import LLM  # type: ignore

        self.llm = LLM(model=model_path, trust_remote_code=True)
        self.tokenizer = self.llm.get_tokenizer()

    def generate_batch(
        self,
        prompts: List[str],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> List[Tuple[str, int, str]]:
        from vllm import SamplingParams  # type: ignore

        sp_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
            stop=STOP_STRINGS,
        )
        outputs = self.llm.generate(prompts, sp_params)
        results: List[Tuple[str, int, str]] = []
        for out in outputs:
            cand = out.outputs[0]
            gen_tokens = len(cand.token_ids)
            finish_reason = cand.finish_reason or ("length" if gen_tokens >= max_tokens else "stop")
            results.append((cand.text, gen_tokens, finish_reason))
        return results


class TransformersEngine(BaseInferenceEngine):
    def __init__(self, model_path: str, batch_size: int = 4) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.batch_size = max(1, batch_size)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else (
            torch.float16 if self.device == "cuda" else torch.float32
        )

        print(f"[TransformersEngine] Loading {model_path} on {self.device} ({dtype})...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()
        print(f"[TransformersEngine] Model loaded successfully.", flush=True)

    def generate_batch(
        self,
        prompts: List[str],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> List[Tuple[str, int, str]]:
        torch = self.torch
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)

        results: List[Tuple[str, int, str]] = []
        total = len(prompts)
        pad_id = self.tokenizer.pad_token_id
        eos_ids = self.tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            eos_id_set = {eos_ids}
        elif isinstance(eos_ids, (list, tuple, set)):
            eos_id_set = set(eos_ids)
        else:
            eos_id_set = set()

        for start in range(0, total, self.batch_size):
            batch_prompts = prompts[start : start + self.batch_size]
            enc = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=False,
            ).to(self.device)
            input_len = enc["input_ids"].shape[1]

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "pad_token_id": pad_id,
                "stop_strings": STOP_STRINGS,
                "tokenizer": self.tokenizer,
            }
            if temperature > 0.0:
                gen_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": temperature,
                        "top_p": top_p,
                    }
                )
            else:
                gen_kwargs["do_sample"] = False

            with torch.inference_mode():
                out_ids = self.model.generate(**enc, **gen_kwargs)

            for row_idx in range(out_ids.shape[0]):
                gen_seq = out_ids[row_idx, input_len:].tolist()
                # Trim trailing pad tokens
                while gen_seq and gen_seq[-1] == pad_id:
                    gen_seq.pop()
                gen_tokens = len(gen_seq)
                text = self.tokenizer.decode(gen_seq, skip_special_tokens=True)

                # Determine if stopped by stop_string or EOS vs max_tokens length
                hit_stop_str = False
                for ss in STOP_STRINGS:
                    if ss in text:
                        text = text.split(ss)[0]
                        hit_stop_str = True
                hit_eos = bool(gen_seq and gen_seq[-1] in eos_id_set)

                if gen_tokens >= max_tokens and not hit_eos and not hit_stop_str:
                    stop_reason = "length"
                else:
                    stop_reason = "stop"

                results.append((text, gen_tokens, stop_reason))

            done = min(start + self.batch_size, total)
            print(
                f"  [budget={max_tokens}] generated {done}/{total} samples",
                flush=True,
            )

        return results


def build_engine(model_path: str, backend: str, batch_size: int) -> Tuple[BaseInferenceEngine, str]:
    if backend in {"auto", "vllm"}:
        try:
            import vllm  # noqa: F401
            return VLLMEngine(model_path), "vllm"
        except Exception as exc:
            if backend == "vllm":
                raise RuntimeError(f"vLLM requested but unavailable: {exc}") from exc
            print(f"[Info] vLLM unavailable ({exc}); falling back to HuggingFace Transformers.", flush=True)
    return TransformersEngine(model_path, batch_size=batch_size), "transformers"


# ---------------------------------------------------------------------------
# CLI & Main Runner
# ---------------------------------------------------------------------------

def format_markdown_summary_table(summaries: Sequence[Dict[str, Any]]) -> str:
    header = (
        "| Budget | N | EQUIV Rate (95% Wilson CI) | Strict Faithful / STRONG (95% CI) | "
        "SOFT_ACCEPT | PROCESS_REJ | PARTIAL | EXTRA | EMPTY | WRONG | FORMAT_FAIL | TRUNCATED | FallbackWarn | Avg Tokens | P50_tokens | P90_tokens |"
    )
    sep = "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for s in summaries:
        eq_ci = s["equiv_wilson_95"]
        pf_ci = s["process_faithful_wilson_95"]
        gd = s["grade_distribution"]
        dd = s["decision_distribution"]
        lines.append(
            f"| {s['budget']} | {s['total']} | "
            f"{s['equiv_rate']*100:.2f}% [{eq_ci[0]*100:.1f}%, {eq_ci[1]*100:.1f}%] | "
            f"{s['process_faithful_rate']*100:.2f}% [{pf_ci[0]*100:.1f}%, {pf_ci[1]*100:.1f}%] | "
            f"{dd['SOFT_ACCEPT']['count']} ({dd['SOFT_ACCEPT']['rate']*100:.1f}%) | "
            f"{dd['PROCESS_REJECT']['count']} ({dd['PROCESS_REJECT']['rate']*100:.1f}%) | "
            f"{gd['PARTIAL']['count']} ({gd['PARTIAL']['rate']*100:.1f}%) | "
            f"{gd['EXTRA']['count']} ({gd['EXTRA']['rate']*100:.1f}%) | "
            f"{gd['EMPTY']['count']} ({gd['EMPTY']['rate']*100:.1f}%) | "
            f"{gd['WRONG']['count']} ({gd['WRONG']['rate']*100:.1f}%) | "
            f"{gd['FORMAT_FAIL']['count']} ({gd['FORMAT_FAIL']['rate']*100:.1f}%) | "
            f"{gd['TRUNCATED']['count']} ({gd['TRUNCATED']['rate']*100:.1f}%) | "
            f"{s['fallback_warn_count']} | {s['avg_gen_tokens']:.1f} | {s['P50_tokens']:.1f} | {s['P90_tokens']:.1f} |"
        )
    return "\n".join(lines)


def summarize_repaired_records(records: Sequence[VerificationRecord], budget: int) -> Dict[str, Any]:
    accepted = sum(r.accept for r in records)
    tags = Counter(r.reject_tag for r in records)
    tokens = [r.gen_tokens for r in records]
    return {
        "budget": budget,
        "total": len(records),
        "accept": accepted,
        "accept_rate": accepted / len(records) if records else 0.0,
        "reject_tags": {tag.value: tags[tag.value] for tag in RejectTag},
        "P50_tokens": token_percentile(tokens, 50),
        "P90_tokens": token_percentile(tokens, 90),
    }


def format_repaired_summary(summaries: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| Budget | N | accept | NONE | PROCESS_FAIL | MATH_FAIL | INFRA_FAIL | P50_tokens | P90_tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        tags = " | ".join(str(row["reject_tags"][tag.value]) for tag in RejectTag)
        lines.append(
            f"| {row['budget']} | {row['total']} | {row['accept']} ({row['accept_rate']:.2%}) | "
            f"{tags} | {row['P50_tokens']:.2f} | {row['P90_tokens']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run B0 baseline evaluation across token budgets.")
    parser.add_argument("--model_path", type=str, help="Local model directory or HF ID for fresh inference")
    parser.add_argument("--dataset_path", type=Path, default=None, help="Optional input dataset JSONL")
    parser.add_argument(
        "--dataset_suite", "--suite",
        type=str,
        default="in_domain",
        choices=list(FROZEN_SUITE_CONFIGS.keys()),
        help="Frozen evaluation suite entrypoint",
    )
    parser.add_argument(
        "--reuse-outputs", type=Path,
        help="Saved baseline generations to reverify for --suite repaired, with no model inference",
    )
    parser.add_argument("--dataset_name", type=str, default=None, help="Output file dataset tag")
    parser.add_argument("--n_per_family", type=int, default=None, help="Override in_domain count per family")
    parser.add_argument("--in_domain_seed", type=int, default=7777, help="Seed for in_domain generation")
    parser.add_argument("--budgets", type=str, help="Comma-separated max_tokens (repaired default: 2048)")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p nucleus sampling")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for Transformers fallback")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "vllm", "transformers"])
    parser.add_argument("--use_chat_template", action="store_true", help="Use chat template if available")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory for JSONL outputs and summary report",
    )
    args = parser.parse_args(argv)

    repaired = args.dataset_suite == "repaired"
    replay_path = args.reuse_outputs
    if repaired and args.model_path is None and replay_path is None:
        replay_path = REPAIRED_BASELINE
    if replay_path is not None and (not repaired or args.model_path is not None):
        parser.error("--reuse-outputs requires --suite repaired without --model_path")
    if replay_path is None and args.model_path is None:
        parser.error("--model_path is required for fresh inference")

    budget_spec = args.budgets or ("2048" if repaired else "1024,2048,4096,8192")
    try:
        budgets = [int(b.strip()) for b in budget_spec.split(",") if b.strip()]
    except ValueError:
        parser.error("--budgets must contain integers")
    if not budgets or len(set(budgets)) != len(budgets) or min(budgets) < 1:
        parser.error("--budgets must contain distinct positive integers")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_tag = args.dataset_name or args.dataset_suite

    problems, resolved_dataset_path = load_evaluation_dataset(
        dataset_suite=args.dataset_suite,
        dataset_path=args.dataset_path,
        n_per_family=args.n_per_family,
        in_domain_seed=args.in_domain_seed,
        output_dir=args.output_dir,
    )
    print(f"[Dataset] suite={args.dataset_suite} | N={len(problems)} | path={resolved_dataset_path}", flush=True)

    saved = {}
    if replay_path is not None:
        for row in read_jsonl(replay_path):
            key = (row["max_tokens"], row["problem_id"])
            if key in saved:
                raise ValueError(f"Duplicate saved baseline output: {key}")
            saved[key] = row
        required = {(budget, problem.problem_id) for budget in budgets for problem in problems}
        missing = required - saved.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} baseline outputs, including {min(missing)}")
        checkpoints = {
            saved[key].get("verification_record", {}).get("model_ckpt")
            or saved[key].get("model_ckpt") or "Qwen3-1.7B-Base"
            for key in required
        }
        (model_ckpt,) = checkpoints
        backend_used = "offline_replay"
    else:
        model_ckpt = Path(args.model_path).name
        engine, backend_used = build_engine(args.model_path, args.backend, args.batch_size)
        prompts = [
            format_unified_prompt(p, tokenizer=getattr(engine, "tokenizer", None), use_chat=args.use_chat_template)
            for p in problems
        ]
    verifier = MathVerifier(timeout_sec=2.0)

    budget_summaries: List[Dict[str, Any]] = []
    output_files: Dict[str, str] = {}

    for budget in budgets:
        t0 = time.perf_counter()
        print(f"\n[Eval] Running model={model_ckpt} | budget={budget} | backend={backend_used}", flush=True)
        if replay_path is not None:
            generations = []
            for problem in problems:
                row = saved[(budget, problem.problem_id)]
                if (
                    row["family"] != problem.family
                    or not 0 <= row["gen_tokens"] <= budget
                    or (row["seed"], row["temperature"], row["top_p"]) != (args.seed, args.temperature, args.top_p)
                    or (row.get("template_hash") is not None and row["template_hash"] != problem.template_hash)
                ):
                    raise ValueError(f"Inconsistent saved baseline provenance: {problem.problem_id}")
                generations.append((row["raw_output"], row["gen_tokens"], row["stop_reason"]))
        else:
            generations = engine.generate_batch(
                prompts=prompts,
                max_tokens=budget,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
            )

        provenance_rows: List[Dict[str, Any]] = []
        vrecords: List[VerificationRecord] = []

        for prob, (raw_output, gen_tokens, stop_reason) in zip(problems, generations, strict=True):
            vrec = verifier.verify(
                prob,
                raw_output,
                model_ckpt=model_ckpt,
                seed=args.seed,
                max_tokens=budget,
                gen_tokens=gen_tokens,
                stop_reason=stop_reason,
            )
            vrecords.append(vrec)
            provenance_rows.append(
                {
                    "problem_id": prob.problem_id,
                    "family": prob.family,
                    "template_hash": prob.template_hash,
                    "model_ckpt": model_ckpt,
                    "backend": backend_used,
                    "seed": args.seed,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_tokens": budget,
                    "gen_tokens": gen_tokens,
                    "stop_reason": stop_reason,
                    "raw_output": raw_output,
                    "verification_record": vrec.to_dict(),
                }
            )
            if repaired:
                provenance_rows[-1].update(accept=vrec.accept, reject_tag=vrec.reject_tag)

        out_path = args.output_dir / f"b0_{dataset_tag}_budget{budget}.jsonl"
        write_jsonl(provenance_rows, out_path)
        output_files[str(budget)] = str(out_path)

        summary = summarize_repaired_records(vrecords, budget) if repaired else summarize_budget_records(vrecords, budget)
        summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        budget_summaries.append(summary)

    table_md = format_repaired_summary(budget_summaries) if repaired else format_markdown_summary_table(budget_summaries)
    summary_payload = {
        "verifier_version": VERIFIER_VERSION,
        "model_ckpt": model_ckpt,
        "model_path": args.model_path,
        "replay_path": str(replay_path) if replay_path is not None else None,
        "backend": backend_used,
        "dataset_suite": args.dataset_suite,
        "dataset_name": dataset_tag,
        "dataset_path": str(resolved_dataset_path),
        "num_problems": len(problems),
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "output_files": output_files,
        "budget_summaries": budget_summaries,
        "summary_table_markdown": table_md,
    }
    summary_path = args.output_dir / f"b0_{dataset_tag}_summary.json"
    with summary_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print(f"B0 Evaluation Summary ({model_ckpt} | {dataset_tag} | N={len(problems)} | {VERIFIER_VERSION})")
    print("=" * 96)
    print(table_md)
    print("=" * 96)
    print(f"Summary JSON: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
