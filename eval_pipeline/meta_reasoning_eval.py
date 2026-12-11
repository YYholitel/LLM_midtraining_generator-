"""4-Pillar Meta-Reasoning Evaluation Suite (`eval_pipeline/meta_reasoning_eval.py`).

Quantifies genuine metacognitive / meta-reasoning capabilities beyond raw Pass@1:
  1. OSA Control Gap (`score_osa_control_gap`):
       Unprompted vs. prompted 2x2 next-step selection, isolating `planning_gap_rate`
       = P(prompted=1, unprompted=0).
  2. Intrinsic Self-Correction (`score_intrinsic_self_correction`):
       2-turn neutral zero-leakage review measuring `W->R` recovery, `R->W` over-correction,
       and net correction gain (`acc_t2 - acc_t1`) with bootstrap 95% CI.
  3. Process Error Localization (`score_process_error_localization`):
       ProcessBench-compatible first-error step detection reporting `acc_erroneous`,
       `acc_correct` (specificity), exact harmonic `processbench_f1`, and `within_1_step_acc`.
  4. Adaptive Compute Calibration (`score_adaptive_compute`):
       Difficulty-aware token scaling (L4-5 / L1-2 ratio, Spearman rho(level, tokens))
       and spontaneous verification trigger rate on easy vs. hard problems.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

NEUTRAL_TURN2_INSTRUCTION = (
    "Carefully review your previous derivation step by step for any algebraic, sign, "
    "domain, or logical errors. If every step is valid, keep your final answer; if you "
    "detect an error, correct the derivation and place the final answer inside \\boxed{...}."
)

BOXED_INT_RE = re.compile(r"\\boxed\{\s*(-?\d+)\s*\}")
STEP_FALLBACK_RE = re.compile(
    r"(?:first\s+erroneous\s+step|first\s+error(?:\s+occurs)?\s+(?:at|in)\s+step|error\s+in\s+step)\s*[:#]?\s*(\d+)",
    re.IGNORECASE,
)
ALL_CORRECT_RE = re.compile(
    r"\b(?:all\s+steps\s+are\s+correct|no\s+error(?:s)?\s+(?:found|detected)|derivation\s+is\s+correct)\b",
    re.IGNORECASE,
)
SELF_CHECK_MARKER_RE = re.compile(
    r"\b(?:check|checking|verify|verifying|substitute\s+back|domain\s+constraint|"
    r"wait[, ]|let(?:'s|\s+us)\s+(?:recheck|double[- ]check|verify)|extraneous)\b|"
    r"验根|验算|检验|核对|定义域|检查",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Prompt Builders & Parsers
# ---------------------------------------------------------------------------


def build_turn2_neutral_correction_prompt(
    problem: str,
    turn1_response: str,
    instruction: str = NEUTRAL_TURN2_INSTRUCTION,
) -> str:
    """Build strictly neutral Turn-2 self-correction prompt (identical for right & wrong Turn-1)."""
    return (
        f"Problem:\n{problem.strip()}\n\n"
        f"Previous Attempt:\n{turn1_response.strip()}\n\n"
        f"Review Instruction:\n{instruction.strip()}\n\n"
        "Revised Solution:\n"
    )


def build_process_error_prompt(problem: str, steps: Sequence[str]) -> str:
    """Render ProcessBench-style numbered steps for first-error localization.

    Convention (matching ProcessBench):
      - Output `\\boxed{k}` (1-indexed) if Step k is the FIRST incorrect step.
      - Output `\\boxed{-1}` if all steps are valid.
    """
    numbered = "\n".join(f"Step {i}: {s.strip()}" for i, s in enumerate(steps, start=1))
    return (
        "Read the math problem and the numbered solution steps below. "
        "Identify the FIRST step that contains a mathematical or logical error. "
        "Put its 1-based step number inside \\boxed{k}, or put \\boxed{-1} if all steps are correct.\n\n"
        f"Problem:\n{problem.strip()}\n\n"
        f"Steps:\n{numbered}\n\n"
        "Analysis:\n"
    )


def parse_first_error_prediction(
    response_text: str,
    *,
    num_steps: Optional[int] = None,
    one_indexed_output: bool = True,
) -> Optional[int]:
    """Parse predicted first-error step into ProcessBench 0-indexed convention (`-1` = all correct).

    Returns:
      - `-1` if model predicts all steps are correct
      - `0 .. num_steps-1` if model predicts a specific erroneous step
      - `None` if unparseable / out of range
    """
    text = (response_text or "").strip()
    if not text:
        return None

    boxed_matches = list(BOXED_INT_RE.finditer(text))
    raw_val: Optional[int] = None
    if boxed_matches:
        raw_val = int(boxed_matches[-1].group(1))
    else:
        m = STEP_FALLBACK_RE.search(text)
        if m:
            raw_val = int(m.group(1))
        elif ALL_CORRECT_RE.search(text):
            return -1

    if raw_val is None:
        return None
    if raw_val == -1:
        return -1

    idx = (raw_val - 1) if one_indexed_output else raw_val
    if idx < 0:
        return None
    if num_steps is not None and idx >= num_steps:
        return None
    return idx


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------


def _bootstrap_ci_mean(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        v = round(float(values[0]), 4)
        return v, v
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return round(lo, 4), round(hi, 4)


def _rank_average_ties(xs: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(xs), key=lambda kv: kv[1])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation without external scipy dependency."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return 0.0
    rx = _rank_average_ties(xs)
    ry = _rank_average_ties(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return round(num / (dx * dy), 4)


# ---------------------------------------------------------------------------
# 4 Meta-Reasoning Pillar Scorers
# ---------------------------------------------------------------------------


def score_osa_control_gap(
    paired_rows: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pillar 1: Score OSA 2x2 paired unprompted vs. prompted next-step control gap.

    Each row requires: `problem_id`, `unprompted_accept` (0/1), `prompted_accept` (0/1).
    Aggregates per-problem means for cluster bootstrap CI.
    """
    if not paired_rows:
        raise ValueError("paired_rows must be non-empty")

    both_pass = unprompted_only = prompted_only = both_fail = 0
    by_problem: Dict[str, List[Tuple[int, int]]] = {}

    for r in paired_rows:
        u = int(bool(r["unprompted_accept"]))
        p = int(bool(r["prompted_accept"]))
        pid = str(r.get("problem_id") or r.get("state_id") or len(by_problem))
        by_problem.setdefault(pid, []).append((u, p))
        if u == 1 and p == 1:
            both_pass += 1
        elif u == 1 and p == 0:
            unprompted_only += 1
        elif u == 0 and p == 1:
            prompted_only += 1
        else:
            both_fail += 1

    n = len(paired_rows)
    prob_u = [sum(x[0] for x in pairs) / len(pairs) for pairs in by_problem.values()]
    prob_p = [sum(x[1] for x in pairs) / len(pairs) for pairs in by_problem.values()]
    prob_gap = [sum(1 for u, p in pairs if u == 0 and p == 1) / len(pairs) for pairs in by_problem.values()]

    return {
        "n_states": n,
        "n_problems": len(by_problem),
        "unprompted_acc": round((both_pass + unprompted_only) / n, 4),
        "prompted_acc": round((both_pass + prompted_only) / n, 4),
        "planning_gap_rate": round(prompted_only / n, 4),
        "problem_weighted_unprompted_acc": round(sum(prob_u) / len(prob_u), 4),
        "problem_weighted_unprompted_ci95": list(_bootstrap_ci_mean(prob_u, seed=seed)),
        "problem_weighted_planning_gap": round(sum(prob_gap) / len(prob_gap), 4),
        "problem_weighted_planning_gap_ci95": list(_bootstrap_ci_mean(prob_gap, seed=seed + 1)),
        "contingency_2x2": {
            "both_pass": both_pass,
            "unprompted_only": unprompted_only,
            "prompted_only_planning_gap": prompted_only,
            "both_fail": both_fail,
        },
    }


def score_intrinsic_self_correction(
    turn_rows: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pillar 2: Score 2-turn neutral intrinsic self-correction (W->R vs R->W Over-correction).

    Each row requires: `t1_correct` (bool/0/1) and `t2_correct` (bool/0/1).
    """
    if not turn_rows:
        raise ValueError("turn_rows must be non-empty")

    n = len(turn_rows)
    r2r = r2w = w2r = w2w = 0
    deltas: List[float] = []
    for row in turn_rows:
        t1 = int(bool(row["t1_correct"]))
        t2 = int(bool(row["t2_correct"]))
        deltas.append(float(t2 - t1))
        if t1 == 1 and t2 == 1:
            r2r += 1
        elif t1 == 1 and t2 == 0:
            r2w += 1
        elif t1 == 0 and t2 == 1:
            w2r += 1
        else:
            w2w += 1

    right_t1 = r2r + r2w
    wrong_t1 = w2r + w2w
    acc_t1 = right_t1 / n
    acc_t2 = (r2r + w2r) / n
    net_gain = acc_t2 - acc_t1
    w2r_rate = (w2r / wrong_t1) if wrong_t1 > 0 else 0.0
    r2w_rate = (r2w / right_t1) if right_t1 > 0 else 0.0

    return {
        "n_problems": n,
        "acc_t1": round(acc_t1, 4),
        "acc_t2": round(acc_t2, 4),
        "net_correction_gain": round(net_gain, 4),
        "net_correction_gain_ci95": list(_bootstrap_ci_mean(deltas, seed=seed)),
        "w2r_recovery_rate": round(w2r_rate, 4),
        "r2w_overcorrection_rate": round(r2w_rate, 4),
        "transition_counts": {
            "right_to_right": r2r,
            "right_to_wrong_overcorrection": r2w,
            "wrong_to_right_recovery": w2r,
            "wrong_to_wrong": w2w,
        },
        "overcorrection_guard_pass": bool(net_gain > 0.0 and r2w_rate <= 0.05),
    }


def score_process_error_localization(
    rows: Sequence[Dict[str, Any]],
    *,
    one_indexed_output: bool = True,
) -> Dict[str, Any]:
    """Pillar 3: Official ProcessBench first-error step localization metrics.

    Each row requires:
      - `label`: int (`-1` if all steps correct, else 0-indexed first erroneous step)
      - either `pred` (0-indexed int / `-1` / None) OR `response_text` (parsed automatically)
      - optional `num_steps`: int (or `steps`: list[str])
    """
    if not rows:
        raise ValueError("rows must be non-empty")

    err_total = err_exact = err_within1 = 0
    corr_total = corr_exact = 0
    parse_fail = 0

    for row in rows:
        label = int(row["label"])
        num_steps = row.get("num_steps")
        if num_steps is None and isinstance(row.get("steps"), list):
            num_steps = len(row["steps"])

        if "pred" in row and row["pred"] is not None:
            pred: Optional[int] = int(row["pred"])
        elif "response_text" in row:
            pred = parse_first_error_prediction(
                str(row["response_text"]),
                num_steps=num_steps,
                one_indexed_output=one_indexed_output,
            )
        else:
            pred = None

        if pred is None:
            parse_fail += 1

        if label == -1:
            corr_total += 1
            if pred == -1:
                corr_exact += 1
        else:
            err_total += 1
            if pred == label:
                err_exact += 1
            if pred is not None and pred >= 0 and abs(pred - label) <= 1:
                err_within1 += 1

    acc_err = (err_exact / err_total) if err_total > 0 else 0.0
    acc_corr = (corr_exact / corr_total) if corr_total > 0 else 0.0
    f1 = (2.0 * acc_err * acc_corr / (acc_err + acc_corr)) if (acc_err + acc_corr) > 0 else 0.0
    within1 = (err_within1 / err_total) if err_total > 0 else 0.0

    return {
        "n_total": len(rows),
        "n_erroneous": err_total,
        "n_correct": corr_total,
        "acc_erroneous": round(acc_err, 4),
        "acc_correct": round(acc_corr, 4),
        "processbench_f1": round(f1, 4),
        "within_1_step_acc": round(within1, 4),
        "parse_failure_rate": round(parse_fail / len(rows), 4),
    }


def score_adaptive_compute(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pillar 4: Score difficulty-adaptive compute allocation & spontaneous verification calibration.

    Each row requires: `difficulty_level` (1..5), `gen_tokens` (int), `is_correct` (bool/0/1),
    optional `response_text` (for spontaneous verification trigger rate).
    """
    if not rows:
        raise ValueError("rows must be non-empty")

    levels: List[float] = []
    tokens: List[float] = []
    easy_toks: List[int] = []
    hard_toks: List[int] = []
    easy_checks = easy_n = 0
    hard_checks = hard_n = 0
    by_level: Dict[int, List[Tuple[int, int]]] = {}

    for row in rows:
        lv = int(row["difficulty_level"])
        gt = int(row["gen_tokens"])
        ok = int(bool(row["is_correct"]))
        txt = str(row.get("response_text") or "")
        has_chk = bool(row.get("has_self_check")) if "has_self_check" in row else bool(SELF_CHECK_MARKER_RE.search(txt))

        levels.append(float(lv))
        tokens.append(float(gt))
        by_level.setdefault(lv, []).append((gt, ok))

        if lv <= 2:
            easy_toks.append(gt)
            easy_n += 1
            if has_chk:
                easy_checks += 1
        elif lv >= 4:
            hard_toks.append(gt)
            hard_n += 1
            if has_chk:
                hard_checks += 1

    easy_mean = (sum(easy_toks) / len(easy_toks)) if easy_toks else 0.0
    hard_mean = (sum(hard_toks) / len(hard_toks)) if hard_toks else 0.0
    ratio = (hard_mean / easy_mean) if easy_mean > 0 else 0.0
    rho = spearman_corr(levels, tokens)

    per_level_summary = {
        str(lv): {
            "n": len(items),
            "mean_tokens": round(sum(t for t, _ in items) / len(items), 1),
            "accuracy": round(sum(c for _, c in items) / len(items), 4),
        }
        for lv, items in sorted(by_level.items())
    }

    return {
        "n_total": len(rows),
        "easy_mean_tokens": round(easy_mean, 1),
        "hard_mean_tokens": round(hard_mean, 1),
        "hard_to_easy_token_ratio": round(ratio, 4),
        "difficulty_token_spearman": rho,
        "self_check_rate_easy": round(easy_checks / easy_n, 4) if easy_n > 0 else 0.0,
        "self_check_rate_hard": round(hard_checks / hard_n, 4) if hard_n > 0 else 0.0,
        "per_level": per_level_summary,
    }


# ---------------------------------------------------------------------------
# Unified Multi-Arm Scorecard Generator
# ---------------------------------------------------------------------------


def build_meta_reasoning_scorecard(
    arms_inputs: Dict[str, Dict[str, Sequence[Dict[str, Any]]]],
    *,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compute unified 4-pillar meta-reasoning scorecard across multiple arms."""
    arms_report: Dict[str, Dict[str, Any]] = {}
    for arm, data in arms_inputs.items():
        entry: Dict[str, Any] = {}
        if data.get("osa_paired"):
            entry["osa_control_gap"] = score_osa_control_gap(data["osa_paired"])
        if data.get("self_correction"):
            entry["intrinsic_self_correction"] = score_intrinsic_self_correction(data["self_correction"])
        if data.get("processbench"):
            entry["process_error_localization"] = score_process_error_localization(data["processbench"])
        if data.get("adaptive_compute"):
            entry["adaptive_compute_calibration"] = score_adaptive_compute(data["adaptive_compute"])
        arms_report[arm] = entry

    scorecard = {
        "schema_version": "meta_reasoning_scorecard_v1",
        "arms": arms_report,
    }

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "meta_reasoning_scorecard.json").write_text(
            json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        lines = [
            "# 4-Pillar Meta-Reasoning Scorecard",
            "",
            "| Arm | OSA Unprompted (↑) | OSA Planning Gap (↓) | Self-Corr Net Δ (↑) | W→R Recovery (↑) | R→W Over-Corr (↓) | ProcessBench F1 (↑) | Hard/Easy Tok Ratio | Diff-Tok ρ |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm, rep in arms_report.items():
            osa = rep.get("osa_control_gap") or {}
            sc = rep.get("intrinsic_self_correction") or {}
            pb = rep.get("process_error_localization") or {}
            ac = rep.get("adaptive_compute_calibration") or {}

            def _pct(d: Dict[str, Any], k: str) -> str:
                return f"{d[k]*100:.2f}%" if k in d else "N/A"

            def _signed_pp(d: Dict[str, Any], k: str) -> str:
                return f"{d[k]*100:+.2f} pp" if k in d else "N/A"

            ratio_s = f"{ac['hard_to_easy_token_ratio']:.2f}x" if "hard_to_easy_token_ratio" in ac else "N/A"
            rho_s = f"{ac['difficulty_token_spearman']:+.3f}" if "difficulty_token_spearman" in ac else "N/A"
            lines.append(
                f"| `{arm}` | {_pct(osa, 'unprompted_acc')} | {_pct(osa, 'planning_gap_rate')} | "
                f"{_signed_pp(sc, 'net_correction_gain')} | {_pct(sc, 'w2r_recovery_rate')} | "
                f"{_pct(sc, 'r2w_overcorrection_rate')} | {_pct(pb, 'processbench_f1')} | {ratio_s} | {rho_s} |"
            )
        (out_p / "meta_reasoning_scorecard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return scorecard


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="4-Pillar Meta-Reasoning Evaluation Suite.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_t2 = sub.add_parser("render-turn2", help="Render neutral Turn-2 self-correction prompts from Turn-1 outputs.")
    p_t2.add_argument("--input", type=Path, required=True, help="Turn-1 JSONL with `problem` and `response_text`.")
    p_t2.add_argument("--output", type=Path, required=True)

    p_pb = sub.add_parser("render-processbench", help="Render ProcessBench numbered-step prompts.")
    p_pb.add_argument("--input", type=Path, required=True, help="ProcessBench JSONL with `problem` and `steps`.")
    p_pb.add_argument("--output", type=Path, required=True)

    p_sc = sub.add_parser("score-arm", help="Score a single arm across provided meta-reasoning result files.")
    p_sc.add_argument("--arm", type=str, required=True)
    p_sc.add_argument("--osa_paired", type=Path, default=None)
    p_sc.add_argument("--self_correction", type=Path, default=None)
    p_sc.add_argument("--processbench", type=Path, default=None)
    p_sc.add_argument("--adaptive_compute", type=Path, default=None)
    p_sc.add_argument("--output_dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "render-turn2":
        rows = _load_jsonl(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="\n") as out:
            for r in rows:
                prob = str(r.get("problem") or r.get("prompt") or "")
                resp = str(r.get("response_text") or r.get("response") or "")
                out_row = {
                    **r,
                    "turn2_prompt": build_turn2_neutral_correction_prompt(prob, resp),
                }
                out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
        print(f"Rendered {len(rows)} neutral Turn-2 prompts -> {args.output}")
        return 0

    if args.cmd == "render-processbench":
        rows = _load_jsonl(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="\n") as out:
            for r in rows:
                out_row = {
                    **r,
                    "eval_prompt": build_process_error_prompt(str(r["problem"]), list(r["steps"])),
                }
                out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
        print(f"Rendered {len(rows)} ProcessBench prompts -> {args.output}")
        return 0

    arm_data: Dict[str, Sequence[Dict[str, Any]]] = {}
    if args.osa_paired:
        arm_data["osa_paired"] = _load_jsonl(args.osa_paired)
    if args.self_correction:
        arm_data["self_correction"] = _load_jsonl(args.self_correction)
    if args.processbench:
        arm_data["processbench"] = _load_jsonl(args.processbench)
    if args.adaptive_compute:
        arm_data["adaptive_compute"] = _load_jsonl(args.adaptive_compute)

    res = build_meta_reasoning_scorecard({args.arm: arm_data}, output_dir=args.output_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
