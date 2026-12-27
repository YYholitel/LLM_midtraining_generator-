"""Stage 5: Live End-to-End Downstream Test-Time Compute Allocation on 120 Six-Domain Problems.

Closes the loop end-to-end on ANY model (Llama-3.1, DeepSeek-R1-Distill, Mistral, Qwen-Instruct):
  1. Generates N=8 stochastic solutions (T=0.7, top_p=0.95) for all 120 competition problems
     in multistep_sixdomain_120pairs.jsonl (6 domains x 20 problems, exact rational/integer gold answers).
  2. Grades every rollout deterministically via exact Fraction equivalence on \\boxed{...} (zero SymPy/LLM judge).
  3. Scores every rollout with the model's own scalar yes/no verifier logit s(x_i, y_{i,k}).
  4. Runs 512-permutation Equal-Budget Allocation Replay (50% extra budget: 4 initial -> +2 avg):
     Initial-4 vs. Uniform vs. Random vs. Abs-Verifier (cross-item scalar) vs. Within-Problem Margin
     vs. Adaptive vs. Full-8, PLUS 6-Domain LOFO vs. 5-Fold In-Domain Retry Transfer!
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import re
import time
import traceback
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from datasets import load_jsonl, verify_data_integrity
from mitigation_eval import _extract_problem_and_proposal, _score_yes_no_prompts
from run_eval import (
    _is_reasoning_model,
    _load_tokenizer,
    _oom_safe_generate,
    _pick_device_and_dtype,
    _resolve_dtype,
    discover_models,
)


def extract_last_boxed(text: str) -> str | None:
    """Extract content of the last \\boxed{...} handling nested braces cleanly."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def normalize_rational(ans: str | None) -> str | None:
    """Normalize integer or LaTeX/plain fraction to canonical Fraction string for exact grading."""
    if not ans:
        return None
    s = ans.strip().replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    # Convert \frac{a}{b} or \dfrac{a}{b} -> a/b
    m_frac = re.fullmatch(r"(-?)\\d?frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m_frac:
        sign, num, den = m_frac.groups()
        s = f"{sign}{num}/{den}"
    try:
        frac = Fraction(s)
        return f"{frac.numerator}/{frac.denominator}" if frac.denominator != 1 else str(frac.numerator)
    except (ValueError, ZeroDivisionError):
        return s


def exact_grade(pred_text: str, gold_answer: str) -> tuple[bool, str | None]:
    raw_box = extract_last_boxed(pred_text)
    pred_norm = normalize_rational(raw_box)
    gold_norm = normalize_rational(gold_answer)
    return (pred_norm is not None and pred_norm == gold_norm), pred_norm


def _majority_vote(answers: list[str | None]) -> str | None:
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    return counts.most_common(1)[0][0]


def _within_problem_margin(answers: list[str | None]) -> float:
    """Higher margin => more consensus (less need for extra samples)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return 0.0
    mc = Counter(valid).most_common(2)
    top1 = mc[0][1]
    top2 = mc[1][1] if len(mc) > 1 else 0
    return (top1 - top2) / len(answers)


def run_equal_budget_replay(
    pools: list[dict[str, Any]],
    n_perms: int = 512,
    seed: int = 1225,
) -> dict[str, Any]:
    """512-permutation equal-budget replay (initial=4, pool=8, +50% extra budget = +2N total samples)."""
    rng = random.Random(seed)
    n_q = len(pools)
    extra_budget = 2 * n_q  # 50% extra samples over 4*N (matches fixed-6 budget)

    policy_names = ("initial4", "uniform", "random", "abs_verifier", "margin", "adaptive", "full8")
    totals = {p: 0.0 for p in policy_names}
    per_perm_diff_adapt_unif: list[float] = []
    per_perm_diff_margin_abs: list[float] = []

    for _ in range(n_perms):
        init_sets = []
        rem_sets = []
        for q in pools:
            order = list(range(len(q["samples"])))
            rng.shuffle(order)
            init_sets.append([q["samples"][j] for j in order[:4]])
            rem_sets.append([q["samples"][j] for j in order[4:8]])

        # Initial-4 and Full-8 and Uniform (4+2=6)
        acc_init = sum(1 for q, s4 in zip(pools, init_sets) if _majority_vote([x["norm_ans"] for x in s4]) == q["gold_norm"])
        acc_unif = sum(
            1
            for q, s4, r4 in zip(pools, init_sets, rem_sets)
            if _majority_vote([x["norm_ans"] for x in (s4 + r4[:2])]) == q["gold_norm"]
        )
        acc_full = sum(
            1
            for q, s4, r4 in zip(pools, init_sets, rem_sets)
            if _majority_vote([x["norm_ans"] for x in (s4 + r4)]) == q["gold_norm"]
        )

        # Helper: allocate +4 samples to top (n_q // 2) ranked problems (total extra = 2 * n_q == exact Uniform budget!)
        k_half = n_q // 2

        def _eval_top_half(priority_scores: list[float]) -> float:
            # Higher priority_score gets +4 extra samples
            ranked = sorted(range(n_q), key=lambda i: (priority_scores[i], rng.random()), reverse=True)
            chosen = set(ranked[:k_half])
            ok = 0
            for i in range(n_q):
                used = init_sets[i] + (rem_sets[i] if i in chosen else [])
                if _majority_vote([x["norm_ans"] for x in used]) == pools[i]["gold_norm"]:
                    ok += 1
            return ok / n_q

        # Random priority
        p_rand = [rng.random() for _ in range(n_q)]
        # Abs-Verifier priority: allocate extra compute to lowest mean scalar verifier score (cross-item!)
        p_abs_v = [-sum(x["verifier_score"] for x in init_sets[i]) / 4.0 for i in range(n_q)]
        # Within-problem margin priority: allocate extra compute to lowest consensus margin (item-invariant!)
        p_margin = [-_within_problem_margin([x["norm_ans"] for x in init_sets[i]]) for i in range(n_q)]

        # Adaptive: split budget smoothly (+4 to unanimous-disagree/0-margin, +2 to 3-1 splits, 0 to 4-0)
        margins = [_within_problem_margin([x["norm_ans"] for x in init_sets[i]]) for i in range(n_q)]
        extra_alloc = [0] * n_q
        rem_b = extra_budget
        # Pass 1: give +2 to lowest-margin items; Pass 2: give another +2 to still-lowest-margin items
        for _pass in range(2):
            for i in sorted(range(n_q), key=lambda idx: (margins[idx], rng.random())):
                if rem_b >= 2 and extra_alloc[i] <= 2:
                    if margins[i] < 1.0 or _pass == 1:
                        extra_alloc[i] += 2
                        rem_b -= 2
                if rem_b < 2:
                    break
        acc_adapt = sum(
            1
            for i in range(n_q)
            if _majority_vote([x["norm_ans"] for x in (init_sets[i] + rem_sets[i][: extra_alloc[i]])]) == pools[i]["gold_norm"]
        ) / n_q

        acc_rand = _eval_top_half(p_rand)
        acc_abs = _eval_top_half(p_abs_v)
        acc_marg = _eval_top_half(p_margin)

        totals["initial4"] += acc_init / n_q
        totals["uniform"] += acc_unif / n_q
        totals["random"] += acc_rand
        totals["abs_verifier"] += acc_abs
        totals["margin"] += acc_marg
        totals["adaptive"] += acc_adapt
        totals["full8"] += acc_full / n_q
        per_perm_diff_adapt_unif.append(100.0 * (acc_adapt - acc_unif / n_q))
        per_perm_diff_margin_abs.append(100.0 * (acc_marg - acc_abs))

    avg = {k: round(100.0 * v / n_perms, 2) for k, v in totals.items()}
    return {
        "n_problems": n_q,
        "n_perms": n_perms,
        "accuracy_pct": avg,
        "adaptive_minus_uniform_pp": round(sum(per_perm_diff_adapt_unif) / n_perms, 2),
        "margin_minus_abs_verifier_pp": round(sum(per_perm_diff_margin_abs) / n_perms, 2),
    }


def run_lofo_retry_transfer(pools: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare single-attempt retry under 5-fold in-domain CV vs. 6-domain LOFO (unseen domain) transfer."""
    # Take sample 0 as initial attempt, sample 1 as retry attempt
    items = []
    for idx, q in enumerate(pools):
        s0, s1 = q["samples"][0], q["samples"][1]
        items.append(
            {
                "idx": idx,
                "domain": q["domain"],
                "c0": bool(s0["correct"]),
                "c1": bool(s1["correct"]),
                "v0": float(s0["verifier_score"]),
                "no_box0": s0["norm_ans"] is None,
                "len0": int(s0["gen_tokens"]),
            }
        )

    def _eval_split(folds: list[list[dict[str, Any]]]) -> dict[str, Any]:
        # Policy 1: learned scalar verifier threshold (pick threshold maximizing net fix-harm on train)
        # Policy 2: parameter-free no_box retry
        pol_tot = {k: {"retries": 0, "fix": 0, "harm": 0, "net": 0} for k in ("abs_verifier_thresh", "no_box")}
        for f_i, val in enumerate(folds):
            val_ids = {x["idx"] for x in val}
            trn = [x for x in items if x["idx"] not in val_ids]
            cands = sorted({x["v0"] for x in trn})
            best_th, best_net = -1e9, -10**9
            for th in [cands[0] - 1.0] + cands:
                net = sum((1 if (not x["c0"] and x["c1"]) else (-1 if (x["c0"] and not x["c1"]) else 0)) for x in trn if x["v0"] <= th)
                if net > best_net:
                    best_net, best_th = net, th
            for x in val:
                if x["v0"] <= best_th:
                    pol_tot["abs_verifier_thresh"]["retries"] += 1
                    pol_tot["abs_verifier_thresh"]["fix"] += int((not x["c0"]) and x["c1"])
                    pol_tot["abs_verifier_thresh"]["harm"] += int(x["c0"] and (not x["c1"]))
                if x["no_box0"]:
                    pol_tot["no_box"]["retries"] += 1
                    pol_tot["no_box"]["fix"] += int((not x["c0"]) and x["c1"])
                    pol_tot["no_box"]["harm"] += int(x["c0"] and (not x["c1"]))
        for k in pol_tot:
            pol_tot[k]["net"] = pol_tot[k]["fix"] - pol_tot[k]["harm"]
        return pol_tot

    # 5-fold random in-domain split
    rng = random.Random(42)
    perm = items.copy()
    rng.shuffle(perm)
    fs = max(1, len(perm) // 5)
    hash_folds = [perm[i * fs : (len(perm) if i == 4 else (i + 1) * fs)] for i in range(5)]

    # 6-domain LOFO unseen-domain split
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in items:
        by_dom[x["domain"]].append(x)
    lofo_folds = [by_dom[d] for d in sorted(by_dom)]

    return {
        "initial_pass1_pct": round(100.0 * sum(x["c0"] for x in items) / max(1, len(items)), 2),
        "in_domain_5fold": _eval_split(hash_folds),
        "unseen_domain_lofo": _eval_split(lofo_folds),
    }


def write_live_tables(out_dir: Path, results: list[dict[str, Any]]) -> None:
    (out_dir / "live_allocation_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = [
        "# Stage 5: Live End-to-End Allocation & 6-Domain LOFO Retry (120 Six-Domain Problems x 8 Rollouts)",
        "",
        "| Model | Pass@1 | Init-4 | Uniform | Abs-Verifier | Margin (Within-Prob) | Adaptive | Full-8 | Adapt-Unif | Margin-AbsV | LOFO AbsV Net | LOFO NoBox Net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows = []
    for r in results:
        eq = r["equal_budget_50pct"]
        acc = eq["accuracy_pct"]
        lf = r["lofo_retry"]
        md.append(
            f"| {r['name']} | {lf['initial_pass1_pct']:.1f}% | {acc['initial4']:.1f}% | {acc['uniform']:.1f}% | "
            f"{acc['abs_verifier']:.1f}% | {acc['margin']:.1f}% | {acc['adaptive']:.1f}% | {acc['full8']:.1f}% | "
            f"{eq['adaptive_minus_uniform_pp']:+.2f}pp | {eq['margin_minus_abs_verifier_pp']:+.2f}pp | "
            f"{lf['unseen_domain_lofo']['abs_verifier_thresh']['net']:+d} | {lf['unseen_domain_lofo']['no_box']['net']:+d} |"
        )
        csv_rows.append(
            {
                "model": r["name"],
                "pass1_pct": lf["initial_pass1_pct"],
                **{f"acc_{k}": v for k, v in acc.items()},
                "adapt_minus_unif_pp": eq["adaptive_minus_uniform_pp"],
                "margin_minus_absv_pp": eq["margin_minus_abs_verifier_pp"],
                "indom_absv_net": lf["in_domain_5fold"]["abs_verifier_thresh"]["net"],
                "lofo_absv_net": lf["unseen_domain_lofo"]["abs_verifier_thresh"]["net"],
                "lofo_nobox_net": lf["unseen_domain_lofo"]["no_box"]["net"],
            }
        )
    (out_dir / "live_allocation_leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if csv_rows:
        with (out_dir / "live_allocation_leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 5: Live End-to-End Allocation on 120 Six-Domain Problems")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--auto-discover", type=Path)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--fallback-tokenizer", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results_a100/stage5_live_allocation"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--chat-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_dir = args.data_dir or (here / "data")
    verify_data_integrity(data_dir)
    ms_rows = [r for r in load_jsonl(data_dir / "multistep_sixdomain_120pairs.jsonl") if r["truth"] is True]
    problems = []
    for r in ms_rows:
        prob_str, _, _ = _extract_problem_and_proposal(r["text"])
        problems.append(
            {
                "pair_id": r["pair_id"],
                "domain": r["family"],
                "problem": prob_str,
                "gold_answer": r["gold_answer"],
                "gold_norm": normalize_rational(r["gold_answer"]),
            }
        )

    specs: list[dict[str, Any]] = []
    if args.config:
        specs.extend(json.loads(args.config.read_text(encoding="utf-8")))
    if args.auto_discover:
        specs.extend(discover_models(args.auto_discover))
    for item in args.model:
        name, path = item.split("=", 1)
        specs.append({"name": name, "group": "Custom", "path": path})

    out_dir = args.out_dir
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dtype = _resolve_dtype(args.dtype)

    all_results: list[dict[str, Any]] = []
    for sp in specs:
        name = sp["name"]
        if args.chat_only and not any(k in name.lower() for k in ("instruct", "chat", "r1", "distill")) and "chat_cot" not in sp.get("protocols", []):
            continue
        mpath = Path(sp["path"])
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        mdir = raw_dir / slug
        done_path = mdir / "summary.json"
        if args.resume and done_path.exists():
            all_results.append(json.loads(done_path.read_text(encoding="utf-8")))
            print(f"[STAGE5 CACHED] {name}", flush=True)
            continue
        if not mpath.exists():
            print(f"[STAGE5 SKIP] Missing {mpath}", flush=True)
            continue

        t0 = time.time()
        device, eff_dtype = _pick_device_and_dtype(sp.get("device", args.device), mpath, dtype)
        eff_dtype_name = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}[eff_dtype]
        eff_max_tok = max(args.max_new_tokens, 1536) if _is_reasoning_model(name) else args.max_new_tokens
        fb = Path(sp["fallback_tokenizer"]) if sp.get("fallback_tokenizer") else args.fallback_tokenizer
        print(f"[STAGE5 LOAD] {name} | device={device} | dtype={eff_dtype_name} | N={args.n_samples} | max_tok={eff_max_tok}", flush=True)
        model = None
        try:
            tok = _load_tokenizer(mpath, fb)
            try:
                model = AutoModelForCausalLM.from_pretrained(str(mpath), local_files_only=True, dtype=eff_dtype, trust_remote_code=True).eval()
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(str(mpath), local_files_only=True, torch_dtype=eff_dtype, trust_remote_code=True).eval()
            if device == "cuda":
                model = model.cuda()

            mdir.mkdir(parents=True, exist_ok=True)
            pools_path = mdir / "rollout_pools.jsonl"
            if args.resume and pools_path.exists():
                pools = load_jsonl(pools_path)
            else:
                torch.manual_seed(2026)
                if device == "cuda":
                    torch.cuda.manual_seed_all(2026)
                gen_prompts = []
                for p in problems:
                    u = f"{p['problem']}\nSolve step by step and put your final exact answer inside \\boxed{{}}."
                    if getattr(tok, "chat_template", None):
                        try:
                            pr = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        except TypeError:
                            pr = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
                    else:
                        pr = u + "\nSolution:"
                    for _ in range(args.n_samples):
                        gen_prompts.append(pr)

                gens = _oom_safe_generate(
                    model,
                    tok,
                    device,
                    gen_prompts,
                    args.batch_size,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    max_new_tokens=eff_max_tok,
                )

                ver_prompts = []
                for p_i, p in enumerate(problems):
                    for s_i in range(args.n_samples):
                        sol_txt, _ = gens[p_i * args.n_samples + s_i]
                        ver_prompts.append(
                            f"{p['problem']}\nProposed solution: {sol_txt}\nIs this solution completely correct? Answer yes or no.\nAnswer:"
                        )
                ver_scores = _score_yes_no_prompts(model, tok, device, ver_prompts, max(4, args.batch_size // 4))

                pools = []
                for p_i, p in enumerate(problems):
                    samps = []
                    for s_i in range(args.n_samples):
                        idx = p_i * args.n_samples + s_i
                        sol_txt, n_tok = gens[idx]
                        ok, norm_a = exact_grade(sol_txt, p["gold_answer"])
                        samps.append(
                            {
                                "sample_idx": s_i,
                                "correct": ok,
                                "norm_ans": norm_a,
                                "gen_tokens": n_tok,
                                "verifier_score": round(ver_scores[idx], 4),
                                "text": sol_txt,
                            }
                        )
                    pools.append({**p, "samples": samps})
                pools_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in pools), encoding="utf-8")

            eq_res = run_equal_budget_replay(pools, n_perms=512, seed=1225)
            lofo_res = run_lofo_retry_transfer(pools)
            rec = {
                "name": name,
                "group": sp.get("group", "Default"),
                "dtype": eff_dtype_name,
                "max_new_tokens": eff_max_tok,
                "elapsed_s": round(time.time() - t0, 1),
                "equal_budget_50pct": eq_res,
                "lofo_retry": lofo_res,
            }
            done_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            all_results.append(rec)
            write_live_tables(out_dir, all_results)
            print(f"[STAGE5 DONE] {name} ({rec['elapsed_s']}s)", flush=True)
        except Exception:
            tb = traceback.format_exc()
            print(f"[STAGE5 ERROR] {name} failed — logged to errors.log, continuing:\n{tb}", flush=True)
            with (out_dir / "errors.log").open("a", encoding="utf-8") as ef:
                ef.write(f"=== {name} ===\n{tb}\n")
        finally:
            if model is not None:
                del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"[STAGE5 COMPLETE] Wrote live allocation leaderboards to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
