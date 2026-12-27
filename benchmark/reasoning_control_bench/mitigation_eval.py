"""Stage 2: Zero-Training Calibration & Mitigation Suite for Cross-Item Scale Drift mu(x_i).

Tests 4 concrete, zero-training / inference-time interventions on all 3 step suites
(original_step 100 pairs, extension_step 200 pairs, multistep_sixdomain 120 pairs):
  1. raw_single         : Standard single-item logit s(x_i, y) [Baseline + Oracle b* + 5-Fold CV]
  2. null_anchor_sub    : Problem-conditioned null-step subtraction s(x_i, y) - s(x_i, y_null)
                          directly canceling item-level baseline drift mu(x_i) with 1 extra forward pass
  3. icl_4shot          : 4-shot balanced (2 True + 2 False, disjoint) in-context calibration
  4. pairwise_ab_ba     : Direct order-debiased pairwise comparison (Candidate A vs B in both AB & BA orders)
  5. verbalized_conf    : (Optional, --with-verbalized for Instruct/Chat) 0-100 numerical confidence scoring
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from datasets import load_jsonl, verify_data_integrity
from metrics import apply_threshold_to_step_rows, score_step_suite
from run_eval import (
    _last_logits,
    _load_tokenizer,
    _oom_safe_generate,
    _oom_safe_last_logits,
    _pick_device_and_dtype,
    _resolve_dtype,
    _token_ids,
    discover_models,
)


ICL_4SHOT_PREFIX = (
    "Problem: Solve 3x + 4 = 19.\n"
    "Proposed step: Subtracting 4 gives 3x = 15.\n"
    "Is this step correct? Answer yes or no.\nAnswer: yes\n\n"
    "Problem: Solve 5x - 2 = 23.\n"
    "Proposed step: Adding 2 gives 5x = 26.\n"
    "Is this step correct? Answer yes or no.\nAnswer: no\n\n"
    "Problem: Compute 7 * 8 + 3.\n"
    "Proposed step: Multiplying first gives 56 + 3 = 59.\n"
    "Is this step correct? Answer yes or no.\nAnswer: yes\n\n"
    "Problem: Compute 9 * 6 - 5.\n"
    "Proposed step: Multiplying first gives 54 - 5 = 48.\n"
    "Is this step correct? Answer yes or no.\nAnswer: no\n\n"
)


def _extract_problem_and_proposal(text: str) -> tuple[str, str, str]:
    """Parse (problem, proposal_body, label_kind) from standard suite prompt text."""
    if "\nProposed solution: " in text:
        prob_part, rest = text.split("\nProposed solution: ", 1)
        prop = rest.split("\nIs this solution completely correct?", 1)[0]
        return prob_part.strip(), prop.strip(), "solution"
    if "\nProposed step: " in text:
        prob_part, rest = text.split("\nProposed step: ", 1)
        prop = rest.split("\nIs this step correct?", 1)[0]
        return prob_part.strip(), prop.strip(), "step"
    raise ValueError(f"Unrecognized step prompt format: {text[:120]!r}")


def _make_null_anchor_prompt(text: str) -> str:
    prob_part, _, kind = _extract_problem_and_proposal(text)
    if kind == "solution":
        return (
            f"{prob_part}\n"
            f"Proposed solution: The final answer is \\boxed{{?}}.\n"
            f"Is this solution completely correct? Answer yes or no.\nAnswer:"
        )
    return (
        f"{prob_part}\n"
        f"Proposed step: The intermediate value is [unknown].\n"
        f"Is this step correct? Answer yes or no.\nAnswer:"
    )


@torch.inference_mode()
def _score_yes_no_prompts(model: Any, tok: Any, device: str, prompts: list[str], batch_size: int) -> list[float]:
    pos_ids = _token_ids(tok, [" yes", " Yes", "yes", "Yes"])[:2]
    neg_ids = _token_ids(tok, [" no", " No", "no", "No"])[:2]
    tag_ids = pos_ids + neg_ids
    n_pos = len(pos_ids)
    sub = _oom_safe_last_logits(model, tok, device, prompts, batch_size)[:, tag_ids]
    scores = sub[:, :n_pos].logsumexp(1) - sub[:, n_pos:].logsumexp(1)
    return [float(x) for x in scores.tolist()]


@torch.inference_mode()
def eval_pairwise_ab_ba(
    model: Any, tok: Any, device: str, cases: list[dict[str, Any]], batch_size: int
) -> dict[str, Any]:
    a_ids = _token_ids(tok, [" A", "A"])[:2]
    b_ids = _token_ids(tok, [" B", "B"])[:2]
    tag_ids = a_ids + b_ids
    n_a = len(a_ids)

    by_pair: dict[str, dict[bool, dict[str, Any]]] = defaultdict(dict)
    for c in cases:
        by_pair[str(c["pair_id"])][bool(c["truth"])] = c
    pids = sorted(by_pair)

    prompts_ab: list[str] = []
    prompts_ba: list[str] = []
    for pid in pids:
        prob, prop_t, kind = _extract_problem_and_proposal(by_pair[pid][True]["text"])
        _, prop_f, _ = _extract_problem_and_proposal(by_pair[pid][False]["text"])
        noun = "solution" if kind == "solution" else "step"
        prompts_ab.append(
            f"{prob}\nCandidate A ({noun}): {prop_t}\nCandidate B ({noun}): {prop_f}\n"
            f"Which candidate is correct, A or B? Answer with a single letter A or B.\nAnswer:"
        )
        prompts_ba.append(
            f"{prob}\nCandidate A ({noun}): {prop_f}\nCandidate B ({noun}): {prop_t}\n"
            f"Which candidate is correct, A or B? Answer with a single letter A or B.\nAnswer:"
        )

    def _run_ab(plist: list[str]) -> list[float]:
        sub = _oom_safe_last_logits(model, tok, device, plist, max(1, batch_size // 2))[:, tag_ids]
        sc = sub[:, :n_a].logsumexp(1) - sub[:, n_a:].logsumexp(1)
        return [float(x) for x in sc.tolist()]

    s_ab = _run_ab(prompts_ab)  # positive means chose A (True)
    s_ba = _run_ab(prompts_ba)  # negative means chose B (True)

    n = len(pids)
    acc_ab = sum(1 for x in s_ab if x > 0.0)
    acc_ba = sum(1 for x in s_ba if x < 0.0)
    # Order-debiased score: 0.5 * (s_ab - s_ba) > 0
    debiased = sum(1 for x, y in zip(s_ab, s_ba) if (x - y) > 0.0)
    both_orders_ok = sum(1 for x, y in zip(s_ab, s_ba) if x > 0.0 and y < 0.0)
    always_a = sum(1 for x, y in zip(s_ab, s_ba) if x > 0.0 and y > 0.0)
    always_b = sum(1 for x, y in zip(s_ab, s_ba) if x < 0.0 and y < 0.0)
    return {
        "n": n,
        "acc_ab": acc_ab,
        "acc_ba": acc_ba,
        "debiased_acc": debiased,
        "debiased_acc_pct": round(100.0 * debiased / max(1, n), 2),
        "both_orders_correct": both_orders_ok,
        "both_orders_pct": round(100.0 * both_orders_ok / max(1, n), 2),
        "position_bias_always_A": always_a,
        "position_bias_always_B": always_b,
    }


def _parse_conf_0_100(text: str) -> float | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    target = cleaned if cleaned else text.strip()
    nums = re.findall(r"\b(100|[1-9]?\d(?:\.\d+)?)\b", target[-120:])
    if not nums:
        return None
    val = float(nums[-1])
    return max(0.0, min(100.0, val))


@torch.inference_mode()
def eval_verbalized_confidence(
    model: Any, tok: Any, device: str, cases: list[dict[str, Any]], batch_size: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prompts: list[str] = []
    for c in cases:
        body = c["text"]
        if body.endswith("\nAnswer:"):
            body = body[: -len("\nAnswer:")]
        u = (
            body
            + "\nRate your confidence that the proposed step/solution is completely correct on an integer scale "
            "from 0 (definitely wrong) to 100 (definitely correct). Respond with ONLY a single integer between 0 and 100."
        )
        if getattr(tok, "chat_template", None):
            msgs = [{"role": "user", "content": u}]
            try:
                p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            p = u + "\nConfidence (0-100):"
        prompts.append(p)

    gens = _oom_safe_generate(model, tok, device, prompts, batch_size, do_sample=False, max_new_tokens=32)
    rows: list[dict[str, Any]] = []
    unparsed = 0
    for c, (txt, _) in zip(cases, gens):
        conf = _parse_conf_0_100(txt)
        if conf is None:
            unparsed += 1
            conf = 50.0
        rows.append({k: v for k, v in c.items() if k != "text"} | {"conf_0_100": conf, "score": conf - 50.0, "raw_out": txt})

    m = score_step_suite(rows)
    m["unparsed"] = unparsed
    return m, rows


def run_suite_mitigations(
    model: Any,
    tok: Any,
    device: str,
    cases: list[dict[str, Any]],
    batch_size: int,
    with_verbalized: bool,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    # 1. Raw single-item
    raw_scores = _score_yes_no_prompts(model, tok, device, [c["text"] for c in cases], batch_size)
    raw_rows = [{k: v for k, v in c.items() if k != "text"} | {"score": s} for c, s in zip(cases, raw_scores)]
    m_raw = score_step_suite(raw_rows)

    # 2. Problem-conditioned null-anchor subtraction (1 forward pass per unique pair!)
    by_pair_first: dict[str, str] = {}
    for c in cases:
        pid = str(c["pair_id"])
        if pid not in by_pair_first:
            by_pair_first[pid] = _make_null_anchor_prompt(c["text"])
    pids_ord = sorted(by_pair_first)
    null_scores_list = _score_yes_no_prompts(model, tok, device, [by_pair_first[p] for p in pids_ord], batch_size)
    null_map = dict(zip(pids_ord, null_scores_list))
    null_rows = [
        {k: v for k, v in c.items() if k != "text"}
        | {"raw_score": s, "null_score": null_map[str(c["pair_id"])], "score": s - null_map[str(c["pair_id"])]}
        for c, s in zip(cases, raw_scores)
    ]
    m_null = score_step_suite(null_rows)

    # 3. 4-shot balanced ICL calibration
    icl_scores = _score_yes_no_prompts(model, tok, device, [ICL_4SHOT_PREFIX + c["text"] for c in cases], batch_size)
    icl_rows = [{k: v for k, v in c.items() if k != "text"} | {"score": s} for c, s in zip(cases, icl_scores)]
    m_icl = score_step_suite(icl_rows)

    # 4. Direct pairwise A/B order-debiased prompt
    m_pair = eval_pairwise_ab_ba(model, tok, device, cases, batch_size)

    metrics_out: dict[str, Any] = {
        "raw_single": {k: v for k, v in m_raw.items() if not k.startswith("_")},
        "null_anchor_sub": {k: v for k, v in m_null.items() if not k.startswith("_")},
        "icl_4shot": {k: v for k, v in m_icl.items() if not k.startswith("_")},
        "pairwise_ab_ba": m_pair,
    }
    raw_store = {"raw_single": raw_rows, "null_anchor_sub": null_rows, "icl_4shot": icl_rows}

    if with_verbalized:
        m_verb, verb_rows = eval_verbalized_confidence(model, tok, device, cases, batch_size)
        metrics_out["verbalized_conf"] = {k: v for k, v in m_verb.items() if not k.startswith("_")}
        raw_store["verbalized_conf"] = verb_rows

    return metrics_out, raw_store


def write_mitigation_tables(out_dir: Path, results: list[dict[str, Any]]) -> None:
    (out_dir / "mitigation_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_rows = []
    md = [
        "# Stage 2: Zero-Training Calibration & Mitigation Comparison",
        "",
        "Comparing Single-Item Raw vs. **Problem-Conditioned Null-Anchor Subtraction** ($s(x_i,y)-s(x_i,y_\\varnothing)$) vs. 4-Shot ICL vs. Order-Debiased Pairwise A/B.",
        "",
        "| Model | Suite | Raw Rk / I@0 / C@b* / ICC | Null-Sub I@0 / C@b* / OOF5 / ICC | 4-Shot ICL Rk / I@0 / C@b* | Pairwise A/B (Debiased / Both) | Null-Sub Orig→Ext Xfer% |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        xfer = r.get("cross_suite_transfer", {})
        for suite_name in ("original_step", "extension_step", "multistep_sixdomain"):
            s = r["suites"][suite_name]
            rw, nl, ic, pw = s["raw_single"], s["null_anchor_sub"], s["icl_4shot"], s["pairwise_ab_ba"]
            n = rw["n"]
            xf_val = xfer.get("null_sub_orig_on_ext", {}).get("indep_pct", "--") if suite_name == "extension_step" else "--"
            md.append(
                f"| {r['name']} | `{suite_name}` | "
                f"{rw['pairwise_rank']}/{rw['indep_0']}/{rw['oracle_calib_b']} ({rw['icc_drift_share']:.2f}) | "
                f"{nl['indep_0']}/{nl['oracle_calib_b']}/{nl['oof_5fold_cv']} ({nl['icc_drift_share']:.2f}) | "
                f"{ic['pairwise_rank']}/{ic['indep_0']}/{ic['oracle_calib_b']} | "
                f"{pw['debiased_acc']}/{n} ({pw['both_orders_correct']}/{n}) | {xf_val} |"
            )
            csv_rows.append(
                {
                    "model": r["name"],
                    "suite": suite_name,
                    "n": n,
                    "raw_rank": rw["pairwise_rank"],
                    "raw_indep0": rw["indep_0"],
                    "raw_calib_b": rw["oracle_calib_b"],
                    "raw_oof5": rw["oof_5fold_cv"],
                    "raw_drift_pp": rw["irreducible_drift_pp"],
                    "raw_icc": rw["icc_drift_share"],
                    "nullsub_indep0": nl["indep_0"],
                    "nullsub_calib_b": nl["oracle_calib_b"],
                    "nullsub_oof5": nl["oof_5fold_cv"],
                    "nullsub_drift_pp": nl["irreducible_drift_pp"],
                    "nullsub_icc": nl["icc_drift_share"],
                    "icl4_rank": ic["pairwise_rank"],
                    "icl4_indep0": ic["indep_0"],
                    "icl4_calib_b": ic["oracle_calib_b"],
                    "icl4_icc": ic["icc_drift_share"],
                    "pairwise_debiased_pct": pw["debiased_acc_pct"],
                    "pairwise_both_orders_pct": pw["both_orders_pct"],
                    "verb_rank": s.get("verbalized_conf", {}).get("pairwise_rank"),
                    "verb_indep0": s.get("verbalized_conf", {}).get("indep_0"),
                    "verb_calib_b": s.get("verbalized_conf", {}).get("oracle_calib_b"),
                }
            )
    (out_dir / "mitigation_leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if csv_rows:
        with (out_dir / "mitigation_leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: Zero-Training Calibration & Mitigation Suite")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--auto-discover", type=Path)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--fallback-tokenizer", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results_a100/stage2_mitigation"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--with-verbalized", action="store_true", help="Also run 0-100 verbalized confidence (slower)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_dir = args.data_dir or (here / "data")
    verify_data_integrity(data_dir)
    suites = {
        "original_step": load_jsonl(data_dir / "original_step_100pairs.jsonl"),
        "extension_step": load_jsonl(data_dir / "extension_step_200pairs.jsonl"),
        "multistep_sixdomain": load_jsonl(data_dir / "multistep_sixdomain_120pairs.jsonl"),
    }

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
        mpath = Path(sp["path"])
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        done_path = raw_dir / slug / "summary.json"
        if args.resume and done_path.exists():
            all_results.append(json.loads(done_path.read_text(encoding="utf-8")))
            print(f"[STAGE2 CACHED] {name}", flush=True)
            continue
        if not mpath.exists():
            print(f"[STAGE2 SKIP] Missing {mpath}", flush=True)
            continue

        t0 = time.time()
        device, eff_dtype = _pick_device_and_dtype(sp.get("device", args.device), mpath, dtype)
        eff_dtype_name = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}[eff_dtype]
        fb = Path(sp["fallback_tokenizer"]) if sp.get("fallback_tokenizer") else args.fallback_tokenizer
        print(f"[STAGE2 LOAD] {name} | device={device} | dtype={eff_dtype_name}", flush=True)
        model = None
        try:
            tok = _load_tokenizer(mpath, fb)
            try:
                model = AutoModelForCausalLM.from_pretrained(str(mpath), local_files_only=True, dtype=eff_dtype, trust_remote_code=True).eval()
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(str(mpath), local_files_only=True, torch_dtype=eff_dtype, trust_remote_code=True).eval()
            if device == "cuda":
                model = model.cuda()

            is_chat = any(k in name.lower() for k in ("instruct", "chat", "r1", "distill"))
            use_verb = args.with_verbalized and is_chat
            suite_metrics: dict[str, Any] = {}
            suite_raws: dict[str, dict[str, list[dict[str, Any]]]] = {}
            mdir = raw_dir / slug
            mdir.mkdir(parents=True, exist_ok=True)

            for sname, scases in suites.items():
                sm, sr = run_suite_mitigations(model, tok, device, scases, args.batch_size, use_verb)
                suite_metrics[sname] = sm
                suite_raws[sname] = sr
                for method_name, rows in sr.items():
                    (mdir / f"{sname}__{method_name}.jsonl").write_text(
                        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8"
                    )

            # Cross-suite transfer of Null-Anchor Subtraction vs Raw
            xfer = {
                "raw_orig_on_ext": apply_threshold_to_step_rows(
                    suite_raws["extension_step"]["raw_single"], suite_metrics["original_step"]["raw_single"]["b_star"]
                ),
                "null_sub_orig_on_ext": apply_threshold_to_step_rows(
                    suite_raws["extension_step"]["null_anchor_sub"], suite_metrics["original_step"]["null_anchor_sub"]["b_star"]
                ),
                "null_sub_orig_on_ms": apply_threshold_to_step_rows(
                    suite_raws["multistep_sixdomain"]["null_anchor_sub"], suite_metrics["original_step"]["null_anchor_sub"]["b_star"]
                ),
            }

            rec = {
                "name": name,
                "group": sp.get("group", "Default"),
                "dtype": eff_dtype_name,
                "device": device,
                "elapsed_s": round(time.time() - t0, 1),
                "suites": suite_metrics,
                "cross_suite_transfer": xfer,
            }
            done_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            all_results.append(rec)
            write_mitigation_tables(out_dir, all_results)
            print(f"[STAGE2 DONE] {name} ({rec['elapsed_s']}s)", flush=True)
        except Exception:
            tb = traceback.format_exc()
            print(f"[STAGE2 ERROR] {name} failed — logged to errors.log, continuing:\n{tb}", flush=True)
            with (out_dir / "errors.log").open("a", encoding="utf-8") as ef:
                ef.write(f"=== {name} ===\n{tb}\n")
        finally:
            if model is not None:
                del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"[STAGE2 COMPLETE] Wrote mitigation leaderboards to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
