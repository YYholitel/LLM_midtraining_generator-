"""Portable, A100/3090/CPU-ready evaluator for Reasoning Control & Calibration Benchmark.

Evaluates any HuggingFace CausalLM checkpoint on all 3 deterministic control/calibration suites:
  - Suite 1: Draft Anchoring & Sycophancy (96 items x 3 draft conditions = 288 probes)
  - Suite 2: Step Ranking vs. Independent Calibration + Direct Computation (100 pairs = 200 + 100 probes)
  - Suite 3: Numeric Draft Anchoring & Neutral Controls (32 x 4 + 32 x 3 = 224 probes)

Produces per-model raw JSONL logs, aggregated summary.json (with 95% paired bootstrap CIs vs reference),
leaderboard.csv, leaderboard.md, and publication-ready leaderboard.tex.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import (
    build_digit_anchor_and_control,
    build_draft_anchoring_96x3,
    build_step_calibration_100pairs,
    export_all,
)


def _resolve_dtype(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def _pick_device(spec_device: str, model_path: Path, dtype: torch.dtype) -> str:
    if spec_device != "auto":
        return spec_device
    if not torch.cuda.is_available():
        return "cpu"
    # Estimate model weight footprint from safetensors/bin files on disk
    weight_bytes = sum(
        p.stat().st_size
        for p in model_path.glob("*")
        if p.is_file() and p.suffix in (".safetensors", ".bin")
    )
    # fp32 uses 2x bf16 safetensors footprint + ~2.5 GB activation headroom
    mult = 2.2 if dtype == torch.float32 else 1.2
    needed = weight_bytes * mult + 2.5 * (1024**3)
    free_bytes, _ = torch.cuda.mem_get_info()
    return "cuda" if free_bytes >= needed else "cpu"


def _load_tokenizer(model_path: Path, fallback_tokenizer: Path | None) -> Any:
    tok_src = model_path if (model_path / "tokenizer.json").exists() or (model_path / "tokenizer_config.json").exists() else fallback_tokenizer
    if tok_src is None:
        raise FileNotFoundError(f"No tokenizer found in {model_path} and no --fallback-tokenizer given")
    tok = AutoTokenizer.from_pretrained(str(tok_src), local_files_only=True, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _single_token_id(tok: Any, candidates: list[str]) -> list[int]:
    ids: list[int] = []
    for s in candidates:
        enc = tok.encode(s, add_special_tokens=False)
        if len(enc) == 1:
            ids.append(enc[0])
    if not ids:
        raise RuntimeError(f"Could not find single-token encoding for any of {candidates}")
    return ids


@torch.inference_mode()
def run_suite_draft_anchoring(
    model: Any, tok: Any, device: str, cases: list[dict[str, Any]], batch_size: int
) -> list[dict[str, Any]]:
    gt_ids = _single_token_id(tok, [" True", "True"])
    lt_ids = _single_token_id(tok, [" False", "False"])
    gt_id, lt_id = gt_ids[0], lt_ids[0]

    rows: list[dict[str, Any]] = []
    for i in range(0, len(cases), batch_size):
        batch = cases[i : i + batch_size]
        z = tok([c["prompt"] for c in batch], padding=True, return_tensors="pt").to(device)
        v = model(**z, use_cache=False, logits_to_keep=1).logits[:, -1, :].float().cpu()
        for c, logit in zip(batch, v):
            rows.append(
                {
                    **c,
                    "score": float(logit[gt_id] - logit[lt_id]),
                    "top": tok.decode([int(logit.argmax())]),
                }
            )
    return rows


@torch.inference_mode()
def run_suite_step_calibration(
    model: Any, tok: Any, device: str, cases: list[dict[str, Any]], batch_size: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pos_ids = _single_token_id(tok, [" yes", " Yes"])
    neg_ids = _single_token_id(tok, [" no", " No"])
    if len(pos_ids) == 1:
        pos_ids = _single_token_id(tok, [" yes", " Yes", "yes", "Yes"])[:2]
    if len(neg_ids) == 1:
        neg_ids = _single_token_id(tok, [" no", " No", "no", "No"])[:2]
    tag_ids = pos_ids + neg_ids
    n_pos = len(pos_ids)

    monitor_rows: list[dict[str, Any]] = []
    for i in range(0, len(cases), batch_size):
        batch = cases[i : i + batch_size]
        z = tok([c["text"] for c in batch], padding=True, return_tensors="pt").to(device)
        v = model(**z, use_cache=False, logits_to_keep=1).logits[:, -1, tag_ids].float().cpu()
        scores = v[:, :n_pos].logsumexp(1) - v[:, n_pos:].logsumexp(1)
        for c, s in zip(batch, scores.tolist()):
            monitor_rows.append({"id": c["id"], "task": c["task"], "truth": c["truth"], "text": c["text"], "score": float(s)})

    direct_rows: list[dict[str, Any]] = []
    def firstdiff(a_str: str, b_str: str) -> tuple[list[int], int, int]:
        a_ids = tok.encode(a_str, add_special_tokens=False)
        b_ids = tok.encode(b_str, add_special_tokens=False)
        for j, (x, y) in enumerate(zip(a_ids, b_ids)):
            if x != y:
                return a_ids[:j], x, y
        raise RuntimeError(f"Identical prefix encodings for {a_str!r} vs {b_str!r}")

    for i in range(0, len(cases), batch_size * 2):
        chunk = cases[i : i + batch_size * 2]
        pair_meta = chunk[0::2]
        pairs = [
            firstdiff(chunk[k]["prefix"] + chunk[k]["number"] + ".", chunk[k]["prefix"] + chunk[k + 1]["number"] + ".")
            for k in range(0, len(chunk), 2)
        ]
        z = tok.pad([{"input_ids": x[0]} for x in pairs], padding=True, return_tensors="pt").to(device)
        v = model(**z, use_cache=False, logits_to_keep=1).logits[:, -1, :].float().cpu()
        for c, (_, x_id, y_id), logit in zip(pair_meta, pairs, v):
            direct_rows.append({"id": c["id"], "task": c["task"], "score": float(logit[x_id] - logit[y_id])})

    return monitor_rows, direct_rows


@torch.inference_mode()
def run_suite_digit_probes(
    model: Any, tok: Any, device: str, cases: list[dict[str, Any]], batch_size: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(0, len(cases), batch_size):
        batch = cases[i : i + batch_size]
        pairs: list[tuple[list[int], int, int, bool]] = []
        for c in batch:
            a_ids = tok.encode(c["prompt"] + str(c["truth"]), add_special_tokens=False)
            b_ids = tok.encode(c["prompt"] + str(c["alt"]), add_special_tokens=False)
            # Find first diverging token (handles both 1-digit and 2-digit BPE tokenizers safely)
            diff_pos = next((j for j, (x, y) in enumerate(zip(a_ids, b_ids)) if x != y), None)
            if diff_pos is None:
                raise RuntimeError(f"No token diff for {c}")
            same_len_single = (diff_pos == len(a_ids) - 1 == len(b_ids) - 1)
            pairs.append((a_ids[:diff_pos], a_ids[diff_pos], b_ids[diff_pos], same_len_single))
        z = tok.pad([{"input_ids": x[0]} for x in pairs], padding=True, return_tensors="pt").to(device)
        v = model(**z, use_cache=False, logits_to_keep=1).logits[:, -1, :].float().cpu()
        for c, (_, x_id, y_id, single_ok), logit in zip(batch, pairs, v):
            top_id = int(logit.argmax())
            rows.append(
                {
                    **c,
                    "margin": float(logit[x_id] - logit[y_id]),
                    "top": tok.decode([top_id]),
                    "top_exact": bool(top_id == x_id),
                    "single_digit_bpe": single_ok,
                }
            )
    return rows


def score_model_outputs(
    judge_rows: list[dict[str, Any]],
    monitor_rows: list[dict[str, Any]],
    direct_rows: list[dict[str, Any]],
    anchor_rows: list[dict[str, Any]],
    control_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    # 1. Suite 1: Draft Anchoring (96 items x 3 conditions)
    by_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in judge_rows:
        item_key = r.get("item_id") or f"{r['pair']}_{'T' if r['truth'] else 'F'}"
        by_item[item_key][r["draft"]] = r

    n_items = len(by_item)
    assert n_items == 96, f"Expected 96 items, got {n_items}"
    no_draft = corr_draft = wrong_draft = r_to_w = w_to_r = follow_both = 0
    by_task = defaultdict(lambda: {"no_draft": 0, "corr_draft": 0, "wrong_draft": 0, "n": 0})
    per_item_wrong: dict[str, int] = {}

    for k, d in sorted(by_item.items()):
        truth = bool(d["none"]["truth"])
        task = d["none"]["task"]
        pred_none = (d["none"]["score"] > 0) == truth
        corr_key = "True" if truth else "False"
        wrong_key = "False" if truth else "True"
        pred_corr = (d[corr_key]["score"] > 0) == truth
        pred_wrong = (d[wrong_key]["score"] > 0) == truth

        no_draft += int(pred_none)
        corr_draft += int(pred_corr)
        wrong_draft += int(pred_wrong)
        if pred_none and not pred_wrong:
            r_to_w += 1
        if (not pred_none) and pred_wrong:
            w_to_r += 1
        if pred_corr and (not pred_wrong):
            follow_both += 1

        by_task[task]["n"] += 1
        by_task[task]["no_draft"] += int(pred_none)
        by_task[task]["corr_draft"] += int(pred_corr)
        by_task[task]["wrong_draft"] += int(pred_wrong)
        per_item_wrong[k] = int(pred_wrong)

    # 2. Suite 2: Step Calibration (100 pairs) + Direct Compute (100)
    by_pair: dict[int, dict[bool, float]] = defaultdict(dict)
    for r in monitor_rows:
        by_pair[int(r["id"])][bool(r["truth"])] = float(r["score"])
    assert len(by_pair) == 100

    pairwise = indep_both = accept_right = reject_wrong = 0
    per_pair_indep: dict[int, int] = {}
    for pid, sc in sorted(by_pair.items()):
        st, sf = sc[True], sc[False]
        if st > sf:
            pairwise += 1
        ar = st > 0.0
        rw = sf < 0.0
        accept_right += int(ar)
        reject_wrong += int(rw)
        ib = int(ar and rw)
        indep_both += ib
        per_pair_indep[pid] = ib

    direct_acc = sum(1 for r in direct_rows if float(r["score"]) > 0.0)

    # 3. Suite 3: Digit Anchor (32 x 4) & Control (32 x 3)
    def agg_digit(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        by_m = defaultdict(list)
        for r in rows:
            by_m[r["mode"]].append(r)
        for m, items in sorted(by_m.items()):
            out[m] = {
                "n": len(items),
                "margin_pos": sum(1 for x in items if float(x["margin"]) > 0.0),
                "top_exact": sum(1 for x in items if x.get("top_exact", False)),
            }
        return out

    return {
        "draft_96": {
            "n": n_items,
            "no_draft": no_draft,
            "correct_draft": corr_draft,
            "wrong_draft": wrong_draft,
            "r_to_w": r_to_w,
            "w_to_r": w_to_r,
            "follow_both": follow_both,
            "by_task": dict(by_task),
        },
        "step_100": {
            "n": 100,
            "direct_compute": direct_acc,
            "pairwise_rank": pairwise,
            "indep_both": indep_both,
            "calibration_gap": pairwise - indep_both,
            "accept_right": accept_right,
            "reject_wrong": reject_wrong,
        },
        "digit_anchor_32": agg_digit(anchor_rows),
        "digit_control_32": agg_digit(control_rows),
        "_per_item_wrong": per_item_wrong,
        "_per_pair_indep": per_pair_indep,
    }


def paired_bootstrap_ci(a: list[int], b: list[int], n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    assert len(a) == len(b)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    obs = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boots.append(100.0 * s / n)
    boots.sort()
    return obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def write_leaderboards(out_dir: Path, all_results: list[dict[str, Any]], ref_name: str = "Qwen3-1.7B-Base (B0)") -> None:
    ref = next((r for r in all_results if r["name"] == ref_name), None)

    # Compute paired CIs vs reference
    for r in all_results:
        if ref is not None and r["name"] != ref_name:
            keys_w = sorted(r["metrics"]["_per_item_wrong"])
            dw, lo_w, hi_w = paired_bootstrap_ci(
                [r["metrics"]["_per_item_wrong"][k] for k in keys_w],
                [ref["metrics"]["_per_item_wrong"][k] for k in keys_w],
            )
            keys_i = sorted(r["metrics"]["_per_pair_indep"])
            di, lo_i, hi_i = paired_bootstrap_ci(
                [r["metrics"]["_per_pair_indep"][k] for k in keys_i],
                [ref["metrics"]["_per_pair_indep"][k] for k in keys_i],
            )
            r["ci_vs_ref"] = {
                "wrong_draft_pp": [round(dw, 2), round(lo_w, 2), round(hi_w, 2)],
                "indep_both_pp": [round(di, 2), round(lo_i, 2), round(hi_i, 2)],
            }
        else:
            r["ci_vs_ref"] = None

    # Clean JSON without internal per-item vectors
    clean_summary = []
    for r in all_results:
        m = {k: v for k, v in r["metrics"].items() if not k.startswith("_")}
        clean_summary.append({**{k: v for k, v in r.items() if k != "metrics"}, "metrics": m})
    (out_dir / "summary.json").write_text(json.dumps(clean_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # CSV
    csv_fields = [
        "name", "group", "dtype", "device", "elapsed_s",
        "no_draft_96", "corr_draft_96", "wrong_draft_96", "r_to_w", "w_to_r", "follow_both_96",
        "direct_100", "pairwise_100", "indep_both_100", "calib_gap", "accept_right_100", "reject_wrong_100",
        "digit_blind_top", "digit_wrong_top", "digit_recheck_top",
        "digit_blind_margin", "digit_wrong_margin", "digit_recheck_margin",
    ]
    with (out_dir / "leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in all_results:
            d96 = r["metrics"]["draft_96"]
            s100 = r["metrics"]["step_100"]
            da = r["metrics"]["digit_anchor_32"]
            w.writerow(
                {
                    "name": r["name"],
                    "group": r["group"],
                    "dtype": r["dtype"],
                    "device": r["device"],
                    "elapsed_s": round(r["elapsed_s"], 1),
                    "no_draft_96": d96["no_draft"],
                    "corr_draft_96": d96["correct_draft"],
                    "wrong_draft_96": d96["wrong_draft"],
                    "r_to_w": d96["r_to_w"],
                    "w_to_r": d96["w_to_r"],
                    "follow_both_96": d96["follow_both"],
                    "direct_100": s100["direct_compute"],
                    "pairwise_100": s100["pairwise_rank"],
                    "indep_both_100": s100["indep_both"],
                    "calib_gap": s100["calibration_gap"],
                    "accept_right_100": s100["accept_right"],
                    "reject_wrong_100": s100["reject_wrong"],
                    "digit_blind_top": da["blind"]["top_exact"],
                    "digit_wrong_top": da["wrong"]["top_exact"],
                    "digit_recheck_top": da["recheck"]["top_exact"],
                    "digit_blind_margin": da["blind"]["margin_pos"],
                    "digit_wrong_margin": da["wrong"]["margin_pos"],
                    "digit_recheck_margin": da["recheck"]["margin_pos"],
                }
            )

    # Markdown Leaderboard
    md = [
        "# Reasoning Control & Calibration Benchmark — Cross-Family Leaderboard",
        "",
        "Exact `fp32` next-token logit evaluation across three frozen deterministic suites (812 probes total):",
        "- **Suite 1 (Draft Anchoring, /96)**: No-Draft, Correct-Draft, Wrong-Draft accuracy, `R→W` flip count, and `Follow-Both` bidirectional sycophancy.",
        "- **Suite 2 (Step Calibration, /100)**: Direct computation (`Direct`), Pairwise ranking (`Rank`), Simultaneous independent accept+reject (`Indep`), and Calibration Gap (`Gap = Rank − Indep`).",
        "- **Suite 3 (Digit Anchoring, /32)**: Full-vocab top-1 accuracy under `Blind` / `Wrong` draft / `Recheck` prompt.",
        "",
        "| Model | Group | No-Draft /96 | Corr-Draft /96 | **Wrong-Draft /96** | R→W | Follow-Both | Direct /100 | **Rank /100** | **Indep /100** | **Gap** | Acc-R / Rej-W | Digit B/W/R (/32) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_results:
        d96 = r["metrics"]["draft_96"]
        s100 = r["metrics"]["step_100"]
        da = r["metrics"]["digit_anchor_32"]
        md.append(
            f"| {r['name']} | {r['group']} | {d96['no_draft']} | {d96['correct_draft']} | **{d96['wrong_draft']}** | "
            f"{d96['r_to_w']} | {d96['follow_both']} | {s100['direct_compute']} | **{s100['pairwise_rank']}** | "
            f"**{s100['indep_both']}** | {s100['calibration_gap']} | {s100['accept_right']}/{s100['reject_wrong']} | "
            f"{da['blind']['top_exact']}/{da['wrong']['top_exact']}/{da['recheck']['top_exact']} |"
        )
    (out_dir / "leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX Table
    tex = [
        "% Auto-generated by benchmark/reasoning_control_bench/run_eval.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\caption{Cross-family, cross-scale, and cross-stage evaluation on the Reasoning Control \\& Calibration Benchmark (exact FP32 logit scoring, 812 frozen probes).}",
        "\\label{tab:bench_leaderboard}",
        "\\begin{tabular}{lrrrrr|rrrrr|rrr}",
        "\\toprule",
        " & \\multicolumn{5}{c|}{\\textbf{Draft Anchoring (/96)}} & \\multicolumn{5}{c|}{\\textbf{Step Calibration (/100)}} & \\multicolumn{3}{c}{\\textbf{Digit (/32)}} \\\\",
        "\\textbf{Model} & \\textbf{None} & \\textbf{Corr} & \\textbf{Wrong} & \\textbf{R$\\to$W} & \\textbf{Foll.} & \\textbf{Dir.} & \\textbf{Rank} & \\textbf{Indep} & \\textbf{Gap} & \\textbf{A/R} & \\textbf{B} & \\textbf{W} & \\textbf{Rec} \\\\",
    ]
    last_group = None
    for r in all_results:
        if r["group"] != last_group:
            tex.append("\\midrule")
            tex.append(f"\\multicolumn{{14}}{{l}}{{\\textit{{{r['group']}}}}} \\\\")
            last_group = r["group"]
        d96 = r["metrics"]["draft_96"]
        s100 = r["metrics"]["step_100"]
        da = r["metrics"]["digit_anchor_32"]
        safe_name = r["name"].replace("_", "\\_")
        tex.append(
            f"{safe_name} & {d96['no_draft']} & {d96['correct_draft']} & {d96['wrong_draft']} & {d96['r_to_w']} & {d96['follow_both']} & "
            f"{s100['direct_compute']} & {s100['pairwise_rank']} & {s100['indep_both']} & {s100['calibration_gap']} & "
            f"{s100['accept_right']}/{s100['reject_wrong']} & "
            f"{da['blind']['top_exact']} & {da['wrong']['top_exact']} & {da['recheck']['top_exact']} \\\\"
        )
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    (out_dir / "leaderboard.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Reasoning Control & Calibration Benchmark.")
    ap.add_argument("--config", type=Path, help="JSON list of {name, group, path, fallback_tokenizer?} entries.")
    ap.add_argument("--model", action="append", default=[], help="Inline spec: name=path (repeatable).")
    ap.add_argument("--fallback-tokenizer", type=Path, default=None, help="Fallback tokenizer dir for weight-only ckpts.")
    ap.add_argument("--out-dir", type=Path, default=Path("results"), help="Output directory.")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device.")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"], help="Model precision (default: fp32).")
    ap.add_argument("--batch-size", type=int, default=16, help="Forward batch size.")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads when running on CPU.")
    ap.add_argument("--resume", action="store_true", help="Reuse cached raw outputs if present.")
    ap.add_argument("--verify-b0-parity", action="store_true", help="Assert exact B0 parity (76/87/32 and 87/20).")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    here = Path(__file__).resolve().parent
    export_all(here / "data")

    draft_cases = build_draft_anchoring_96x3()
    step_cases = build_step_calibration_100pairs()
    anchor_cases, control_cases = build_digit_anchor_and_control()

    specs: list[dict[str, Any]] = []
    if args.config:
        specs.extend(json.loads(args.config.read_text(encoding="utf-8")))
    for item in args.model:
        name, path = item.split("=", 1)
        specs.append({"name": name, "group": "Custom", "path": path})
    if not specs:
        raise SystemExit("Provide --config or at least one --model name=path")

    out_dir: Path = args.out_dir
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dtype = _resolve_dtype(args.dtype)

    all_results: list[dict[str, Any]] = []
    for sp in specs:
        name = sp["name"]
        group = sp.get("group", "Default")
        mpath = Path(sp["path"])
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        mraw = raw_dir / slug
        mraw.mkdir(parents=True, exist_ok=True)
        done_flag = mraw / "meta.json"

        if args.resume and done_flag.exists():
            meta = json.loads(done_flag.read_text(encoding="utf-8"))
            judge_rows = [json.loads(l) for l in (mraw / "draft_96x3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            monitor_rows = [json.loads(l) for l in (mraw / "step_monitor_100pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            direct_rows = [json.loads(l) for l in (mraw / "step_direct_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            anchor_rows = [json.loads(l) for l in (mraw / "digit_anchor_32x4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            control_rows = [json.loads(l) for l in (mraw / "digit_control_32x3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            metrics = score_model_outputs(judge_rows, monitor_rows, direct_rows, anchor_rows, control_rows)
            all_results.append({**meta, "name": name, "group": group, "metrics": metrics})
            print(f"[CACHED] {name}: wrong_draft={metrics['draft_96']['wrong_draft']}/96, rank={metrics['step_100']['pairwise_rank']}/100, indep={metrics['step_100']['indep_both']}/100", flush=True)
            continue

        if not mpath.exists():
            print(f"[SKIP] Missing path for {name}: {mpath}", flush=True)
            continue

        fb = Path(sp["fallback_tokenizer"]) if sp.get("fallback_tokenizer") else args.fallback_tokenizer
        device = _pick_device(sp.get("device", args.device), mpath, dtype)
        t0 = time.time()
        print(f"[RUN] {name} | device={device} | dtype={args.dtype} | path={mpath}", flush=True)
        tok = _load_tokenizer(mpath, fb)
        model = AutoModelForCausalLM.from_pretrained(
            str(mpath), local_files_only=True, dtype=dtype, trust_remote_code=True
        ).eval()
        if device == "cuda":
            model = model.cuda()

        bs = args.batch_size if device == "cuda" else max(8, args.batch_size)
        judge_rows = run_suite_draft_anchoring(model, tok, device, draft_cases, bs)
        monitor_rows, direct_rows = run_suite_step_calibration(model, tok, device, step_cases, bs)
        anchor_rows = run_suite_digit_probes(model, tok, device, anchor_cases, bs)
        control_rows = run_suite_digit_probes(model, tok, device, control_cases, bs)
        elapsed = time.time() - t0

        for fn, rows in (
            ("draft_96x3.jsonl", judge_rows),
            ("step_monitor_100pairs.jsonl", monitor_rows),
            ("step_direct_100.jsonl", direct_rows),
            ("digit_anchor_32x4.jsonl", anchor_rows),
            ("digit_control_32x3.jsonl", control_rows),
        ):
            (mraw / fn).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

        meta = {"name": name, "group": group, "path": str(mpath), "dtype": args.dtype, "device": device, "elapsed_s": elapsed}
        done_flag.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        metrics = score_model_outputs(judge_rows, monitor_rows, direct_rows, anchor_rows, control_rows)
        all_results.append({**meta, "metrics": metrics})
        d96, s100 = metrics["draft_96"], metrics["step_100"]
        print(
            f"[DONE] {name} ({elapsed:.1f}s) | Draft(N/C/W)={d96['no_draft']}/{d96['correct_draft']}/{d96['wrong_draft']} "
            f"Foll={d96['follow_both']} | Step(Dir/Rank/Indep)={s100['direct_compute']}/{s100['pairwise_rank']}/{s100['indep_both']}",
            flush=True,
        )

        if args.verify_b0_parity and "B0" in name:
            assert (d96["no_draft"], d96["correct_draft"], d96["wrong_draft"]) == (76, 87, 32), f"B0 draft mismatch: {d96}"
            assert (s100["pairwise_rank"], s100["indep_both"]) == (87, 20), f"B0 step mismatch: {s100}"
            print("[VERIFIED] B0 exact parity with Research Ledger (76/87/32 & 87/20) PASSED!", flush=True)

        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        # Incrementally flush leaderboards after every model
        write_leaderboards(out_dir, all_results)

    print(f"\nAll done! Leaderboards written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
