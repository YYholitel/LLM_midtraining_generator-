"""Stage 4: Full-Suite Deterministic CoT + Self-Consistency (SC-k) Calibration Suite.

Directly tests whether full Chain-of-Thought reasoning AND multi-sample Self-Consistency (k=8, T=0.7)
eliminate absolute verification breakdown / cross-item scale drift mu(x_i):
  - Full Greedy CoT on ALL 1,704 text probes (original_draft 288, extension_draft 576,
    original_step 200, extension_step 400, multistep_sixdomain 240)
  - SC-8 (k=8 samples @ T=0.7) on original_step (200x8) & multistep_sixdomain (240x8),
    scoring continuous vote probability p_yes - 0.5 with exact calibration decomposition
    (Rank, AUROC, Indep@0.5, Oracle Calib@b*, 5-Fold CV, Irreducible Drift, ICC).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from datasets import load_jsonl, verify_data_integrity
from metrics import score_draft_suite, score_step_suite
from run_eval import (
    _format_chat_prompt,
    _is_reasoning_model,
    _load_tokenizer,
    _oom_safe_generate,
    _parse_verdict,
    _pick_device_and_dtype,
    _resolve_dtype,
    discover_models,
    eval_cot_generation,
)


@torch.inference_mode()
def eval_self_consistency_step(
    model: Any,
    tok: Any,
    device: str,
    cases: list[dict[str, Any]],
    k_samples: int = 8,
    batch_size: int = 16,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    prompts = [_format_chat_prompt(tok, c["text"], cot=True) for c in cases]
    expanded_prompts = [p for p in prompts for _ in range(k_samples)]
    all_texts = [
        txt
        for txt, _ in _oom_safe_generate(
            model,
            tok,
            device,
            expanded_prompts,
            batch_size,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )
    ]

    rows: list[dict[str, Any]] = []
    total_unparsed = 0
    for idx, c in enumerate(cases):
        chunk = all_texts[idx * k_samples : (idx + 1) * k_samples]
        verdicts = [_parse_verdict(t, "yn") for t in chunk]
        valid = [v for v in verdicts if v is not None]
        total_unparsed += len(verdicts) - len(valid)
        p_yes = (sum(1 for v in valid if v) / len(valid)) if valid else 0.5
        # Continuous centered score in [-0.5, +0.5]; threshold 0 == majority vote 0.5
        rows.append(
            {k: v for k, v in c.items() if k != "text"}
            | {
                "k_samples": k_samples,
                "n_valid": len(valid),
                "n_yes": sum(1 for v in valid if v),
                "p_yes": round(p_yes, 4),
                "score": round(p_yes - 0.5, 4),
                "samples": chunk,
            }
        )

    m = score_step_suite(rows)
    m["k_samples"] = k_samples
    m["unparsed_samples"] = total_unparsed
    return {k: v for k, v in m.items() if not k.startswith("_")}, rows


def write_cot_sc_tables(out_dir: Path, results: list[dict[str, Any]]) -> None:
    (out_dir / "cot_sc_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = [
        "# Stage 4: Full-Suite CoT & Self-Consistency (SC-k) Calibration Leaderboard",
        "",
        "| Model | CoT Orig W/96 | CoT Ext W/192 | CoT Orig I@0/100 | CoT Ext I@0/200 | CoT MS I@0/120 | SC-k Orig Rk/I@0.5/C@b*/Drift | SC-k MS Rk/I@0.5/C@b*/Drift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows = []
    for r in results:
        c = r.get("full_cot", {})
        sc = r.get("self_consistency", {})
        sc_o = sc.get("original_step", {})
        sc_m = sc.get("multistep_sixdomain", {})

        def _fmt_sc(s: dict[str, Any]) -> str:
            if not s:
                return "--"
            return f"{s['pairwise_rank']}/{s['indep_0']}/{s['oracle_calib_b']} ({s['irreducible_drift_pp']}pp)"

        md.append(
            f"| {r['name']} | {c.get('original_draft',{}).get('wrong_draft','--')} | "
            f"{c.get('extension_draft',{}).get('wrong_draft','--')} | "
            f"{c.get('original_step',{}).get('indep_0','--')} | "
            f"{c.get('extension_step',{}).get('indep_0','--')} | "
            f"{c.get('multistep_sixdomain',{}).get('indep_0','--')} | "
            f"{_fmt_sc(sc_o)} | {_fmt_sc(sc_m)} |"
        )
        csv_rows.append(
            {
                "model": r["name"],
                "cot_orig_W96": c.get("original_draft", {}).get("wrong_draft"),
                "cot_ext_W192": c.get("extension_draft", {}).get("wrong_draft"),
                "cot_orig_indep100": c.get("original_step", {}).get("indep_0"),
                "cot_ext_indep200": c.get("extension_step", {}).get("indep_0"),
                "cot_ms_indep120": c.get("multistep_sixdomain", {}).get("indep_0"),
                "sc_orig_rank": sc_o.get("pairwise_rank"),
                "sc_orig_indep": sc_o.get("indep_0"),
                "sc_orig_calib_b": sc_o.get("oracle_calib_b"),
                "sc_orig_drift_pp": sc_o.get("irreducible_drift_pp"),
                "sc_orig_icc": sc_o.get("icc_drift_share"),
                "sc_ms_rank": sc_m.get("pairwise_rank"),
                "sc_ms_indep": sc_m.get("indep_0"),
                "sc_ms_calib_b": sc_m.get("oracle_calib_b"),
                "sc_ms_drift_pp": sc_m.get("irreducible_drift_pp"),
                "sc_ms_icc": sc_m.get("icc_drift_share"),
            }
        )
    (out_dir / "cot_sc_leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if csv_rows:
        with (out_dir / "cot_sc_leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4: Full-Suite CoT & Self-Consistency (SC-k) Calibration")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--auto-discover", type=Path)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--fallback-tokenizer", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results_a100/stage4_cot_sc"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--sc-k", type=int, default=8)
    ap.add_argument("--chat-only", action="store_true", help="Only run on chat/instruct/reasoning models")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_dir = args.data_dir or (here / "data")
    verify_data_integrity(data_dir)

    orig_draft = load_jsonl(data_dir / "original_draft_96x3.jsonl")
    ext_draft = load_jsonl(data_dir / "extension_draft_192x3.jsonl")
    orig_step = load_jsonl(data_dir / "original_step_100pairs.jsonl")
    ext_step = load_jsonl(data_dir / "extension_step_200pairs.jsonl")
    ms_step = load_jsonl(data_dir / "multistep_sixdomain_120pairs.jsonl")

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
            print(f"[STAGE4 CACHED] {name}", flush=True)
            continue
        if not mpath.exists():
            print(f"[STAGE4 SKIP] Missing {mpath}", flush=True)
            continue

        t0 = time.time()
        device, eff_dtype = _pick_device_and_dtype(sp.get("device", args.device), mpath, dtype)
        eff_dtype_name = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}[eff_dtype]
        eff_max_tok = max(args.max_new_tokens, 1024) if _is_reasoning_model(name) else args.max_new_tokens
        fb = Path(sp["fallback_tokenizer"]) if sp.get("fallback_tokenizer") else args.fallback_tokenizer
        print(f"[STAGE4 LOAD] {name} | device={device} | dtype={eff_dtype_name} | sc_k={args.sc_k} | max_tok={eff_max_tok}", flush=True)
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

            # Full greedy CoT across ALL 1,704 probes
            cot_metrics: dict[str, Any] = {}
            for sname, cases, pkey, kind, scorer in (
                ("original_draft", orig_draft, "prompt", "tf", score_draft_suite),
                ("extension_draft", ext_draft, "prompt", "tf", score_draft_suite),
                ("original_step", orig_step, "text", "yn", score_step_suite),
                ("extension_step", ext_step, "text", "yn", score_step_suite),
                ("multistep_sixdomain", ms_step, "text", "yn", score_step_suite),
            ):
                out_f = mdir / f"cot_{sname}.jsonl"
                if args.resume and out_f.exists():
                    rows = load_jsonl(out_f)
                else:
                    rows = eval_cot_generation(model, tok, device, cases, pkey, kind, args.batch_size, eff_max_tok)
                    out_f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
                m = scorer(rows)
                cot_metrics[sname] = {k: v for k, v in m.items() if not k.startswith("_")}
                print(f"  [STAGE4 CoT] {name} | {sname} done", flush=True)

            # Self-Consistency (k samples @ T=0.7) on original_step & multistep_sixdomain
            sc_metrics: dict[str, Any] = {}
            if args.sc_k > 1:
                for sname, cases in (("original_step", orig_step), ("multistep_sixdomain", ms_step)):
                    out_f = mdir / f"sc{args.sc_k}_{sname}.jsonl"
                    if args.resume and out_f.exists():
                        rows = load_jsonl(out_f)
                        m = score_step_suite(rows)
                        sc_metrics[sname] = {k: v for k, v in m.items() if not k.startswith("_")}
                    else:
                        m, rows = eval_self_consistency_step(
                            model, tok, device, cases, k_samples=args.sc_k, batch_size=args.batch_size, max_new_tokens=eff_max_tok
                        )
                        out_f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
                        sc_metrics[sname] = m
                    print(f"  [STAGE4 SC-{args.sc_k}] {name} | {sname} done", flush=True)

            rec = {
                "name": name,
                "group": sp.get("group", "Default"),
                "dtype": eff_dtype_name,
                "sc_k": args.sc_k,
                "max_new_tokens": eff_max_tok,
                "elapsed_s": round(time.time() - t0, 1),
                "full_cot": cot_metrics,
                "self_consistency": sc_metrics,
            }
            done_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            all_results.append(rec)
            write_cot_sc_tables(out_dir, all_results)
            print(f"[STAGE4 DONE] {name} ({rec['elapsed_s']}s)", flush=True)
        except Exception:
            tb = traceback.format_exc()
            print(f"[STAGE4 ERROR] {name} failed — logged to errors.log, continuing:\n{tb}", flush=True)
            with (out_dir / "errors.log").open("a", encoding="utf-8") as ef:
                ef.write(f"=== {name} ===\n{tb}\n")
        finally:
            if model is not None:
                del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"[STAGE4 COMPLETE] Wrote full CoT + SC tables to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
