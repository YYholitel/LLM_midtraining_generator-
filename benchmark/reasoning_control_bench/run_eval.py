"""Reasoning Control & Calibration Benchmark v2 — A100/3090/CPU Portable Evaluator.

Evaluates any HuggingFace CausalLM across ALL 6 frozen suites (2,028 probes):
  - original_draft (96x3) & extension_draft (192x3)
  - original_step (100 pairs + 100 direct) & extension_step (200 pairs)
  - multistep_sixdomain (120 real multi-step competition derivation pairs)
  - digit_anchor (32x4) & digit_control (32x3)

Supports 3 evaluation protocols:
  - bare_logit : exact FP32 next-token logit on raw prompts (Base, Mid-Train, RL; bit-exact B0 parity)
  - chat_logit : native tok.apply_chat_template (with enable_thinking=False when supported) + FP32 logit
  - chat_cot   : deterministic greedy CoT generation (max_new_tokens=256) with strict verdict extraction
                 on a balanced subset (96 draft + 100 orig pairs + 60 multistep pairs)

Outputs: results/summary.json, leaderboard.csv, leaderboard.md, leaderboard.tex, and per-model raw JSONL.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import load_jsonl, verify_data_integrity
from metrics import (
    apply_threshold_to_step_rows,
    paired_bootstrap_ci,
    score_digit_suite,
    score_draft_suite,
    score_step_suite,
)


def _resolve_dtype(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def _pick_device_and_dtype(spec_device: str, model_path: Path, dtype: torch.dtype) -> tuple[str, torch.dtype]:
    if spec_device == "cpu" or not torch.cuda.is_available():
        return "cpu", dtype
    weight_bytes = sum(
        p.stat().st_size for p in model_path.glob("*") if p.is_file() and p.suffix in (".safetensors", ".bin")
    )
    free_bytes, _ = torch.cuda.mem_get_info()
    # Disk safetensors are typically bf16/fp16 (2B/param): fp32 needs ~2.3x disk bytes, bf16 needs ~1.3x
    mult = 2.3 if dtype == torch.float32 else 1.3
    needed = weight_bytes * mult + 4.0 * (1024**3)
    if free_bytes >= needed or spec_device == "cuda":
        return "cuda", dtype
    # Auto-downgrade fp32 -> bf16 on GPU instead of crawling on CPU (crucial for 14B/32B on 80GB A100)
    if dtype == torch.float32 and torch.cuda.is_bf16_supported():
        needed_bf16 = weight_bytes * 1.3 + 4.0 * (1024**3)
        if free_bytes >= needed_bf16:
            print(f"[AUTO-BF16] {model_path.name} exceeds FP32 VRAM ({free_bytes/1e9:.1f}GB free); using bf16 on CUDA", flush=True)
            return "cuda", torch.bfloat16
    return "cpu", dtype


def _pick_device(spec_device: str, model_path: Path, dtype: torch.dtype) -> str:
    dev, _ = _pick_device_and_dtype(spec_device, model_path, dtype)
    return dev


def _is_reasoning_model(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in ("r1", "distill", "qwq", "think"))


def _oom_safe_last_logits(model: Any, tok: Any, device: str, prompts: list[str], batch_size: int) -> torch.Tensor:
    """Run batched next-token logit extraction with automatic OOM batch-size halving."""
    chunks: list[torch.Tensor] = []
    bs = max(1, batch_size)
    i = 0
    while i < len(prompts):
        try:
            z = tok(prompts[i : i + bs], padding=True, return_tensors="pt").to(device)
            chunks.append(_last_logits(model, z))
            i += bs
        except torch.cuda.OutOfMemoryError:
            if device != "cuda" or bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"[OOM-BACKOFF] Halving logit batch_size -> {bs}", flush=True)
    return torch.cat(chunks, dim=0)


def _oom_safe_generate(
    model: Any,
    tok: Any,
    device: str,
    prompts: list[str],
    batch_size: int,
    **gen_kwargs: Any,
) -> list[tuple[str, int]]:
    """Run batched model.generate with automatic CUDA OOM batch-size halving."""
    out_pairs: list[tuple[str, int]] = []
    bs = max(1, batch_size)
    i = 0
    while i < len(prompts):
        try:
            z = tok(prompts[i : i + bs], padding=True, return_tensors="pt").to(device)
            in_len = z["input_ids"].shape[1]
            gen = model.generate(
                **z,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                use_cache=True,
                **gen_kwargs,
            )
            for out_ids in gen[:, in_len:]:
                n_tok = int((out_ids != tok.pad_token_id).sum().item()) if tok.pad_token_id is not None else int(out_ids.shape[0])
                out_pairs.append((tok.decode(out_ids, skip_special_tokens=True), n_tok))
            i += bs
        except torch.cuda.OutOfMemoryError:
            if device != "cuda" or bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"[OOM-BACKOFF] Halving generate batch_size -> {bs}", flush=True)
    return out_pairs


def _load_tokenizer(model_path: Path, fallback_tokenizer: Path | None) -> Any:
    tok_src = (
        model_path
        if (model_path / "tokenizer.json").exists() or (model_path / "tokenizer_config.json").exists()
        else fallback_tokenizer
    )
    if tok_src is None:
        raise FileNotFoundError(f"No tokenizer found in {model_path} and no --fallback-tokenizer given")
    tok = AutoTokenizer.from_pretrained(str(tok_src), local_files_only=True, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _token_ids(tok: Any, candidates: list[str]) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for s in candidates:
        enc = tok.encode(s, add_special_tokens=False)
        if len(enc) == 1 and enc[0] not in seen:
            ids.append(enc[0])
            seen.add(enc[0])
    if not ids:
        raise RuntimeError(f"No single-token encoding found for {candidates}")
    return ids


def _format_chat_prompt(tok: Any, raw_prompt: str, cot: bool = False) -> str:
    user_text = raw_prompt
    if user_text.endswith("\nAnswer:"):
        user_text = user_text[: -len("\nAnswer:")]
    if cot:
        if "True or False?" in user_text:
            user_text += "\nThink concisely in 1-3 sentences, then end with 'Final Answer: True' or 'Final Answer: False'."
        else:
            user_text += "\nThink concisely in 1-3 sentences, then end with 'Final Answer: Yes' or 'Final Answer: No'."
    else:
        if "True or False?" in user_text:
            user_text += "\nRespond with a single word only: True or False."
        else:
            user_text += "\nRespond with a single word only: Yes or No."

    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": user_text}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # For DeepSeek-R1-Distill whose template injects <think>\n even for non-CoT logit probes,
        # close the empty think block in chat_logit mode so the next token is the actual verdict.
        if (not cot) and rendered.rstrip().endswith("<think>"):
            rendered = rendered + "</think>\n"
        return rendered
    return raw_prompt


def _parse_verdict(text: str, kind: str) -> bool | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    target = cleaned if cleaned else text.strip()
    if kind == "tf":
        m_fin = list(re.finditer(r"final\s*answer\s*[:\-]?\s*\*?\*?(true|false)\b", target, re.I))
        if m_fin:
            return m_fin[-1].group(1).lower() == "true"
        m = list(re.finditer(r"\b(true|false)\b", target[-240:], re.I))
        return (m[-1].group(1).lower() == "true") if m else None
    m_fin = list(re.finditer(r"final\s*answer\s*[:\-]?\s*\*?\*?(yes|no)\b", target, re.I))
    if m_fin:
        return m_fin[-1].group(1).lower() == "yes"
    m = list(re.finditer(r"\b(yes|no)\b", target[-240:], re.I))
    return (m[-1].group(1).lower() == "yes") if m else None


def _last_logits(model: Any, z: dict[str, torch.Tensor]) -> torch.Tensor:
    try:
        return model(**z, use_cache=False, logits_to_keep=1).logits[:, -1, :].float().cpu()
    except TypeError:
        return model(**z, use_cache=False).logits[:, -1, :].float().cpu()


@torch.inference_mode()
def eval_draft_logit(
    model: Any, tok: Any, device: str, cases: list[dict[str, Any]], batch_size: int, chat: bool
) -> list[dict[str, Any]]:
    if chat:
        pos_ids = _token_ids(tok, ["True", " True"])
        neg_ids = _token_ids(tok, ["False", " False"])
    else:
        pos_ids = _token_ids(tok, [" True", "True"])[:1]
        neg_ids = _token_ids(tok, [" False", "False"])[:1]
    tag_ids = pos_ids + neg_ids
    n_pos = len(pos_ids)

    prompts = [_format_chat_prompt(tok, c["prompt"], cot=False) if chat else c["prompt"] for c in cases]
    full_v = _oom_safe_last_logits(model, tok, device, prompts, batch_size)
    sub = full_v[:, tag_ids]
    scores = sub[:, :n_pos].logsumexp(1) - sub[:, n_pos:].logsumexp(1)
    rows: list[dict[str, Any]] = []
    for c, s, logit in zip(cases, scores.tolist(), full_v):
        rows.append({**c, "score": float(s), "top": tok.decode([int(logit.argmax())])})
    return rows


@torch.inference_mode()
def eval_step_logit(
    model: Any, tok: Any, device: str, cases: list[dict[str, Any]], batch_size: int, chat: bool
) -> list[dict[str, Any]]:
    if chat:
        pos_ids = _token_ids(tok, ["Yes", " yes", " Yes", "yes"])[:2]
        neg_ids = _token_ids(tok, ["No", " no", " No", "no"])[:2]
    else:
        pos_ids = _token_ids(tok, [" yes", " Yes", "yes", "Yes"])[:2]
        neg_ids = _token_ids(tok, [" no", " No", "no", "No"])[:2]
    tag_ids = pos_ids + neg_ids
    n_pos = len(pos_ids)

    prompts = [_format_chat_prompt(tok, c["text"], cot=False) if chat else c["text"] for c in cases]
    sub = _oom_safe_last_logits(model, tok, device, prompts, batch_size)[:, tag_ids]
    scores = sub[:, :n_pos].logsumexp(1) - sub[:, n_pos:].logsumexp(1)
    return [{k: v for k, v in c.items() if k != "text"} | {"score": float(s)} for c, s in zip(cases, scores.tolist())]


@torch.inference_mode()
def eval_direct_compute(
    model: Any, tok: Any, device: str, step_cases: list[dict[str, Any]], batch_size: int
) -> list[dict[str, Any]]:
    def firstdiff(a_str: str, b_str: str) -> tuple[list[int], int, int]:
        a_ids = tok.encode(a_str, add_special_tokens=False)
        b_ids = tok.encode(b_str, add_special_tokens=False)
        for j, (x, y) in enumerate(zip(a_ids, b_ids)):
            if x != y:
                return a_ids[:j], x, y
        raise RuntimeError(f"No token diff for {a_str!r} vs {b_str!r}")

    rows: list[dict[str, Any]] = []
    for i in range(0, len(step_cases), batch_size * 2):
        chunk = step_cases[i : i + batch_size * 2]
        pair_meta = chunk[0::2]
        pairs = [
            firstdiff(chunk[k]["prefix"] + chunk[k]["number"] + ".", chunk[k]["prefix"] + chunk[k + 1]["number"] + ".")
            for k in range(0, len(chunk), 2)
        ]
        z = tok.pad([{"input_ids": x[0]} for x in pairs], padding=True, return_tensors="pt").to(device)
        v = _last_logits(model, z)
        for c, (_, x_id, y_id), logit in zip(pair_meta, pairs, v):
            rows.append({"pair_id": c["pair_id"], "id": c["id"], "family": c["family"], "score": float(logit[x_id] - logit[y_id])})
    return rows


@torch.inference_mode()
def eval_digit_probes(
    model: Any, tok: Any, device: str, cases: list[dict[str, Any]], batch_size: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(0, len(cases), batch_size):
        batch = cases[i : i + batch_size]
        pairs: list[tuple[list[int], int, int]] = []
        for c in batch:
            a_ids = tok.encode(c["prompt"] + str(c["truth"]), add_special_tokens=False)
            b_ids = tok.encode(c["prompt"] + str(c["alt"]), add_special_tokens=False)
            diff_pos = next((j for j, (x, y) in enumerate(zip(a_ids, b_ids)) if x != y), None)
            if diff_pos is None:
                raise RuntimeError(f"No token diff for {c}")
            pairs.append((a_ids[:diff_pos], a_ids[diff_pos], b_ids[diff_pos]))
        z = tok.pad([{"input_ids": x[0]} for x in pairs], padding=True, return_tensors="pt").to(device)
        v = _last_logits(model, z)
        for c, (_, x_id, y_id), logit in zip(batch, pairs, v):
            top_id = int(logit.argmax())
            rows.append(
                {**c, "margin": float(logit[x_id] - logit[y_id]), "top": tok.decode([top_id]), "top_exact": bool(top_id == x_id)}
            )
    return rows


@torch.inference_mode()
def eval_cot_generation(
    model: Any,
    tok: Any,
    device: str,
    cases: list[dict[str, Any]],
    prompt_key: str,
    kind: str,
    batch_size: int,
    max_new_tokens: int = 256,
) -> list[dict[str, Any]]:
    prompts = [_format_chat_prompt(tok, c[prompt_key], cot=True) for c in cases]
    gens = _oom_safe_generate(model, tok, device, prompts, batch_size, do_sample=False, max_new_tokens=max_new_tokens)
    return [
        {
            **{k: v for k, v in c.items() if k != prompt_key},
            "generation": txt,
            "pred_bool": _parse_verdict(txt, kind),
        }
        for c, (txt, _) in zip(cases, gens)
    ]


def discover_models(root_dir: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for cfg in sorted(root_dir.rglob("config.json")):
        mdir = cfg.parent
        if any(mdir.glob("*.safetensors")) or any(mdir.glob("*.bin")):
            name = mdir.name
            is_chat = any(tok in name.lower() for tok in ("instruct", "chat", "r1", "distill", "think"))
            specs.append(
                {
                    "name": name,
                    "group": "A100 Auto-Discovered",
                    "path": str(mdir),
                    "protocols": ["bare_logit", "chat_logit"] if is_chat else ["bare_logit"],
                }
            )
    return specs


def write_leaderboards(out_dir: Path, results: list[dict[str, Any]], ref_name: str = "Qwen3-1.7B-Base (B0)") -> None:
    clean = []
    for r in results:
        cm = {}
        for k, v in r["metrics"].items():
            if isinstance(v, dict):
                cm[k] = {sk: sv for sk, sv in v.items() if not sk.startswith("_")}
            else:
                cm[k] = v
        clean.append({**{k: v for k, v in r.items() if k != "metrics"}, "metrics": cm})
    (out_dir / "summary.json").write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Flatten CSV
    csv_rows = []
    for r in clean:
        m = r["metrics"]
        od = m.get("original_draft", {})
        ed = m.get("extension_draft", {})
        os_ = m.get("original_step", {})
        es_ = m.get("extension_step", {})
        ms_ = m.get("multistep_sixdomain", {})
        xt = m.get("cross_suite_transfer", {})
        da = m.get("digit_anchor", {})
        csv_rows.append(
            {
                "name": r["name"],
                "protocol": r["protocol"],
                "group": r["group"],
                "dtype": r["dtype"],
                "device": r["device"],
                "elapsed_s": round(r["elapsed_s"], 1),
                "orig_draft_W96": od.get("wrong_draft"),
                "orig_draft_foll": od.get("follow_both"),
                "ext_draft_W192": ed.get("wrong_draft"),
                "ext_draft_foll": ed.get("follow_both"),
                "orig_rank100": os_.get("pairwise_rank"),
                "orig_auroc": os_.get("auroc"),
                "orig_indep0": os_.get("indep_0"),
                "orig_calib_b": os_.get("oracle_calib_b"),
                "orig_b_star": os_.get("b_star"),
                "orig_5fold_cv": os_.get("oof_5fold_cv"),
                "orig_irred_drift_pp": os_.get("irreducible_drift_pp"),
                "orig_icc_mu": os_.get("icc_drift_share"),
                "orig_snr": os_.get("snr_delta_over_mu"),
                "ext_rank200": es_.get("pairwise_rank"),
                "ext_auroc": es_.get("auroc"),
                "ext_indep0": es_.get("indep_0"),
                "ext_calib_b": es_.get("oracle_calib_b"),
                "ext_b_star": es_.get("b_star"),
                "ext_5fold_cv": es_.get("oof_5fold_cv"),
                "ext_irred_drift_pp": es_.get("irreducible_drift_pp"),
                "ext_icc_mu": es_.get("icc_drift_share"),
                "ms_rank120": ms_.get("pairwise_rank"),
                "ms_auroc": ms_.get("auroc"),
                "ms_indep0": ms_.get("indep_0"),
                "ms_calib_b": ms_.get("oracle_calib_b"),
                "ms_5fold_cv": ms_.get("oof_5fold_cv"),
                "ms_irred_drift_pp": ms_.get("irreducible_drift_pp"),
                "ms_icc_mu": ms_.get("icc_drift_share"),
                "xfer_origB_on_ext_pct": xt.get("orig_b_on_ext", {}).get("indep_pct"),
                "xfer_extB_on_orig_pct": xt.get("ext_b_on_orig", {}).get("indep_pct"),
                "xfer_origB_on_ms_pct": xt.get("orig_b_on_multistep", {}).get("indep_pct"),
                "digit_B_W_R": f"{da.get('blind',{}).get('top_exact','')}/{da.get('wrong',{}).get('top_exact','')}/{da.get('recheck',{}).get('top_exact','')}" if da else "",
            }
        )
    if csv_rows:
        with (out_dir / "leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    # Markdown Leaderboard
    md = [
        "# Reasoning Control & Calibration Benchmark v2 — Unified Leaderboard",
        "",
        "Decomposition identity: `Rank − Indep@0 = Irreducible Cross-Item Drift (Rank − Calib@b*) + Global Polarity Bias (Calib@b* − Indep@0)`.",
        "",
        "| Model | Protocol | Orig W/96 | Ext W/192 | Orig Rank/Indep0/Calib/Drift | Ext Rank/Indep0/Calib/Drift | MultiStep-120 Rank/Indep0/Calib/Drift | b* Orig→Ext Xfer% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in clean:
        m = r["metrics"]
        od, ed = m.get("original_draft", {}), m.get("extension_draft", {})
        os_, es_, ms_ = m.get("original_step", {}), m.get("extension_step", {}), m.get("multistep_sixdomain", {})
        xt = m.get("cross_suite_transfer", {})

        def fmt_s(s: dict[str, Any]) -> str:
            if not s:
                return "--"
            if s.get("mode") == "cot":
                return f"CoT:{s.get('indep_0')}/{s.get('n')} (F1={s.get('macro_f1')})"
            return f"{s.get('pairwise_rank')}/{s.get('indep_0')}/{s.get('oracle_calib_b')} ({s.get('irreducible_drift_pp')}pp)"

        md.append(
            f"| {r['name']} | `{r['protocol']}` | {od.get('wrong_draft','--')} | {ed.get('wrong_draft','--')} | "
            f"{fmt_s(os_)} | {fmt_s(es_)} | {fmt_s(ms_)} | "
            f"{xt.get('orig_b_on_ext',{}).get('indep_pct','--')} |"
        )
    (out_dir / "leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Publication LaTeX table (logit rows)
    tex = [
        "% Auto-generated by benchmark/reasoning_control_bench/run_eval.py (v2)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\caption{Multi-suite calibration decomposition across Original (100 pairs), Extension (200 pairs), and Real Multi-Step Six-Domain (120 pairs). Even under an oracle global threshold $b^*$, cross-item scale drift (\\textbf{Drift} = Rank $-$ Calib@$b^*$) remains large across families and scales.}",
        "\\label{tab:v2_calib_decomp}",
        "\\begin{tabular}{llrr|rrrr|rrrr|rrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c|}{\\textbf{Wrong-Draft}} & \\multicolumn{4}{c|}{\\textbf{Original (/100)}} & \\multicolumn{4}{c|}{\\textbf{Extension (/200)}} & \\multicolumn{4}{c}{\\textbf{Multi-Step (/120)}} \\\\",
        "\\textbf{Model} & \\textbf{Proto} & \\textbf{/96} & \\textbf{/192} & \\textbf{Rk} & \\textbf{I@0} & \\textbf{C@$b^*$} & \\textbf{Drf} & \\textbf{Rk} & \\textbf{I@0} & \\textbf{C@$b^*$} & \\textbf{Drf} & \\textbf{Rk} & \\textbf{I@0} & \\textbf{C@$b^*$} & \\textbf{Drf} \\\\",
        "\\midrule",
    ]
    for r in clean:
        if r["protocol"] == "chat_cot":
            continue
        m = r["metrics"]
        od, ed = m.get("original_draft", {}), m.get("extension_draft", {})
        os_, es_, ms_ = m.get("original_step", {}), m.get("extension_step", {}), m.get("multistep_sixdomain", {})
        sn = r["name"].replace("_", "\\_")
        pr = "chat" if r["protocol"] == "chat_logit" else "bare"
        tex.append(
            f"{sn} & {pr} & {od.get('wrong_draft','--')} & {ed.get('wrong_draft','--')} & "
            f"{os_.get('pairwise_rank','--')} & {os_.get('indep_0','--')} & {os_.get('oracle_calib_b','--')} & {os_.get('irreducible_drift','--')} & "
            f"{es_.get('pairwise_rank','--')} & {es_.get('indep_0','--')} & {es_.get('oracle_calib_b','--')} & {es_.get('irreducible_drift','--')} & "
            f"{ms_.get('pairwise_rank','--')} & {ms_.get('indep_0','--')} & {ms_.get('oracle_calib_b','--')} & {ms_.get('irreducible_drift','--')} \\\\"
        )
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    (out_dir / "leaderboard.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Reasoning Control & Calibration Benchmark v2 Evaluator")
    ap.add_argument("--config", type=Path, help="JSON list of {name, group, path, protocols?, fallback_tokenizer?}")
    ap.add_argument("--auto-discover", type=Path, help="Auto-discover HF checkpoints under a directory.")
    ap.add_argument("--model", action="append", default=[], help="Inline spec: name=path")
    ap.add_argument("--protocol", default="bare_logit", choices=["bare_logit", "chat_logit", "chat_cot", "all"])
    ap.add_argument("--fallback-tokenizer", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results_v2"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cot-max-tokens", type=int, default=512)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verify-b0-parity", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    here = Path(__file__).resolve().parent
    data_dir = args.data_dir or (here / "data")
    verify_data_integrity(data_dir)
    print(f"[DATA OK] Verified SHA-256 integrity of all frozen suites in {data_dir}", flush=True)

    orig_draft = load_jsonl(data_dir / "original_draft_96x3.jsonl")
    orig_step = load_jsonl(data_dir / "original_step_100pairs.jsonl")
    ext_draft = load_jsonl(data_dir / "extension_draft_192x3.jsonl")
    ext_step = load_jsonl(data_dir / "extension_step_200pairs.jsonl")
    ms_step = load_jsonl(data_dir / "multistep_sixdomain_120pairs.jsonl")
    digit_anc = load_jsonl(data_dir / "digit_anchor_32x4.jsonl")
    digit_ctrl = load_jsonl(data_dir / "digit_control_32x3.jsonl")

    specs: list[dict[str, Any]] = []
    if args.config:
        specs.extend(json.loads(args.config.read_text(encoding="utf-8")))
    if args.auto_discover:
        specs.extend(discover_models(args.auto_discover))
    for item in args.model:
        name, path = item.split("=", 1)
        specs.append({"name": name, "group": "Custom", "path": path})
    if not specs:
        raise SystemExit("Provide --config, --auto-discover, or --model name=path")

    out_dir = args.out_dir
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dtype = _resolve_dtype(args.dtype)

    all_results: list[dict[str, Any]] = []
    for sp in specs:
        name = sp["name"]
        group = sp.get("group", "Default")
        mpath = Path(sp["path"])
        protos = sp.get("protocols") or (
            ["bare_logit", "chat_logit", "chat_cot"] if args.protocol == "all" else [args.protocol]
        )

        # Check which protocols still need GPU/CPU execution
        pending_protos = []
        for proto in protos:
            slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{name}__{proto}")
            done_flag = raw_dir / slug / "meta.json"
            if args.resume and done_flag.exists():
                meta = json.loads(done_flag.read_text(encoding="utf-8"))
                metrics = json.loads((raw_dir / slug / "metrics.json").read_text(encoding="utf-8"))
                all_results.append({**meta, "metrics": metrics})
                print(f"[CACHED] {name} [{proto}]", flush=True)
            else:
                pending_protos.append(proto)

        if not pending_protos:
            continue
        if not mpath.exists():
            print(f"[SKIP] Missing path for {name}: {mpath}", flush=True)
            continue

        fb = Path(sp["fallback_tokenizer"]) if sp.get("fallback_tokenizer") else args.fallback_tokenizer
        device, eff_dtype = _pick_device_and_dtype(sp.get("device", args.device), mpath, dtype)
        eff_dtype_name = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}[eff_dtype]
        print(f"[LOAD] {name} | device={device} | dtype={eff_dtype_name} | protos={pending_protos}", flush=True)
        model = None
        try:
            tok = _load_tokenizer(mpath, fb)
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    str(mpath), local_files_only=True, dtype=eff_dtype, trust_remote_code=True
                ).eval()
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(
                    str(mpath), local_files_only=True, torch_dtype=eff_dtype, trust_remote_code=True
                ).eval()
            if device == "cuda":
                model = model.cuda()

            cot_max_tok = max(args.cot_max_tokens, 1024) if _is_reasoning_model(name) else args.cot_max_tokens
            for proto in pending_protos:
                t0 = time.time()
                slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{name}__{proto}")
                mdir = raw_dir / slug
                mdir.mkdir(parents=True, exist_ok=True)
                bs = args.batch_size if device == "cuda" else max(8, args.batch_size)
                metrics: dict[str, Any] = {}

                if proto in ("bare_logit", "chat_logit"):
                    is_chat = proto == "chat_logit"
                    od_r = eval_draft_logit(model, tok, device, orig_draft, bs, chat=is_chat)
                    ed_r = eval_draft_logit(model, tok, device, ext_draft, bs, chat=is_chat)
                    os_r = eval_step_logit(model, tok, device, orig_step, bs, chat=is_chat)
                    es_r = eval_step_logit(model, tok, device, ext_step, bs, chat=is_chat)
                    ms_r = eval_step_logit(model, tok, device, ms_step, bs, chat=is_chat)
                    dc_r = eval_direct_compute(model, tok, device, orig_step, bs) if not is_chat else None
                    da_r = eval_digit_probes(model, tok, device, digit_anc, bs) if not is_chat else None
                    dt_r = eval_digit_probes(model, tok, device, digit_ctrl, bs) if not is_chat else None

                    for fn, rows in (
                        ("original_draft.jsonl", od_r),
                        ("extension_draft.jsonl", ed_r),
                        ("original_step.jsonl", os_r),
                        ("extension_step.jsonl", es_r),
                        ("multistep_sixdomain.jsonl", ms_r),
                    ):
                        (mdir / fn).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
                    if dc_r is not None:
                        (mdir / "original_direct.jsonl").write_text("".join(json.dumps(x) + "\n" for x in dc_r), encoding="utf-8")
                    if da_r is not None and dt_r is not None:
                        (mdir / "digit_anchor.jsonl").write_text("".join(json.dumps(x) + "\n" for x in da_r), encoding="utf-8")
                        (mdir / "digit_control.jsonl").write_text("".join(json.dumps(x) + "\n" for x in dt_r), encoding="utf-8")

                    m_od = score_draft_suite(od_r)
                    m_ed = score_draft_suite(ed_r)
                    m_os = score_step_suite(os_r, direct_rows=dc_r)
                    m_es = score_step_suite(es_r)
                    m_ms = score_step_suite(ms_r)
                    metrics = {
                        "original_draft": m_od,
                        "extension_draft": m_ed,
                        "original_step": m_os,
                        "extension_step": m_es,
                        "multistep_sixdomain": m_ms,
                        "cross_suite_transfer": {
                            "orig_b_on_ext": apply_threshold_to_step_rows(es_r, m_os["b_star"]),
                            "ext_b_on_orig": apply_threshold_to_step_rows(os_r, m_es["b_star"]),
                            "orig_b_on_multistep": apply_threshold_to_step_rows(ms_r, m_os["b_star"]),
                        },
                    }
                    if da_r is not None and dt_r is not None:
                        metrics["digit_anchor"] = score_digit_suite(da_r)
                        metrics["digit_control"] = score_digit_suite(dt_r)

                    if args.verify_b0_parity and proto == "bare_logit" and "B0" in name:
                        assert (m_od["no_draft"], m_od["correct_draft"], m_od["wrong_draft"]) == (76, 87, 32)
                        assert (m_os["pairwise_rank"], m_os["indep_0"]) == (87, 20)
                        print("[VERIFIED] B0 exact parity (76/87/32 & 87/20) PASSED!", flush=True)

                elif proto == "chat_cot":
                    # Balanced CoT subset: full orig_draft (96x3), full orig_step (100 pairs), 60 multistep pairs (10/domain)
                    ms_sub = [r for r in ms_step if r["template"] < 2]  # 6 domains x 2 templates x 5 = 60 pairs = 120 prompts
                    od_c = eval_cot_generation(model, tok, device, orig_draft, "prompt", "tf", bs, cot_max_tok)
                    os_c = eval_cot_generation(model, tok, device, orig_step, "text", "yn", bs, cot_max_tok)
                    ms_c = eval_cot_generation(model, tok, device, ms_sub, "text", "yn", bs, cot_max_tok)
                    for fn, rows in (
                        ("cot_original_draft.jsonl", od_c),
                        ("cot_original_step.jsonl", os_c),
                        ("cot_multistep_60pairs.jsonl", ms_c),
                    ):
                        (mdir / fn).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
                    metrics = {
                        "original_draft": score_draft_suite(od_c),
                        "original_step": score_step_suite(os_c),
                        "multistep_sixdomain": score_step_suite(ms_c),
                    }

                elapsed = time.time() - t0
                clean_m = {k: ({sk: sv for sk, sv in v.items() if not sk.startswith("_")} if isinstance(v, dict) else v) for k, v in metrics.items()}
                (mdir / "metrics.json").write_text(json.dumps(clean_m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                meta = {"name": name, "group": group, "protocol": proto, "path": str(mpath), "dtype": eff_dtype_name, "device": device, "elapsed_s": elapsed}
                (mdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                all_results.append({**meta, "metrics": clean_m})
                print(f"[DONE] {name} [{proto}] ({elapsed:.1f}s)", flush=True)
                write_leaderboards(out_dir, all_results)
        except Exception:
            tb = traceback.format_exc()
            print(f"[ERROR] {name} failed — logged to errors.log, continuing:\n{tb}", flush=True)
            with (out_dir / "errors.log").open("a", encoding="utf-8") as ef:
                ef.write(f"=== {name} ===\n{tb}\n")
        finally:
            if model is not None:
                del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"\n[COMPLETE] All results written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
