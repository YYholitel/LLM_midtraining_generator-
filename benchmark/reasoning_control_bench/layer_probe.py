"""Stage 3: Mechanistic Layer-Wise Geometry & Cross-Item Drift Probing.

Extracts last-token residual stream activations h_l(x_i, y^+) and h_l(x_i, y^-) across all layers
0..L on original_step (100 pairs) and multistep_sixdomain (120 pairs) in a single batched pass.

Uses pure PyTorch (zero sklearn dependency) 5-fold pair-grouped CV to measure at every layer l:
  - global_rank_cv      : 5-fold CV pairwise ranking of global Ridge linear probe
  - global_indep_cv     : 5-fold CV simultaneous accept+reject of global Ridge linear probe
  - diff_dir_rank_cv    : 5-fold CV ranking along pure within-pair difference direction E[h^+ - h^-]
  - diff_dir_calib_cv   : 5-fold CV simultaneous accept+reject along E[h^+ - h^-] with trained scalar threshold
  - diff_dir_icc_mu     : exact ICC = Var(mu_l) / (Var(mu_l) + Var(delta_l)) along correctness direction
  - cos_unembed         : cosine similarity between layer correctness direction and (W_yes - W_no)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from datasets import load_jsonl, verify_data_integrity
from metrics import _best_scalar_threshold
from run_eval import _load_tokenizer, _pick_device_and_dtype, _resolve_dtype, _token_ids, discover_models


@torch.inference_mode()
def extract_all_layer_hidden_states(
    model: Any, tok: Any, device: str, prompts: list[str], batch_size: int
) -> list[torch.Tensor]:
    """Returns list of length (n_layers + 1), each tensor of shape [N, hidden_dim] in float32 on CPU."""
    per_layer_chunks: list[list[torch.Tensor]] | None = None
    bs = max(1, batch_size)
    i = 0
    while i < len(prompts):
        try:
            z = tok(prompts[i : i + bs], padding=True, return_tensors="pt").to(device)
            out = model(**z, use_cache=False, output_hidden_states=True)
            hs = out.hidden_states  # tuple of (n_layers + 1) tensors [B, T, D]
            if per_layer_chunks is None:
                per_layer_chunks = [[] for _ in range(len(hs))]
            for li, h in enumerate(hs):
                per_layer_chunks[li].append(h[:, -1, :].float().cpu())
            i += bs
        except torch.cuda.OutOfMemoryError:
            if device != "cuda" or bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"[STAGE3 OOM-BACKOFF] Halving hidden-state batch_size -> {bs}", flush=True)
    assert per_layer_chunks is not None
    return [torch.cat(chunks, dim=0) for chunks in per_layer_chunks]


def _get_unembed_yes_minus_no(model: Any, tok: Any) -> torch.Tensor | None:
    out_emb = model.get_output_embeddings()
    if out_emb is None or not hasattr(out_emb, "weight"):
        return None
    w = out_emb.weight.detach().float().cpu()
    pos_ids = _token_ids(tok, [" yes", " Yes", "yes", "Yes"])[:2]
    neg_ids = _token_ids(tok, [" no", " No", "no", "No"])[:2]
    v = w[pos_ids].mean(dim=0) - w[neg_ids].mean(dim=0)
    return v / v.norm().clamp_min(1e-12)


def probe_layer_pair_geometry(
    H: torch.Tensor,
    pos_idx: list[int],
    neg_idx: list[int],
    unembed_dir: torch.Tensor | None = None,
    ridge_lambda: float = 10.0,
) -> dict[str, float]:
    """5-fold pair-grouped CV on a single layer matrix H [2*N_pairs, D]."""
    n_pairs = len(pos_idx)
    H_pos = H[pos_idx].double()  # [N, D]
    H_neg = H[neg_idx].double()  # [N, D]

    rng = random.Random(42)
    order = list(range(n_pairs))
    rng.shuffle(order)
    fold_size = max(1, n_pairs // 5)

    g_rank = g_indep = 0
    d_rank = d_indep = 0
    all_t_proj: list[float] = []
    all_f_proj: list[float] = []

    for fold in range(5):
        lo = fold * fold_size
        hi = n_pairs if fold == 4 else (fold + 1) * fold_size
        val_ids = set(order[lo:hi])
        trn_ids = [i for i in range(n_pairs) if i not in val_ids]
        val_list = sorted(val_ids)

        # 1. Global Ridge Linear Probe on raw (H_pos -> +1, H_neg -> -1) with intercept
        X_trn = torch.cat([H_pos[trn_ids], H_neg[trn_ids]], dim=0)  # [2*M, D]
        y_trn = torch.cat([torch.ones(len(trn_ids)), -torch.ones(len(trn_ids))]).double()
        # Standardize feature scale via training mean/norm for numerical stability
        mu_x = X_trn.mean(dim=0, keepdim=True)
        Xc = X_trn - mu_x
        # Dual ridge trick: when 2*M < D, solve (Xc Xc^T + lam I) alpha = y, w = Xc^T alpha (O(M^3), <2ms!)
        K = Xc @ Xc.T + ridge_lambda * torch.eye(Xc.shape[0], dtype=torch.float64)
        alpha = torch.linalg.solve(K, y_trn)
        w_global = Xc.T @ alpha  # [D]

        t_val_g = ((H_pos[val_list] - mu_x) @ w_global).tolist()
        f_val_g = ((H_neg[val_list] - mu_x) @ w_global).tolist()
        g_rank += sum(1 for t, f in zip(t_val_g, f_val_g) if t > f)
        g_indep += sum(1 for t, f in zip(t_val_g, f_val_g) if t > 0.0 and f < 0.0)

        # 2. Pure Within-Pair Difference Direction u = unit(mean(H_pos - H_neg))
        diff_trn = H_pos[trn_ids] - H_neg[trn_ids]
        u = diff_trn.mean(dim=0)
        u = u / u.norm().clamp_min(1e-12)

        t_trn_d = (H_pos[trn_ids] @ u).tolist()
        f_trn_d = (H_neg[trn_ids] @ u).tolist()
        b_trn, _ = _best_scalar_threshold(t_trn_d, f_trn_d)

        t_val_d = (H_pos[val_list] @ u).tolist()
        f_val_d = (H_neg[val_list] @ u).tolist()
        d_rank += sum(1 for t, f in zip(t_val_d, f_val_d) if t > f)
        d_indep += sum(1 for t, f in zip(t_val_d, f_val_d) if t > b_trn and f < b_trn)
        all_t_proj.extend(t_val_d)
        all_f_proj.extend(f_val_d)

    # Full-set direction ICC & cosine alignment with unembedding head
    u_full = (H_pos - H_neg).mean(dim=0)
    u_full = u_full / u_full.norm().clamp_min(1e-12)
    t_full = (H_pos @ u_full).tolist()
    f_full = (H_neg @ u_full).tolist()
    mus = [0.5 * (t + f) for t, f in zip(t_full, f_full)]
    deltas = [0.5 * (t - f) for t, f in zip(t_full, f_full)]
    var_mu = float(torch.tensor(mus, dtype=torch.float64).var(unbiased=False))
    var_delta = float(torch.tensor(deltas, dtype=torch.float64).var(unbiased=False))
    icc_mu = var_mu / max(1e-12, var_mu + var_delta)
    snr = (sum(deltas) / max(1, len(deltas))) / max(1e-8, var_mu**0.5)

    cos_u = 0.0
    if unembed_dir is not None and unembed_dir.shape[0] == u_full.shape[0]:
        cos_u = float((u_full.float() @ unembed_dir.float()).item())

    return {
        "n_pairs": n_pairs,
        "global_rank_cv_pct": round(100.0 * g_rank / max(1, n_pairs), 2),
        "global_indep_cv_pct": round(100.0 * g_indep / max(1, n_pairs), 2),
        "diff_dir_rank_cv_pct": round(100.0 * d_rank / max(1, n_pairs), 2),
        "diff_dir_calib_cv_pct": round(100.0 * d_indep / max(1, n_pairs), 2),
        "diff_dir_icc_mu": round(icc_mu, 4),
        "diff_dir_snr": round(snr, 4),
        "cos_unembed": round(cos_u, 4),
    }


def _pair_indices(cases: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
    by_pid: dict[str, dict[bool, int]] = defaultdict(dict)
    for idx, c in enumerate(cases):
        by_pid[str(c["pair_id"])][bool(c["truth"])] = idx
    pos_idx, neg_idx = [], []
    for pid in sorted(by_pid):
        pos_idx.append(by_pid[pid][True])
        neg_idx.append(by_pid[pid][False])
    return pos_idx, neg_idx


def write_layer_summaries(out_dir: Path, results: list[dict[str, Any]]) -> None:
    (out_dir / "layer_probe_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    csv_rows = []
    md = [
        "# Stage 3: Mechanistic Layer-Wise Correctness vs. Cross-Item Drift Probing",
        "",
        "| Model | Suite | Best Layer (Rank) | Peak Diff-Rank CV% | Peak Global-Indep CV% | Final Layer Diff-Rank% | Final Layer Global-Indep% | Final Layer ICC(mu) | Final Cos(Unembed) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for sname, layers in r["suites"].items():
            best_l = max(layers, key=lambda x: x["diff_dir_rank_cv_pct"])
            best_indep = max(layers, key=lambda x: x["global_indep_cv_pct"])
            last_l = layers[-1]
            md.append(
                f"| {r['name']} | `{sname}` | L{best_l['layer']}/{len(layers)-1} | "
                f"{best_l['diff_dir_rank_cv_pct']:.1f}% | {best_indep['global_indep_cv_pct']:.1f}% (L{best_indep['layer']}) | "
                f"{last_l['diff_dir_rank_cv_pct']:.1f}% | {last_l['global_indep_cv_pct']:.1f}% | "
                f"{last_l['diff_dir_icc_mu']:.3f} | {last_l['cos_unembed']:+.3f} |"
            )
            for lrec in layers:
                csv_rows.append({"model": r["name"], "suite": sname, **lrec})
    (out_dir / "layer_probe_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if csv_rows:
        with (out_dir / "layer_probe_curves.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: Mechanistic Layer-Wise Geometry & Probing")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--auto-discover", type=Path)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--fallback-tokenizer", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results_a100/stage3_layer_probe"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_dir = args.data_dir or (here / "data")
    verify_data_integrity(data_dir)
    suites = {
        "original_step": load_jsonl(data_dir / "original_step_100pairs.jsonl"),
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
        done_path = raw_dir / f"{slug}.json"
        if args.resume and done_path.exists():
            all_results.append(json.loads(done_path.read_text(encoding="utf-8")))
            print(f"[STAGE3 CACHED] {name}", flush=True)
            continue
        if not mpath.exists():
            print(f"[STAGE3 SKIP] Missing {mpath}", flush=True)
            continue

        t0 = time.time()
        device, eff_dtype = _pick_device_and_dtype(sp.get("device", args.device), mpath, dtype)
        eff_dtype_name = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}[eff_dtype]
        fb = Path(sp["fallback_tokenizer"]) if sp.get("fallback_tokenizer") else args.fallback_tokenizer
        print(f"[STAGE3 LOAD] {name} | device={device} | dtype={eff_dtype_name}", flush=True)
        model = None
        try:
            tok = _load_tokenizer(mpath, fb)
            try:
                model = AutoModelForCausalLM.from_pretrained(str(mpath), local_files_only=True, dtype=eff_dtype, trust_remote_code=True).eval()
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(str(mpath), local_files_only=True, torch_dtype=eff_dtype, trust_remote_code=True).eval()
            if device == "cuda":
                model = model.cuda()

            unembed_dir = _get_unembed_yes_minus_no(model, tok)
            suite_out: dict[str, list[dict[str, Any]]] = {}
            for sname, cases in suites.items():
                pos_idx, neg_idx = _pair_indices(cases)
                layer_mats = extract_all_layer_hidden_states(model, tok, device, [c["text"] for c in cases], args.batch_size)
                curves = []
                for li, H in enumerate(layer_mats):
                    metrics_l = probe_layer_pair_geometry(H, pos_idx, neg_idx, unembed_dir=unembed_dir)
                    curves.append({"layer": li, **metrics_l})
                suite_out[sname] = curves

            rec = {
                "name": name,
                "group": sp.get("group", "Default"),
                "dtype": eff_dtype_name,
                "n_layers": len(next(iter(suite_out.values()))) - 1,
                "elapsed_s": round(time.time() - t0, 1),
                "suites": suite_out,
            }
            done_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            all_results.append(rec)
            write_layer_summaries(out_dir, all_results)
            print(f"[STAGE3 DONE] {name} ({rec['elapsed_s']}s)", flush=True)
        except Exception:
            tb = traceback.format_exc()
            print(f"[STAGE3 ERROR] {name} failed — logged to errors.log, continuing:\n{tb}", flush=True)
            with (out_dir / "errors.log").open("a", encoding="utf-8") as ef:
                ef.write(f"=== {name} ===\n{tb}\n")
        finally:
            if model is not None:
                del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"[STAGE3 COMPLETE] Wrote layer probe curves to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
