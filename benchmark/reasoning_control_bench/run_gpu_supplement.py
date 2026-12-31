"""One-click leak-free GPU supplement runner for VeriDrift (3090 / A100).

Runs four zero-leakage, zero-training supplementary experiments across one or many models:
  1. External real-problem verification on frozen MATH-500-100 (R_same vs R_cross, J(0), C*).
  2. Strict zero-template-overlap probes:
       - 24-fold Leave-One-Template-Out (LOTO) on MultiStep-120
       - 6-fold Leave-One-Domain-Out (LODO) on MultiStep-120
       - 7-fold Leave-One-Subject-Out (LOSO) on MATH-500-100
  3. Three linear readout heads compared head-to-head:
       - Mass-Mean u = mean(h^+ - h^-)
       - Dual-Ridge w_ridge
       - Midpoint-Whitened LDA w_mid = (Cov(h_mid) + lam * I)^{-1} u (exact Woodbury solver)
  4. Cross-suite ZERO-SHOT readout replacement:
       Fit u, w_ridge, and w_mid strictly on Original-100, then replace (W_yes - W_no)
       zero-shot on Extension-200, MultiStep-120, and MATH-500-100.

Supports single model (--model), auto-discovery directory (--models-dir), or JSON manifest
(--models-json), with OOM batch halving, per-model error isolation, --resume caching,
and automatic CSV + Markdown summary generation.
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

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_pairs(jsonl_path: Path) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        pid = str(r["pair_id"])
        slot = by_id.setdefault(
            pid,
            {
                "pair_id": pid,
                "family": str(r.get("family", "")),
                "template": str(r.get("template", r.get("family", ""))),
            },
        )
        txt = r.get("prompt") or r.get("text")
        if r["truth"]:
            slot["pos_prompt"] = txt
        else:
            slot["neg_prompt"] = txt
    return [by_id[k] for k in sorted(by_id)]


def best_scalar_threshold(t: np.ndarray, f: np.ndarray) -> float:
    pts = np.unique(np.concatenate([t, f]))
    mids = np.concatenate([[pts[0] - 1.0], 0.5 * (pts[:-1] + pts[1:]), [pts[-1] + 1.0]])
    best_b, best_j = float(mids[0]), -1.0
    for b in mids:
        j = float(np.mean((t > b) & (f < b)))
        if j > best_j:
            best_j = j
            best_b = float(b)
    return best_b


def eval_scores(t: np.ndarray, f: np.ndarray, fixed_b: float = 0.0) -> dict[str, float]:
    n = len(t)
    r_same = float(np.mean((t > f).astype(float) + 0.5 * (t == f).astype(float)))
    diff = t[:, None] - f[None, :]
    win = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    np.fill_diagonal(win, 0.0)
    r_cross = float(win.sum() / max(1, n * (n - 1)))
    j_fixed = float(np.mean((t > fixed_b) & (f < fixed_b)))
    b_oracle = best_scalar_threshold(t, f)
    j_oracle = float(np.mean((t > b_oracle) & (f < b_oracle)))
    return {
        "n_pairs": n,
        "R_same_pct": round(r_same * 100, 2),
        "R_cross_pct": round(r_cross * 100, 2),
        "delta_R_pp": round((r_same - r_cross) * 100, 2),
        "J_fixed_pct": round(j_fixed * 100, 2),
        "J_oracle_pct": round(j_oracle * 100, 2),
    }


def fit_mass_mean(H_pos: np.ndarray, H_neg: np.ndarray) -> tuple[np.ndarray, float]:
    u = (H_pos - H_neg).mean(axis=0).astype(np.float64)
    u = u / (np.linalg.norm(u) + 1e-12)
    b = best_scalar_threshold(H_pos @ u, H_neg @ u)
    return u, -b


def fit_dual_ridge(H_pos: np.ndarray, H_neg: np.ndarray, lam: float = 10.0) -> tuple[np.ndarray, float]:
    X = np.vstack([H_pos, H_neg]).astype(np.float64)
    y = np.concatenate([np.ones(len(H_pos)), -np.ones(len(H_neg))])
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    K = Xc @ Xc.T + lam * np.eye(len(y))
    alpha = np.linalg.solve(K, y)
    w = Xc.T @ alpha
    b = float(-(mu @ w).item())
    return w, b


def fit_midpoint_whitened_lda(H_pos: np.ndarray, H_neg: np.ndarray, lam: float = 10.0) -> tuple[np.ndarray, float]:
    """Solve w = (Cov(h_mid) + lam I)^{-1} mean(h^+ - h^-) via Woodbury identity in O(N^3)."""
    n, _ = H_pos.shape
    H_mid = 0.5 * (H_pos + H_neg).astype(np.float64)
    mu_mid = H_mid.mean(axis=0, keepdims=True)
    M = (H_mid - mu_mid) / np.sqrt(max(1, n))
    u = (H_pos - H_neg).mean(axis=0).astype(np.float64)
    Mu = M @ u
    S = lam * np.eye(n) + M @ M.T
    w = (u - M.T @ np.linalg.solve(S, Mu)) / lam
    w = w / (np.linalg.norm(w) + 1e-12)
    b = float(-(mu_mid @ w).item())
    return w, b


def run_grouped_cv(H_pos: np.ndarray, H_neg: np.ndarray, groups: list[str], lam: float = 10.0) -> dict[str, dict]:
    """Strict Leave-One-Group-Out CV (zero group/template overlap between train and test)."""
    uniq = sorted(set(groups))
    n = len(groups)
    preds = {k: (np.zeros(n), np.zeros(n)) for k in ("mass_mean", "dual_ridge", "midpoint_lda")}
    for g in uniq:
        val_mask = np.array([x == g for x in groups])
        trn_mask = ~val_mask
        assert np.any(trn_mask) and np.any(val_mask)
        Hp_tr, Hn_tr = H_pos[trn_mask], H_neg[trn_mask]
        Hp_va, Hn_va = H_pos[val_mask], H_neg[val_mask]
        for name, fn in [
            ("mass_mean", lambda a, b: fit_mass_mean(a, b)),
            ("dual_ridge", lambda a, b: fit_dual_ridge(a, b, lam=lam)),
            ("midpoint_lda", lambda a, b: fit_midpoint_whitened_lda(a, b, lam=lam)),
        ]:
            w, bias = fn(Hp_tr, Hn_tr)
            preds[name][0][val_mask] = Hp_va @ w + bias
            preds[name][1][val_mask] = Hn_va @ w + bias
    return {name: eval_scores(t, f, fixed_b=0.0) for name, (t, f) in preds.items()}


def discover_model_specs(args: argparse.Namespace) -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []
    if args.models_json:
        raw = json.loads(Path(args.models_json).read_text(encoding="utf-8"))
        for item in raw:
            specs.append({"name": item.get("name", Path(item["path"]).name), "path": item["path"]})
    if args.models_dir:
        root = Path(args.models_dir)
        # Detect HuggingFace model directories (containing config.json) up to depth 2
        seen = set()
        for cfg in sorted(root.rglob("config.json")):
            mdir = cfg.parent
            rel_depth = len(mdir.relative_to(root).parts)
            if rel_depth > 2 or mdir in seen:
                continue
            if any(part.startswith(".") for part in mdir.relative_to(root).parts):
                continue
            seen.add(mdir)
            specs.append({"name": mdir.name, "path": str(mdir)})
    if args.model:
        for m in args.model:
            if "=" in m:
                name, path = m.split("=", 1)
            else:
                name, path = Path(m).name, m
            specs.append({"name": name, "path": path})
    return specs


def write_summary(out_dir: Path, all_results: list[dict[str, Any]]) -> None:
    (out_dir / "summary_gpu_supplement.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    rows = []
    md = [
        "# VeriDrift GPU Supplement Summary (External MATH-500-100 + Leak-Free LOTO/LODO + Zero-Shot Readout)",
        "",
        "| Model | MATH-500 Native `R_same` / `R_cross` (`ΔR`) | MATH-500 `J@0` | MS-120 LOTO `u` / `Ridge` / `MidLDA` (`J_fix%`) | MS-120 LODO `Ridge` / `MidLDA` (`J_fix%`) | Orig→MS Zero-Shot `Native` / `MidLDA` (`R_cross%`) | Orig→MATH500 Zero-Shot `Native` / `MidLDA` (`R_cross%`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_results:
        name = r["name"]
        m5 = r["suites"].get("math500_external_100", {})
        ms = r["suites"].get("multistep_sixdomain", {})
        m5_nat = m5.get("native_logit", {})
        m5_lda = m5.get("zero_shot_midpoint_lda", {})
        ms_nat = ms.get("native_logit", {})
        ms_lda = ms.get("zero_shot_midpoint_lda", {})
        loto = r.get("multistep_loto_24fold", {})
        lodo = r.get("multistep_lodo_6fold", {})
        loso = r.get("math500_loso_7fold", {})

        rows.append(
            {
                "model": name,
                "math500_R_same": m5_nat.get("R_same_pct", ""),
                "math500_R_cross": m5_nat.get("R_cross_pct", ""),
                "math500_delta_R": m5_nat.get("delta_R_pp", ""),
                "math500_J0": m5_nat.get("J_fixed_pct", ""),
                "math500_J_oracle": m5_nat.get("J_oracle_pct", ""),
                "ms_loto_u_J": loto.get("mass_mean", {}).get("J_fixed_pct", ""),
                "ms_loto_ridge_J": loto.get("dual_ridge", {}).get("J_fixed_pct", ""),
                "ms_loto_midlda_J": loto.get("midpoint_lda", {}).get("J_fixed_pct", ""),
                "ms_lodo_ridge_J": lodo.get("dual_ridge", {}).get("J_fixed_pct", ""),
                "ms_lodo_midlda_J": lodo.get("midpoint_lda", {}).get("J_fixed_pct", ""),
                "math500_loso_ridge_J": loso.get("dual_ridge", {}).get("J_fixed_pct", ""),
                "math500_loso_midlda_J": loso.get("midpoint_lda", {}).get("J_fixed_pct", ""),
                "zs_orig_to_ms_native_Rcross": ms_nat.get("R_cross_pct", ""),
                "zs_orig_to_ms_midlda_Rcross": ms_lda.get("R_cross_pct", ""),
                "zs_orig_to_m5_native_Rcross": m5_nat.get("R_cross_pct", ""),
                "zs_orig_to_m5_midlda_Rcross": m5_lda.get("R_cross_pct", ""),
            }
        )
        md.append(
            f"| {name} | {m5_nat.get('R_same_pct', '-')}% / {m5_nat.get('R_cross_pct', '-')}% (`{m5_nat.get('delta_R_pp', '-')}` pp) | "
            f"{m5_nat.get('J_fixed_pct', '-')}% | "
            f"{loto.get('mass_mean', {}).get('J_fixed_pct', '-')}% / {loto.get('dual_ridge', {}).get('J_fixed_pct', '-')}% / {loto.get('midpoint_lda', {}).get('J_fixed_pct', '-')}% | "
            f"{lodo.get('dual_ridge', {}).get('J_fixed_pct', '-')}% / {lodo.get('midpoint_lda', {}).get('J_fixed_pct', '-')}% | "
            f"{ms_nat.get('R_cross_pct', '-')}% / {ms_lda.get('R_cross_pct', '-')}% | "
            f"{m5_nat.get('R_cross_pct', '-')}% / {m5_lda.get('R_cross_pct', '-')}% |"
        )
    (out_dir / "summary_gpu_supplement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if rows:
        with (out_dir / "summary_gpu_supplement.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def evaluate_one_model(spec: dict[str, str], suites_data: dict[str, list[dict]], args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(spec["path"], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    try:
        model = AutoModelForCausalLM.from_pretrained(spec["path"], dtype=dtype, device_map="auto", trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(spec["path"], torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    model.eval()

    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]

    @torch.inference_mode()
    def extract(prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        scores, hiddens = [], []
        device = next(model.parameters()).device
        bs = max(1, args.batch_size)
        i = 0
        while i < len(prompts):
            try:
                batch = prompts[i : i + bs]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
                out = model(**enc, output_hidden_states=True, use_cache=False)
                lengths = enc["attention_mask"].sum(dim=1) - 1
                b_idx = torch.arange(len(batch), device=device)
                last_logits = out.logits[b_idx, lengths, :].float()
                last_h = out.hidden_states[-1][b_idx, lengths, :].float()
                scores.append((last_logits[:, yes_id] - last_logits[:, no_id]).cpu().numpy())
                hiddens.append(last_h.cpu().numpy())
                i += bs
            except torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f"[OOM-BACKOFF] {spec['name']} halving batch_size -> {bs}", flush=True)
        return np.concatenate(scores, axis=0), np.concatenate(hiddens, axis=0)

    cache = {}
    for sname, pairs in suites_data.items():
        ps, ph = extract([p["pos_prompt"] for p in pairs])
        ns, nh = extract([p["neg_prompt"] for p in pairs])
        cache[sname] = (ps, ns, ph, nh)

    # Fit 3 readout heads STRICTLY on Original-100 for cross-suite zero-shot transfer
    _, _, orig_ph, orig_nh = cache["original_step"]
    heads_orig = {
        "zero_shot_mass_mean": fit_mass_mean(orig_ph, orig_nh),
        "zero_shot_dual_ridge": fit_dual_ridge(orig_ph, orig_nh, lam=args.lam),
        "zero_shot_midpoint_lda": fit_midpoint_whitened_lda(orig_ph, orig_nh, lam=args.lam),
    }

    res: dict[str, Any] = {
        "name": spec["name"],
        "path": spec["path"],
        "dtype": args.dtype,
        "lam": args.lam,
        "elapsed_s": round(time.time() - t0, 1),
        "suites": {},
    }
    for sname, (ps, ns, ph, nh) in cache.items():
        entry = {"native_logit": eval_scores(ps, ns, fixed_b=0.0)}
        for hname, (w, b) in heads_orig.items():
            entry[hname] = eval_scores(ph @ w + b, nh @ w + b, fixed_b=0.0)
        res["suites"][sname] = entry

    if "multistep_sixdomain" in cache:
        _, _, ms_ph, ms_nh = cache["multistep_sixdomain"]
        ms_pairs = suites_data["multistep_sixdomain"]
        res["multistep_loto_24fold"] = run_grouped_cv(ms_ph, ms_nh, [f"{p['family']}_t{p['template']}" for p in ms_pairs], lam=args.lam)
        res["multistep_lodo_6fold"] = run_grouped_cv(ms_ph, ms_nh, [p["family"] for p in ms_pairs], lam=args.lam)

    if "math500_external_100" in cache:
        _, _, m5_ph, m5_nh = cache["math500_external_100"]
        m5_pairs = suites_data["math500_external_100"]
        res["math500_loso_7fold"] = run_grouped_cv(m5_ph, m5_nh, [p["family"] for p in m5_pairs], lam=args.lam)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def self_test(data_dir: Path) -> None:
    rng = np.random.default_rng(0)
    n_templates, per_tpl, D = 24, 5, 256
    n = n_templates * per_tpl
    true_dir = rng.normal(size=D)
    true_dir /= np.linalg.norm(true_dir)
    U_nuis, _ = np.linalg.qr(rng.normal(size=(D, 4)))
    groups_tpl, groups_dom = [], []
    H_pos, H_neg = np.zeros((n, D)), np.zeros((n, D))
    for t_i in range(n_templates):
        tpl_bias = U_nuis @ rng.normal(scale=6.0, size=4)
        for j in range(per_tpl):
            idx = t_i * per_tpl + j
            groups_tpl.append(f"t{t_i:02d}")
            groups_dom.append(f"d{t_i // 4}")
            inst_mid = tpl_bias + U_nuis @ rng.normal(scale=2.0, size=4) + rng.normal(scale=0.3, size=D)
            delta = 0.6 * (true_dir + 0.5 * U_nuis[:, 0])
            H_pos[idx] = inst_mid + delta + rng.normal(scale=0.15, size=D)
            H_neg[idx] = inst_mid - delta + rng.normal(scale=0.15, size=D)

    w_wood, _ = fit_midpoint_whitened_lda(H_pos, H_neg, lam=10.0)
    H_mid = 0.5 * (H_pos + H_neg)
    H_mid_c = H_mid - H_mid.mean(axis=0, keepdims=True)
    cov = (H_mid_c.T @ H_mid_c) / n
    w_dense = np.linalg.solve(cov + 10.0 * np.eye(D), (H_pos - H_neg).mean(axis=0))
    w_dense /= np.linalg.norm(w_dense)
    max_err = float(np.max(np.abs(w_wood - w_dense)))
    assert max_err < 1e-10, f"Woodbury mismatch: {max_err}"

    # Verify all 4 frozen JSONLs load cleanly
    for fname, exp_n in [
        ("original_step_100pairs.jsonl", 100),
        ("extension_step_200pairs.jsonl", 200),
        ("multistep_sixdomain_120pairs.jsonl", 120),
        ("math500_external_100pairs.jsonl", 100),
    ]:
        p = data_dir / fname
        pairs = load_pairs(p)
        assert len(pairs) == exp_n, f"{fname}: expected {exp_n}, got {len(pairs)}"
        assert all(x.get("pos_prompt") and x.get("neg_prompt") for x in pairs), f"Empty prompt in {fname}"

    res_loto = run_grouped_cv(H_pos, H_neg, groups_tpl, lam=10.0)
    res_lodo = run_grouped_cv(H_pos, H_neg, groups_dom, lam=10.0)
    print(f"[SELF-TEST OK] Woodbury max_err={max_err:.2e}; all 4 frozen suites (520 pairs) verified!")
    print("[SYNTH LOTO]", json.dumps(res_loto))
    print("[SYNTH LODO]", json.dumps(res_lodo))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", action="append", default=[], help="Model path or name=path (repeatable)")
    ap.add_argument("--models-dir", help="Directory containing HF model folders (auto-discovered)")
    ap.add_argument("--models-json", help="JSON list of {name, path} model specs (e.g. models_a100.json)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("results_gpu_supplement"))
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test(args.data_dir)
        return

    specs = discover_model_specs(args)
    if not specs:
        ap.error("Provide at least one of --model, --models-dir, or --models-json")

    suites_data = {}
    for sname, fname in [
        ("original_step", "original_step_100pairs.jsonl"),
        ("extension_step", "extension_step_200pairs.jsonl"),
        ("multistep_sixdomain", "multistep_sixdomain_120pairs.jsonl"),
        ("math500_external_100", "math500_external_100pairs.jsonl"),
    ]:
        sp = args.data_dir / fname
        if sp.exists():
            suites_data[sname] = load_pairs(sp)
            print(f"[DATA] Loaded {sname}: {len(suites_data[sname])} pairs", flush=True)

    out_dir = args.out_dir
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict[str, Any]] = []
    for sp in specs:
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in sp["name"])
        done_path = raw_dir / f"{slug}.json"
        if args.resume and done_path.exists():
            all_results.append(json.loads(done_path.read_text(encoding="utf-8")))
            print(f"[CACHED] {sp['name']}", flush=True)
            continue
        print(f"[RUN] {sp['name']} ({sp['path']})", flush=True)
        try:
            rec = evaluate_one_model(sp, suites_data, args)
            done_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            all_results.append(rec)
            write_summary(out_dir, all_results)
            print(f"[DONE] {sp['name']} ({rec['elapsed_s']}s)", flush=True)
        except Exception:
            tb = traceback.format_exc()
            print(f"[ERROR] {sp['name']} failed — logged to errors.log, continuing:\n{tb}", flush=True)
            with (out_dir / "errors.log").open("a", encoding="utf-8") as ef:
                ef.write(f"=== {sp['name']} ===\n{tb}\n")

    write_summary(out_dir, all_results)
    print(f"[COMPLETE] Evaluated {len(all_results)}/{len(specs)} models -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
