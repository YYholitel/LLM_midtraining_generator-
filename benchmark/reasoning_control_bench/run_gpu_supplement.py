"""Leak-free GPU supplement runner for VeriDrift (3090 / A100, ~15 min per model).

Implements four gold-standard, zero-leakage evaluation protocols:
  1. External real-problem verification on frozen MATH-500-100 (R_same vs R_cross, J(0), C*).
  2. Strict Leave-One-Template-Out (24-fold LOTO) & Leave-One-Domain-Out (6-fold LODO)
     probing on MultiStep-120 (ZERO template overlap between train and validation!).
  3. Midpoint-Whitened LDA probe:
       w_mid = (Cov(h_mid) + lam * I)^{-1} mean(h^+ - h^-)
     which explicitly maximizes cross-problem margin-to-midpoint SNR in residual space,
     compared against Mass-Mean (u_diff) and Dual-Ridge (w_ridge).
  4. Cross-suite ZERO-SHOT readout replacement:
     Fit u_diff, w_ridge, and w_mid strictly on Original-100, then replace (W_yes - W_no)
     zero-shot on Extension-200, MultiStep-120, and MATH-500-100.

Run `--self-test` locally on CPU to verify all linear algebra and zero-leakage folds.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_pairs(jsonl_path: Path) -> list[dict]:
    by_id: dict[str, dict] = {}
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        pid = r["pair_id"]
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
    u = (H_pos - H_neg).mean(axis=0)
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
    """Solve w = (Cov(h_mid) + lam I)^{-1} mean(h^+ - h^-) via Woodbury identity in O(N^3) time.

    Explicitly suppresses the cross-problem midpoint nuisance subspace Cov((h^+ + h^-)/2)
    while preserving within-pair correctness direction u = mean(h^+ - h^-).
    """
    n, _ = H_pos.shape
    H_mid = 0.5 * (H_pos + H_neg).astype(np.float64)
    mu_mid = H_mid.mean(axis=0, keepdims=True)
    M = (H_mid - mu_mid) / np.sqrt(max(1, n))  # [n, D], Cov(h_mid) = M^T M
    u = (H_pos - H_neg).mean(axis=0).astype(np.float64)
    # Woodbury: (M^T M + lam I)^{-1} u = (1/lam) u - (1/lam) M^T (lam I + M M^T)^{-1} (M u)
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


def self_test() -> None:
    """Offline synthetic verification of Woodbury Midpoint-LDA + LOTO/LODO zero-leakage CV."""
    rng = np.random.default_rng(0)
    n_templates, per_tpl, D = 24, 5, 256
    n = n_templates * per_tpl
    true_dir = rng.normal(size=D)
    true_dir /= np.linalg.norm(true_dir)
    # 4 shared nuisance directions (e.g. style/difficulty subspace shared across templates)
    U_nuis, _ = np.linalg.qr(rng.normal(size=(D, 4)))
    # Ensure true_dir is slightly tilted toward nuisance (realistic non-orthogonality)
    groups_tpl, groups_dom = [], []
    H_pos = np.zeros((n, D))
    H_neg = np.zeros((n, D))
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

    # Verify Woodbury exactness against dense inverse
    w_wood, _ = fit_midpoint_whitened_lda(H_pos, H_neg, lam=10.0)
    H_mid = 0.5 * (H_pos + H_neg)
    H_mid_c = H_mid - H_mid.mean(axis=0, keepdims=True)
    cov = (H_mid_c.T @ H_mid_c) / n
    w_dense = np.linalg.solve(cov + 10.0 * np.eye(D), (H_pos - H_neg).mean(axis=0))
    w_dense /= np.linalg.norm(w_dense)
    max_err = float(np.max(np.abs(w_wood - w_dense)))
    assert max_err < 1e-10, f"Woodbury mismatch: {max_err}"

    res_loto = run_grouped_cv(H_pos, H_neg, groups_tpl, lam=10.0)
    res_lodo = run_grouped_cv(H_pos, H_neg, groups_dom, lam=10.0)
    print(f"[SELF-TEST OK] Woodbury max_err={max_err:.2e}")
    print("[SYNTH LOTO]", json.dumps(res_loto, indent=2))
    print("[SYNTH LODO]", json.dumps(res_lodo, indent=2))


def run_gpu(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    model.eval()

    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]

    @torch.no_grad()
    def extract(prompts: list[str]):
        scores, hiddens = [], []
        device = next(model.parameters()).device
        for i in range(0, len(prompts), args.batch_size):
            batch = prompts[i : i + args.batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
            out = model(**enc, output_hidden_states=True, use_cache=False)
            lengths = enc["attention_mask"].sum(dim=1) - 1
            b_idx = torch.arange(len(batch), device=device)
            last_logits = out.logits[b_idx, lengths, :].float()
            last_h = out.hidden_states[-1][b_idx, lengths, :].float()
            scores.append((last_logits[:, yes_id] - last_logits[:, no_id]).cpu().numpy())
            hiddens.append(last_h.cpu().numpy())
        return np.concatenate(scores, axis=0), np.concatenate(hiddens, axis=0)

    suites = {
        "original_step": DATA_DIR / "original_step_100pairs.jsonl",
        "extension_step": DATA_DIR / "extension_step_200pairs.jsonl",
        "multistep_sixdomain": DATA_DIR / "multistep_sixdomain_120pairs.jsonl",
        "math500_external_100": DATA_DIR / "math500_external_100pairs.jsonl",
    }

    cache = {}
    pairs_meta = {}
    for sname, spath in suites.items():
        if not spath.exists():
            continue
        pairs = load_pairs(spath)
        pairs_meta[sname] = pairs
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

    results = {"model": args.model, "dtype": args.dtype, "lam": args.lam, "suites": {}}
    for sname, (ps, ns, ph, nh) in cache.items():
        entry = {"native_logit": eval_scores(ps, ns, fixed_b=0.0)}
        for hname, (w, b) in heads_orig.items():
            entry[hname] = eval_scores(ph @ w + b, nh @ w + b, fixed_b=0.0)
        results["suites"][sname] = entry

    # Strict zero-template-overlap LOTO (24-fold) and LODO (6-fold) on MultiStep-120
    if "multistep_sixdomain" in cache:
        _, _, ms_ph, ms_nh = cache["multistep_sixdomain"]
        ms_pairs = pairs_meta["multistep_sixdomain"]
        tpl_groups = [f"{p['family']}_t{p['template']}" for p in ms_pairs]
        dom_groups = [p["family"] for p in ms_pairs]
        results["multistep_loto_24fold"] = run_grouped_cv(ms_ph, ms_nh, tpl_groups, lam=args.lam)
        results["multistep_lodo_6fold"] = run_grouped_cv(ms_ph, ms_nh, dom_groups, lam=args.lam)

    # Strict Leave-One-Subject-Out (7-fold) on MATH-500-100
    if "math500_external_100" in cache:
        _, _, m5_ph, m5_nh = cache["math500_external_100"]
        subj_groups = [p["family"] for p in pairs_meta["math500_external_100"]]
        results["math500_loso_7fold"] = run_grouped_cv(m5_ph, m5_nh, subj_groups, lam=args.lam)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run CPU unit test of Woodbury Midpoint-LDA and LOTO/LODO")
    ap.add_argument("--model", help="HF model path or repo id")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--out", default="results_gpu_supplement.json")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        if not args.model:
            ap.error("--model is required unless --self-test is set")
        run_gpu(args)


if __name__ == "__main__":
    main()
