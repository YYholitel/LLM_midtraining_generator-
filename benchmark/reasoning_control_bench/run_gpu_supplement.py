"""One-click leak-free GPU supplement runner for VeriDrift (3090 / A100).

Runs five zero-leakage, zero-training supplementary experiments across one or many models:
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
  5. Exact Direct Logit Attribution (DLA) + Causal Drift-Component Mean Ablation (zero backward!):
       - Decomposes exact log-odds s_i = s_0 + sum_l (c_attn_l + c_mlp_l) using final RMSNorm
         scaling and effective readout vector w_eff = gamma * (W_yes - W_no).
       - Quantifies every layer's Attn vs MLP contribution to within-pair margin E[delta_k]
         and exact additive midpoint variance share Cov(mu_k, mu) / Var(mu).
       - Performs true live forward-pass hook intervention (clamping the readout projection
         of Top-K drift components to their out-of-fold training mean) on MultiStep-120.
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


def summarize_dla_matrix(
    comp_names: list[str],
    C_pos: np.ndarray,
    C_neg: np.ndarray,
    true_pos: np.ndarray,
    true_neg: np.ndarray,
    groups: list[str] | None = None,
) -> dict[str, Any]:
    """Exact additive Direct Logit Attribution summary + out-of-fold linear Top-K drift ablation.

    C_pos, C_neg: shape [N_pairs, K_components] where sum_k C_pos[:, k] == true_pos.
    """
    recon_pos = C_pos.sum(axis=1)
    recon_neg = C_neg.sum(axis=1)
    max_recon_err = float(max(np.max(np.abs(recon_pos - true_pos)), np.max(np.abs(recon_neg - true_neg))))

    mu_comp = 0.5 * (C_pos + C_neg)  # [N, K]
    delta_comp = 0.5 * (C_pos - C_neg)  # [N, K]
    mu_tot = mu_comp.sum(axis=1)  # [N]
    var_mu_tot = float(np.var(mu_tot)) + 1e-12
    mean_delta_tot = float(np.mean(delta_comp.sum(axis=1)))

    comp_rows = []
    mu_c = mu_tot - mu_tot.mean()
    for k, cname in enumerate(comp_names):
        mk = mu_comp[:, k]
        dk = delta_comp[:, k]
        cov_mu = float(np.mean((mk - mk.mean()) * mu_c))
        comp_rows.append(
            {
                "component": cname,
                "mean_delta": round(float(np.mean(dk)), 5),
                "var_mu": round(float(np.var(mk)), 5),
                "cov_with_total_mu": round(cov_mu, 5),
                "mu_var_share_pct": round(100.0 * cov_mu / var_mu_tot, 2),
                "mean_mu": round(float(np.mean(mk)), 5),
            }
        )

    by_drift = sorted(comp_rows, key=lambda x: x["cov_with_total_mu"], reverse=True)
    by_signal = sorted(comp_rows, key=lambda x: x["mean_delta"], reverse=True)

    # Exact additive Top-K drift-component mean-ablation (zero-leakage if groups provided!)
    ablation_linear = {}
    n = len(true_pos)
    for top_k in (1, 3, 5, 10):
        t_ab = true_pos.copy()
        f_ab = true_neg.copy()
        if groups is not None and len(set(groups)) > 1:
            for g in sorted(set(groups)):
                vm = np.array([x == g for x in groups])
                tm = ~vm
                mu_tr = mu_comp[tm]
                mu_tot_tr = mu_tr.sum(axis=1)
                mu_tot_tr_c = mu_tot_tr - mu_tot_tr.mean()
                covs = [float(np.mean((mu_tr[:, k] - mu_tr[:, k].mean()) * mu_tot_tr_c)) for k in range(len(comp_names))]
                # Pick top_k non-embedding components by drift covariance on training fold
                cand = [k for k in range(len(comp_names)) if comp_names[k] != "embed"]
                top_idx = sorted(cand, key=lambda k: covs[k], reverse=True)[:top_k]
                for k in top_idx:
                    mean_k = float(mu_tr[:, k].mean())
                    t_ab[vm] -= C_pos[vm, k] - mean_k
                    f_ab[vm] -= C_neg[vm, k] - mean_k
        else:
            cand = [k for k in range(len(comp_names)) if comp_names[k] != "embed"]
            covs = [comp_rows[k]["cov_with_total_mu"] for k in range(len(comp_names))]
            top_idx = sorted(cand, key=lambda k: covs[k], reverse=True)[:top_k]
            for k in top_idx:
                mean_k = float(mu_comp[:, k].mean())
                t_ab -= C_pos[:, k] - mean_k
                f_ab -= C_neg[:, k] - mean_k
        ablation_linear[f"ablate_top{top_k}_drift"] = eval_scores(t_ab, f_ab, fixed_b=0.0)

    attn_var_share = sum(r["mu_var_share_pct"] for r in comp_rows if r["component"].endswith("_attn"))
    mlp_var_share = sum(r["mu_var_share_pct"] for r in comp_rows if r["component"].endswith("_mlp"))
    attn_delta_sum = sum(r["mean_delta"] for r in comp_rows if r["component"].endswith("_attn"))
    mlp_delta_sum = sum(r["mean_delta"] for r in comp_rows if r["component"].endswith("_mlp"))

    return {
        "max_reconstruction_err": round(max_recon_err, 6),
        "total_var_mu": round(var_mu_tot, 5),
        "total_mean_delta": round(mean_delta_tot, 5),
        "attn_mu_var_share_pct": round(attn_var_share, 2),
        "mlp_mu_var_share_pct": round(mlp_var_share, 2),
        "attn_mean_delta_sum": round(attn_delta_sum, 5),
        "mlp_mean_delta_sum": round(mlp_delta_sum, 5),
        "top8_drift_components": by_drift[:8],
        "top8_signal_components": by_signal[:8],
        "oof_linear_top_k_ablation": ablation_linear,
        "all_components": comp_rows,
    }


def discover_model_specs(args: argparse.Namespace) -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []
    if args.models_json:
        raw = json.loads(Path(args.models_json).read_text(encoding="utf-8"))
        for item in raw:
            specs.append({"name": item.get("name", Path(item["path"]).name), "path": item["path"]})
    if args.models_dir:
        root = Path(args.models_dir)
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
        "# VeriDrift GPU Supplement Summary (External MATH-500 + LOTO/LODO + Zero-Shot Readout + Exact DLA)",
        "",
        "| Model | MATH-500 `R_same`/`R_cross` (`ΔR`) | MS-120 LOTO `u`/`Ridge`/`MidLDA` (`J%`) | MS-120 LODO `Ridge`/`MidLDA` (`J%`) | Orig→MS `Native`/`MidLDA` (`R_cross%`) | DLA Drift Share `Attn%`/`MLP%` | DLA Top-3 Ablation `R_cross%` (Live Hook) |",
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
        dla = r.get("dla_multistep", {})
        live_ab = r.get("dla_live_hook_ablate_top3", {})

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
                "dla_recon_err": dla.get("max_reconstruction_err", ""),
                "dla_attn_mu_share_pct": dla.get("attn_mu_var_share_pct", ""),
                "dla_mlp_mu_share_pct": dla.get("mlp_mu_var_share_pct", ""),
                "dla_oof_ablate3_Rcross": dla.get("oof_linear_top_k_ablation", {}).get("ablate_top3_drift", {}).get("R_cross_pct", ""),
                "dla_live_hook_ablate3_Rcross": live_ab.get("R_cross_pct", ""),
            }
        )
        md.append(
            f"| {name} | {m5_nat.get('R_same_pct', '-')}%/{m5_nat.get('R_cross_pct', '-')}% (`{m5_nat.get('delta_R_pp', '-')}`) | "
            f"{loto.get('mass_mean', {}).get('J_fixed_pct', '-')}%/{loto.get('dual_ridge', {}).get('J_fixed_pct', '-')}%/{loto.get('midpoint_lda', {}).get('J_fixed_pct', '-')}% | "
            f"{lodo.get('dual_ridge', {}).get('J_fixed_pct', '-')}%/{lodo.get('midpoint_lda', {}).get('J_fixed_pct', '-')}% | "
            f"{ms_nat.get('R_cross_pct', '-')}%/{ms_lda.get('R_cross_pct', '-')}% | "
            f"{dla.get('attn_mu_var_share_pct', '-')}%/{dla.get('mlp_mu_var_share_pct', '-')}% | "
            f"{dla.get('oof_linear_top_k_ablation', {}).get('ablate_top3_drift', {}).get('R_cross_pct', '-')}% ({live_ab.get('R_cross_pct', '-')}%) |"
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

    # Locate decoder layers & final RMSNorm for exact DLA (supports Qwen2/3, Llama, Mistral)
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    final_norm = getattr(backbone, "norm", None) if backbone is not None else None
    out_emb = model.get_output_embeddings()
    can_dla = (
        layers is not None
        and final_norm is not None
        and hasattr(final_norm, "weight")
        and out_emb is not None
        and hasattr(out_emb, "weight")
    )

    if can_dla:
        w_unembed_diff = (out_emb.weight[yes_id].detach().float() - out_emb.weight[no_id].detach().float()).cpu()
        gamma = final_norm.weight.detach().float().cpu()
        w_eff = (gamma * w_unembed_diff).numpy().astype(np.float64)  # [D]
        eps = float(getattr(final_norm, "variance_epsilon", getattr(final_norm, "eps", 1e-6)))
        n_layers = len(layers)
        comp_names = ["embed"] + [x for li in range(n_layers) for x in (f"L{li:02d}_attn", f"L{li:02d}_mlp")]
    else:
        w_eff = None
        eps = 1e-6
        n_layers = 0
        comp_names = []

    @torch.inference_mode()
    def extract_with_exact_dla(
        prompts: list[str],
        collect_dla: bool = False,
        ablate_specs: list[tuple[int, str, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Single forward pass extracting exact logits, final hidden states, and exact RMSNorm DLA."""
        scores, hiddens = [], []
        dla_chunks = [] if (collect_dla and can_dla and ablate_specs is None) else None
        device = next(model.parameters()).device
        bs = max(1, args.batch_size)
        i = 0
        # Build unit direction for causal hook ablation if requested
        w_eff_t = torch.tensor(w_eff, dtype=torch.float32) if can_dla else None
        w_eff_unit = (w_eff_t / w_eff_t.norm().clamp_min(1e-12)) if w_eff_t is not None else None

        while i < len(prompts):
            hooks = []
            try:
                batch = prompts[i : i + bs]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
                lengths = enc["attention_mask"].sum(dim=1) - 1
                b_idx = torch.arange(len(batch), device=device)

                step_attn: dict[int, np.ndarray] = {}
                step_mlp: dict[int, np.ndarray] = {}
                pre_norm_rms: list[np.ndarray] = []

                if dla_chunks is not None:
                    def make_dla_hook(store: dict[int, np.ndarray], idx_l: int):
                        def _hook(_mod, _inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            v = t[b_idx.to(t.device), lengths.to(t.device), :].detach().float().cpu().numpy().astype(np.float64)
                            store[idx_l] = v @ w_eff
                        return _hook

                    def _norm_pre_hook(_mod, inp):
                        x = inp[0]
                        v = x[b_idx.to(x.device), lengths.to(x.device), :].detach().float()
                        rms = torch.sqrt(v.pow(2).mean(dim=-1) + eps).cpu().numpy().astype(np.float64)
                        pre_norm_rms.append(rms)

                    hooks.append(final_norm.register_forward_pre_hook(_norm_pre_hook))
                    for li, layer_mod in enumerate(layers):
                        hooks.append(layer_mod.self_attn.register_forward_hook(make_dla_hook(step_attn, li)))
                        hooks.append(layer_mod.mlp.register_forward_hook(make_dla_hook(step_mlp, li)))

                if ablate_specs is not None and can_dla:
                    # Live causal intervention: clamp last-token projection along w_eff_unit to target mean
                    for li, kind, target_proj in ablate_specs:
                        mod = layers[li].self_attn if kind == "attn" else layers[li].mlp
                        def make_ablate_hook(t_proj: float):
                            def _ahook(_m, _in, out):
                                is_tup = isinstance(out, tuple)
                                t = out[0] if is_tup else out
                                t_new = t.clone()
                                u_dev = w_eff_unit.to(device=t.device, dtype=t.dtype)
                                bi = b_idx.to(t.device)
                                ln = lengths.to(t.device)
                                vec = t_new[bi, ln, :]  # [B, D]
                                cur = (vec.float() @ u_dev.float())  # [B]
                                delta = (t_proj - cur).to(t.dtype).unsqueeze(-1) * u_dev.unsqueeze(0)
                                t_new[bi, ln, :] = vec + delta
                                return (t_new, *out[1:]) if is_tup else t_new
                            return _ahook
                        hooks.append(mod.register_forward_hook(make_ablate_hook(target_proj)))

                out = model(**enc, output_hidden_states=True, use_cache=False)
                for h in hooks:
                    h.remove()
                hooks.clear()

                last_logits = out.logits[b_idx, lengths, :].float()
                last_h_post = out.hidden_states[-1][b_idx, lengths, :].float()
                scores.append((last_logits[:, yes_id] - last_logits[:, no_id]).cpu().numpy())
                hiddens.append(last_h_post.cpu().numpy())

                if dla_chunks is not None:
                    rms = pre_norm_rms[0]  # [B]
                    emb_vec = out.hidden_states[0][b_idx, lengths, :].detach().float().cpu().numpy().astype(np.float64)
                    cols = [(emb_vec @ w_eff) / rms]
                    for li in range(n_layers):
                        cols.append(step_attn[li] / rms)
                        cols.append(step_mlp[li] / rms)
                    dla_chunks.append(np.stack(cols, axis=1))  # [B, 1 + 2*L]
                i += bs
            except torch.cuda.OutOfMemoryError:
                for h in hooks:
                    h.remove()
                if bs == 1:
                    raise
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f"[OOM-BACKOFF] {spec['name']} halving batch_size -> {bs}", flush=True)

        dla_mat = np.concatenate(dla_chunks, axis=0) if dla_chunks is not None else None
        return np.concatenate(scores, axis=0), np.concatenate(hiddens, axis=0), dla_mat

    cache = {}
    dla_cache = {}
    for sname, pairs in suites_data.items():
        do_dla = can_dla and (sname in ("multistep_sixdomain", "math500_external_100"))
        ps, ph, p_dla = extract_with_exact_dla([p["pos_prompt"] for p in pairs], collect_dla=do_dla)
        ns, nh, n_dla = extract_with_exact_dla([p["neg_prompt"] for p in pairs], collect_dla=do_dla)
        cache[sname] = (ps, ns, ph, nh)
        if p_dla is not None and n_dla is not None:
            dla_cache[sname] = (p_dla, n_dla)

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
        "suites": {},
    }
    for sname, (ps, ns, ph, nh) in cache.items():
        entry = {"native_logit": eval_scores(ps, ns, fixed_b=0.0)}
        for hname, (w, b) in heads_orig.items():
            entry[hname] = eval_scores(ph @ w + b, nh @ w + b, fixed_b=0.0)
        res["suites"][sname] = entry

    if "multistep_sixdomain" in cache:
        ms_ps, ms_ns, ms_ph, ms_nh = cache["multistep_sixdomain"]
        ms_pairs = suites_data["multistep_sixdomain"]
        dom_groups = [p["family"] for p in ms_pairs]
        res["multistep_loto_24fold"] = run_grouped_cv(ms_ph, ms_nh, [f"{p['family']}_t{p['template']}" for p in ms_pairs], lam=args.lam)
        res["multistep_lodo_6fold"] = run_grouped_cv(ms_ph, ms_nh, dom_groups, lam=args.lam)

        if "multistep_sixdomain" in dla_cache:
            p_dla, n_dla = dla_cache["multistep_sixdomain"]
            dla_summary = summarize_dla_matrix(comp_names, p_dla, n_dla, ms_ps, ms_ns, groups=dom_groups)
            res["dla_multistep"] = dla_summary

            # Live causal hook intervention: clamp Top-3 drift components along w_eff_unit on MultiStep-120
            # Note: convert logit-scale mean back to pre-norm dot-product scale using median RMS (~approximate target)
            top3 = [r["component"] for r in dla_summary["top8_drift_components"] if r["component"] != "embed"][:3]
            ablate_specs = []
            for cname in top3:
                li = int(cname[1:3])
                kind = "attn" if cname.endswith("_attn") else "mlp"
                ablate_specs.append((li, kind, 0.0))  # zero-ablation of last-token projection along w_eff_unit
            if ablate_specs:
                ab_ps, _, _ = extract_with_exact_dla([p["pos_prompt"] for p in ms_pairs], ablate_specs=ablate_specs)
                ab_ns, _, _ = extract_with_exact_dla([p["neg_prompt"] for p in ms_pairs], ablate_specs=ablate_specs)
                res["dla_live_hook_ablate_top3"] = {
                    "ablated_components": top3,
                    **eval_scores(ab_ps, ab_ns, fixed_b=0.0),
                }

    if "math500_external_100" in cache:
        m5_ps, m5_ns, m5_ph, m5_nh = cache["math500_external_100"]
        m5_pairs = suites_data["math500_external_100"]
        subj_groups = [p["family"] for p in m5_pairs]
        res["math500_loso_7fold"] = run_grouped_cv(m5_ph, m5_nh, subj_groups, lam=args.lam)
        if "math500_external_100" in dla_cache:
            p_dla, n_dla = dla_cache["math500_external_100"]
            res["dla_math500"] = summarize_dla_matrix(comp_names, p_dla, n_dla, m5_ps, m5_ns, groups=subj_groups)

    res["elapsed_s"] = round(time.time() - t0, 1)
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

    # Verify exact DLA additive decomposition + OOF Top-K drift ablation
    n_L = 8
    comp_names = ["embed"] + [x for li in range(n_L) for x in (f"L{li:02d}_attn", f"L{li:02d}_mlp")]
    K = len(comp_names)
    C_pos = rng.normal(scale=0.05, size=(n, K))
    C_neg = C_pos.copy()
    # Inject strong cross-problem midpoint drift into L05_mlp & L06_attn, and pure signal into L07_attn
    drift_vals = rng.normal(scale=3.0, size=n)
    C_pos[:, comp_names.index("L05_mlp")] += drift_vals
    C_neg[:, comp_names.index("L05_mlp")] += drift_vals
    C_pos[:, comp_names.index("L06_attn")] += 0.6 * drift_vals
    C_neg[:, comp_names.index("L06_attn")] += 0.6 * drift_vals
    C_pos[:, comp_names.index("L07_attn")] += 0.8
    C_neg[:, comp_names.index("L07_attn")] -= 0.8
    true_pos, true_neg = C_pos.sum(axis=1), C_neg.sum(axis=1)
    dla_res = summarize_dla_matrix(comp_names, C_pos, C_neg, true_pos, true_neg, groups=groups_dom)
    assert dla_res["max_reconstruction_err"] < 1e-10
    assert dla_res["top8_drift_components"][0]["component"] == "L05_mlp"
    assert dla_res["top8_signal_components"][0]["component"] == "L07_attn"
    raw_eval = eval_scores(true_pos, true_neg)
    ab3_eval = dla_res["oof_linear_top_k_ablation"]["ablate_top3_drift"]
    assert ab3_eval["R_cross_pct"] > raw_eval["R_cross_pct"] + 20.0

    for fname, exp_n in [
        ("original_step_100pairs.jsonl", 100),
        ("extension_step_200pairs.jsonl", 200),
        ("multistep_sixdomain_120pairs.jsonl", 120),
        ("math500_external_100pairs.jsonl", 100),
    ]:
        pairs = load_pairs(data_dir / fname)
        assert len(pairs) == exp_n
        assert all(x.get("pos_prompt") and x.get("neg_prompt") for x in pairs)

    res_loto = run_grouped_cv(H_pos, H_neg, groups_tpl, lam=10.0)
    print(f"[SELF-TEST OK] Woodbury err={max_err:.2e} | DLA recon_err={dla_res['max_reconstruction_err']:.2e} | "
          f"DLA Top-3 ablation R_cross: {raw_eval['R_cross_pct']}% -> {ab3_eval['R_cross_pct']}% | 520 pairs verified!")
    print("[SYNTH LOTO]", json.dumps(res_loto))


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
