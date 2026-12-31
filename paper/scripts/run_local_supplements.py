"""Run four offline supplementary statistical and interventional analyses on frozen A100 raw logs.

Outputs:
  - paper/tables/supp_summary.json
  - paper/tables/supp_bootstrap_domains.csv
  - paper/tables/supp_midpoint_decomp.csv
  - paper/tables/supp_null_anchor_cross.csv
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RAW_S1 = REPO / "outputs" / "a100_return_20261229" / "stage1_core" / "raw"
RAW_S2 = REPO / "outputs" / "a100_return_20261229" / "stage2_mitigation" / "raw"
DATA = REPO / "benchmark" / "reasoning_control_bench" / "data"
OUT_DIR = REPO / "paper" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_pairs_from_jsonl(path: Path) -> list[dict]:
    by_pair: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        pid = r["pair_id"]
        slot = by_pair.setdefault(
            pid,
            {
                "pair_id": pid,
                "family": r.get("family", ""),
                "template": r.get("template", ""),
                "gold_answer": str(r.get("gold_answer", "")),
            },
        )
        if r["truth"]:
            slot["t"] = float(r["score"])
            if "raw_score" in r:
                slot["t_raw"] = float(r["raw_score"])
            if "null_score" in r:
                slot["a"] = float(r["null_score"])
        else:
            slot["f"] = float(r["score"])
            if "raw_score" in r:
                slot["f_raw"] = float(r["raw_score"])
            if "null_score" in r:
                slot["a_f"] = float(r["null_score"])
    pairs = [by_pair[k] for k in sorted(by_pair)]
    for p in pairs:
        assert "t" in p and "f" in p, f"Incomplete pair in {path}: {p['pair_id']}"
    return pairs


def ordering_rates(t: np.ndarray, f: np.ndarray) -> tuple[float, float]:
    n = len(t)
    same = np.mean((t > f).astype(float) + 0.5 * (t == f).astype(float))
    diff = t[:, None] - f[None, :]
    win = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    np.fill_diagonal(win, 0.0)
    cross = float(win.sum() / (n * (n - 1)))
    return float(same), cross


def paired_bootstrap_delta(t: np.ndarray, f: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(t)
    # Vectorized bootstrap resampling problems (pairs) with replacement
    # Note: for cross-problem ordering under bootstrap, compare i != j in resampled index set
    diff_mat = t[:, None] - f[None, :]
    win_mat = (diff_mat > 0).astype(np.float32) + 0.5 * (diff_mat == 0).astype(np.float32)
    same_vec = np.diag(win_mat)

    deltas = np.empty(n_boot, dtype=np.float64)
    batch = 500
    for start in range(0, n_boot, batch):
        bsz = min(batch, n_boot - start)
        idx = rng.integers(0, n, size=(bsz, n))
        # same ordering per resample
        s_rates = same_vec[idx].mean(axis=1)
        # cross ordering per resample: sum_{a != b} win_mat[idx[a], idx[b]] / (n*(n-1))
        sub = win_mat[idx[:, :, None], idx[:, None, :]]  # (bsz, n, n)
        diag_sum = same_vec[idx].sum(axis=1)
        c_rates = (sub.sum(axis=(1, 2)) - diag_sum) / (n * (n - 1))
        deltas[start : start + bsz] = (s_rates - c_rates) * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(deltas.mean()), float(lo), float(hi)


def load_prompt_lengths() -> dict[str, int]:
    lens: dict[str, list[int]] = defaultdict(list)
    p = DATA / "multistep_sixdomain_120pairs.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        txt = r.get("prompt", "") or r.get("question", "") or json.dumps(r)
        lens[r["pair_id"]].append(len(txt))
    return {k: int(round(float(np.mean(v)))) for k, v in lens.items()}


def ridge_oof_predictions(X: np.ndarray, y: np.ndarray, folds: np.ndarray, lam: float = 1e-4) -> np.ndarray:
    pred = np.zeros_like(y, dtype=np.float64)
    d = X.shape[1]
    eye = np.eye(d, dtype=np.float64)
    eye[0, 0] = 0.0  # do not regularize intercept
    for k in range(5):
        tr = folds != k
        va = folds == k
        XtX = X[tr].T @ X[tr] + lam * eye
        w = np.linalg.solve(XtX, X[tr].T @ y[tr])
        pred[va] = X[va] @ w
    return pred


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    prompt_lens = load_prompt_lengths()
    s1_dirs = sorted([d for d in RAW_S1.iterdir() if d.is_dir() and d.name.endswith("_logit")])
    assert len(s1_dirs) == 17, f"Expected 17 logit configs, found {len(s1_dirs)}"

    # =========================================================================
    # 1. Bootstrap 95% CIs + 6-Domain Stratification + Integer vs Fraction Split
    # =========================================================================
    boot_rows = []
    domain_stats: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    answer_type_stats: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    all_t_list, all_f_list = [], []

    for d in s1_dirs:
        model_slug, proto = d.name.rsplit("__", 1)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        model = meta.get("name", model_slug)
        pairs = load_pairs_from_jsonl(d / "multistep_sixdomain.jsonl")
        t = np.array([p["t"] for p in pairs])
        f = np.array([p["f"] for p in pairs])
        all_t_list.append(t)
        all_f_list.append(f)

        same, cross = ordering_rates(t, f)
        _, lo, hi = paired_bootstrap_delta(t, f, n_boot=5000, seed=42)
        boot_rows.append(
            {
                "model": model,
                "protocol": proto,
                "R_same_pct": round(same * 100, 2),
                "R_cross_pct": round(cross * 100, 2),
                "delta_pp": round((same - cross) * 100, 2),
                "ci95_lo_pp": round(lo, 2),
                "ci95_hi_pp": round(hi, 2),
                "ci_excludes_zero": lo > 0.0,
            }
        )

        # Per-domain breakdown (20 pairs per domain)
        by_dom = defaultdict(list)
        by_atype = defaultdict(list)
        for p in pairs:
            by_dom[p["family"]].append(p)
            atype = "fraction" if "/" in p["gold_answer"] else "integer"
            by_atype[atype].append(p)

        for dom, dp in sorted(by_dom.items()):
            dt = np.array([x["t"] for x in dp])
            df = np.array([x["f"] for x in dp])
            ds, dc = ordering_rates(dt, df)
            domain_stats[dom].append((ds * 100, dc * 100, (ds - dc) * 100))

        for atype, ap in sorted(by_atype.items()):
            at = np.array([x["t"] for x in ap])
            af = np.array([x["f"] for x in ap])
            as_, ac_ = ordering_rates(at, af)
            answer_type_stats[atype].append((as_ * 100, ac_ * 100, (as_ - ac_) * 100))

    # Grand paired bootstrap across 120 problems (averaging across 17 configs per resample)
    rng = np.random.default_rng(2026)
    n_boot = 5000
    n_cfg = len(all_t_list)
    n_prob = len(all_t_list[0])
    win_stack = np.zeros((n_cfg, n_prob, n_prob), dtype=np.float32)
    same_stack = np.zeros((n_cfg, n_prob), dtype=np.float32)
    for c in range(n_cfg):
        dm = all_t_list[c][:, None] - all_f_list[c][None, :]
        wm = (dm > 0).astype(np.float32) + 0.5 * (dm == 0).astype(np.float32)
        win_stack[c] = wm
        same_stack[c] = np.diag(wm)
    mean_win = win_stack.mean(axis=0)
    mean_same = same_stack.mean(axis=0)

    grand_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_prob, size=n_prob)
        s_r = mean_same[idx].mean()
        sub = mean_win[np.ix_(idx, idx)]
        c_r = (sub.sum() - mean_same[idx].sum()) / (n_prob * (n_prob - 1))
        grand_deltas[b] = (s_r - c_r) * 100.0
    grand_ci = [round(float(np.percentile(grand_deltas, 2.5)), 2), round(float(np.percentile(grand_deltas, 97.5)), 2)]

    # Per-domain bootstrap 95% CI (averaged across 17 configs)
    pairs_ref = load_pairs_from_jsonl(s1_dirs[0] / "multistep_sixdomain.jsonl")
    dom_indices = defaultdict(list)
    for i, p in enumerate(pairs_ref):
        dom_indices[p["family"]].append(i)
    domain_summary = {}
    for dom, idxs in sorted(dom_indices.items()):
        idxs_arr = np.array(idxs)
        sub_win = mean_win[np.ix_(idxs_arr, idxs_arr)]
        sub_same = mean_same[idxs_arr]
        m_n = len(idxs_arr)
        obs_s = float(sub_same.mean() * 100)
        obs_c = float(((sub_win.sum() - sub_same.sum()) / (m_n * (m_n - 1))) * 100)
        d_boot = np.empty(n_boot)
        for b in range(n_boot):
            bi = rng.integers(0, m_n, size=m_n)
            bs = sub_same[bi].mean()
            bc = (sub_win[np.ix_(bi, bi)].sum() - sub_same[bi].sum()) / (m_n * (m_n - 1))
            d_boot[b] = (bs - bc) * 100.0
        domain_summary[dom] = {
            "n_pairs": m_n,
            "R_same_pct": round(obs_s, 2),
            "R_cross_pct": round(obs_c, 2),
            "delta_pp": round(obs_s - obs_c, 2),
            "ci95_pp": [round(float(np.percentile(d_boot, 2.5)), 2), round(float(np.percentile(d_boot, 97.5)), 2)],
            "configs_positive": sum(1 for _, _, dl in domain_stats[dom] if dl > 0),
        }

    # Answer type summary
    atype_counts = {
        "integer": sum(1 for p in pairs_ref if "/" not in p["gold_answer"]),
        "fraction": sum(1 for p in pairs_ref if "/" in p["gold_answer"]),
    }
    atype_summary = {}
    for atype, vals in answer_type_stats.items():
        arr = np.array(vals)
        atype_summary[atype] = {
            "n_pairs": atype_counts[atype],
            "R_same_pct": round(float(arr[:, 0].mean()), 2),
            "R_cross_pct": round(float(arr[:, 1].mean()), 2),
            "delta_pp": round(float(arr[:, 2].mean()), 2),
            "configs_positive": int(np.sum(arr[:, 2] > 0)),
        }

    # =========================================================================
    # 2. Midpoint Variance Decomposition & Length / Domain / Template Debiasing
    # =========================================================================
    decomp_rows = []
    domains_sorted = sorted(set(p["family"] for p in pairs_ref))
    templates_sorted = sorted(set((p["family"], p["template"]) for p in pairs_ref))
    # Stratified 5-fold split: one problem from each of the 24 templates per fold!
    # Since each template has exactly 5 problems (0..4), fold = problem index mod 5 within template.
    tpl_counter = defaultdict(int)
    folds = np.zeros(len(pairs_ref), dtype=int)
    lens_vec = np.zeros(len(pairs_ref), dtype=np.float64)
    X_dom = np.zeros((len(pairs_ref), 1 + len(domains_sorted)), dtype=np.float64)
    X_tpl = np.zeros((len(pairs_ref), 1 + len(templates_sorted)), dtype=np.float64)
    X_dom[:, 0] = 1.0
    X_tpl[:, 0] = 1.0

    for i, p in enumerate(pairs_ref):
        tk = (p["family"], p["template"])
        folds[i] = tpl_counter[tk] % 5
        tpl_counter[tk] += 1
        lens_vec[i] = prompt_lens[p["pair_id"]]
        X_dom[i, 1 + domains_sorted.index(p["family"])] = 1.0
        X_tpl[i, 1 + templates_sorted.index(tk)] = 1.0

    z_len = (lens_vec - lens_vec.mean()) / (lens_vec.std() + 1e-12)
    X_len = np.column_stack([np.ones(len(pairs_ref)), z_len])
    X_len_dom = np.column_stack([X_dom, z_len])
    X_len_tpl = np.column_stack([X_tpl, z_len])

    for d in s1_dirs:
        model_slug, proto = d.name.rsplit("__", 1)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        model = meta.get("name", model_slug)
        pairs = load_pairs_from_jsonl(d / "multistep_sixdomain.jsonl")
        t = np.array([p["t"] for p in pairs])
        f = np.array([p["f"] for p in pairs])
        mu = 0.5 * (t + f)

        same_raw, cross_raw = ordering_rates(t, f)
        pred_len = ridge_oof_predictions(X_len, mu, folds, lam=1e-4)
        pred_dom = ridge_oof_predictions(X_dom, mu, folds, lam=1e-4)
        pred_tpl = ridge_oof_predictions(X_tpl, mu, folds, lam=1e-4)
        pred_all = ridge_oof_predictions(X_len_tpl, mu, folds, lam=1e-4)

        _, cross_len = ordering_rates(t - pred_len, f - pred_len)
        _, cross_dom = ordering_rates(t - pred_dom, f - pred_dom)
        _, cross_tpl = ordering_rates(t - pred_tpl, f - pred_tpl)
        _, cross_all = ordering_rates(t - pred_all, f - pred_all)

        decomp_rows.append(
            {
                "model": model,
                "protocol": proto,
                "corr_mu_len": round(pearson_r(mu, lens_vec), 3),
                "oof_r2_len": round(r2_score(mu, pred_len), 3),
                "oof_r2_dom": round(r2_score(mu, pred_dom), 3),
                "oof_r2_tpl": round(r2_score(mu, pred_tpl), 3),
                "oof_r2_len_tpl": round(r2_score(mu, pred_all), 3),
                "R_same_pct": round(same_raw * 100, 2),
                "R_cross_raw_pct": round(cross_raw * 100, 2),
                "R_cross_len_debias_pct": round(cross_len * 100, 2),
                "R_cross_dom_debias_pct": round(cross_dom * 100, 2),
                "R_cross_tpl_debias_pct": round(cross_tpl * 100, 2),
                "R_cross_full_debias_pct": round(cross_all * 100, 2),
            }
        )

    # =========================================================================
    # 3. Confound-Free Interventional Test: Null-Anchor Subtraction & 4-Shot ICL on R_cross
    # =========================================================================
    null_rows = []
    s2_models = sorted([d for d in RAW_S2.iterdir() if d.is_dir()])
    for md in s2_models:
        for suite in ["original_step", "extension_step", "multistep_sixdomain"]:
            na_path = md / f"{suite}__null_anchor_sub.jsonl"
            icl_path = md / f"{suite}__icl_4shot.jsonl"
            if not na_path.exists():
                continue
            na_pairs = load_pairs_from_jsonl(na_path)
            t_raw = np.array([p["t_raw"] for p in na_pairs])
            f_raw = np.array([p["f_raw"] for p in na_pairs])
            t_sub = np.array([p["t"] for p in na_pairs])
            f_sub = np.array([p["f"] for p in na_pairs])
            a_vec = np.array([p["a"] for p in na_pairs])
            mu_raw = 0.5 * (t_raw + f_raw)
            mu_sub = 0.5 * (t_sub + f_sub)

            rs_raw, rc_raw = ordering_rates(t_raw, f_raw)
            rs_sub, rc_sub = ordering_rates(t_sub, f_sub)
            # Sanity: subtracting identical a_i preserves R_same up to floating point precision
            assert abs(rs_raw - rs_sub) < 1e-9, f"R_same changed for {md.name} {suite}: {rs_raw} vs {rs_sub}"

            var_reduction_pct = (1.0 - float(np.var(mu_sub)) / (float(np.var(mu_raw)) + 1e-12)) * 100.0
            r_mu_a = pearson_r(mu_raw, a_vec)

            rs_icl = rc_icl = float("nan")
            if icl_path.exists():
                icl_pairs = load_pairs_from_jsonl(icl_path)
                rs_icl, rc_icl = ordering_rates(
                    np.array([p["t"] for p in icl_pairs]), np.array([p["f"] for p in icl_pairs])
                )

            null_rows.append(
                {
                    "model": md.name,
                    "suite": suite,
                    "R_same_pct": round(rs_raw * 100, 2),
                    "R_cross_raw_pct": round(rc_raw * 100, 2),
                    "R_cross_nullsub_pct": round(rc_sub * 100, 2),
                    "delta_R_cross_nullsub_pp": round((rc_sub - rc_raw) * 100, 2),
                    "corr_mu_null_anchor": round(r_mu_a, 3),
                    "mu_var_reduction_pct": round(var_reduction_pct, 1),
                    "R_same_icl_pct": round(rs_icl * 100, 2) if not math.isnan(rs_icl) else "",
                    "R_cross_icl_pct": round(rc_icl * 100, 2) if not math.isnan(rc_icl) else "",
                }
            )

    # Write CSVs
    def write_csv(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT_DIR / "supp_bootstrap_configs.csv", boot_rows)
    write_csv(OUT_DIR / "supp_midpoint_decomp.csv", decomp_rows)
    write_csv(OUT_DIR / "supp_null_anchor_cross.csv", null_rows)

    # Aggregate summary
    def mean_col(rows: list[dict], col: str) -> float:
        return round(float(np.mean([float(r[col]) for r in rows])), 2)

    null_by_suite = {}
    for suite in ["original_step", "extension_step", "multistep_sixdomain"]:
        sub = [r for r in null_rows if r["suite"] == suite]
        null_by_suite[suite] = {
            "n_models": len(sub),
            "R_same_pct": mean_col(sub, "R_same_pct"),
            "R_cross_raw_pct": mean_col(sub, "R_cross_raw_pct"),
            "R_cross_nullsub_pct": mean_col(sub, "R_cross_nullsub_pct"),
            "gain_nullsub_pp": round(float(np.mean([r["delta_R_cross_nullsub_pp"] for r in sub])), 2),
            "models_improved": sum(1 for r in sub if r["delta_R_cross_nullsub_pp"] > 0),
            "mean_corr_mu_a": round(float(np.mean([r["corr_mu_null_anchor"] for r in sub])), 3),
            "mean_mu_var_reduction_pct": round(float(np.mean([r["mu_var_reduction_pct"] for r in sub])), 1),
            "R_same_icl_pct": mean_col(sub, "R_same_icl_pct"),
            "R_cross_icl_pct": mean_col(sub, "R_cross_icl_pct"),
        }

    summary = {
        "grand_multistep_17cfg": {
            "R_same_pct": mean_col(boot_rows, "R_same_pct"),
            "R_cross_pct": mean_col(boot_rows, "R_cross_pct"),
            "delta_pp": mean_col(boot_rows, "delta_pp"),
            "bootstrap_ci95_pp": grand_ci,
            "configs_ci95_excludes_zero": sum(1 for r in boot_rows if r["ci_excludes_zero"]),
            "total_configs": len(boot_rows),
        },
        "multistep_by_domain": domain_summary,
        "multistep_by_answer_type": atype_summary,
        "midpoint_decomp_17cfg_mean": {
            "mean_abs_corr_mu_len": round(float(np.mean([abs(r["corr_mu_len"]) for r in decomp_rows])), 3),
            "mean_oof_r2_len": round(float(np.mean([r["oof_r2_len"] for r in decomp_rows])), 3),
            "mean_oof_r2_dom": round(float(np.mean([r["oof_r2_dom"] for r in decomp_rows])), 3),
            "mean_oof_r2_tpl": round(float(np.mean([r["oof_r2_tpl"] for r in decomp_rows])), 3),
            "mean_oof_r2_len_tpl": round(float(np.mean([r["oof_r2_len_tpl"] for r in decomp_rows])), 3),
            "R_same_pct": mean_col(decomp_rows, "R_same_pct"),
            "R_cross_raw_pct": mean_col(decomp_rows, "R_cross_raw_pct"),
            "R_cross_len_debias_pct": mean_col(decomp_rows, "R_cross_len_debias_pct"),
            "R_cross_dom_debias_pct": mean_col(decomp_rows, "R_cross_dom_debias_pct"),
            "R_cross_tpl_debias_pct": mean_col(decomp_rows, "R_cross_tpl_debias_pct"),
            "R_cross_full_debias_pct": mean_col(decomp_rows, "R_cross_full_debias_pct"),
        },
        "null_anchor_intervention_by_suite": null_by_suite,
    }
    (OUT_DIR / "supp_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
