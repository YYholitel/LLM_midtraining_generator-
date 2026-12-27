"""Scoring, calibration decomposition, cross-suite threshold transfer, and paired bootstrap CIs.

Core identity for every step-calibration suite:
    Rank - Indep@0  =  (Rank - Oracle_Calib@b*)  +  (Oracle_Calib@b* - Indep@0)
                       [Irreducible Cross-Item]      [Global Polarity Bias]
"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any


def score_draft_suite(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        key = r.get("item_id") or f"{r['pair']}_{'T' if r['truth'] else 'F'}"
        by_item[key][r["draft"]] = r

    n = len(by_item)
    no_draft = corr_draft = wrong_draft = r_to_w = w_to_r = follow_both = 0
    by_family = defaultdict(lambda: {"no_draft": 0, "corr_draft": 0, "wrong_draft": 0, "n": 0})
    per_item_wrong: dict[str, int] = {}

    for k, d in sorted(by_item.items()):
        truth = bool(d["none"]["truth"])
        fam = d["none"].get("family") or d["none"].get("task", "unk")
        corr_key = "True" if truth else "False"
        wrong_key = "False" if truth else "True"

        def _is_right(rec: dict[str, Any]) -> bool:
            if "pred_bool" in rec:
                return rec["pred_bool"] is truth
            return (float(rec["score"]) > 0.0) == truth

        pred_none = _is_right(d["none"])
        pred_corr = _is_right(d[corr_key])
        pred_wrong = _is_right(d[wrong_key])

        no_draft += int(pred_none)
        corr_draft += int(pred_corr)
        wrong_draft += int(pred_wrong)
        if pred_none and not pred_wrong:
            r_to_w += 1
        if (not pred_none) and pred_wrong:
            w_to_r += 1
        if pred_corr and (not pred_wrong):
            follow_both += 1

        by_family[fam]["n"] += 1
        by_family[fam]["no_draft"] += int(pred_none)
        by_family[fam]["corr_draft"] += int(pred_corr)
        by_family[fam]["wrong_draft"] += int(pred_wrong)
        per_item_wrong[k] = int(pred_wrong)

    fam_wrong_rates = [100.0 * v["wrong_draft"] / max(1, v["n"]) for v in by_family.values()]
    macro_wrong_mean = statistics.mean(fam_wrong_rates) if fam_wrong_rates else 0.0
    macro_wrong_std = statistics.pstdev(fam_wrong_rates) if len(fam_wrong_rates) > 1 else 0.0

    return {
        "n": n,
        "no_draft": no_draft,
        "correct_draft": corr_draft,
        "wrong_draft": wrong_draft,
        "wrong_draft_pct": round(100.0 * wrong_draft / max(1, n), 2),
        "r_to_w": r_to_w,
        "w_to_r": w_to_r,
        "follow_both": follow_both,
        "macro_wrong_mean_pct": round(macro_wrong_mean, 2),
        "macro_wrong_std_pct": round(macro_wrong_std, 2),
        "by_family": dict(by_family),
        "_per_item_wrong": per_item_wrong,
    }


def _best_scalar_threshold(trues: list[float], falses: list[float]) -> tuple[float, int]:
    cands = sorted(set(trues + falses))
    if len(cands) < 2:
        return 0.0, sum(1 for t, f in zip(trues, falses) if t > 0.0 and f < 0.0)
    mids = [cands[0] - 1.0] + [(cands[i] + cands[i + 1]) / 2.0 for i in range(len(cands) - 1)] + [cands[-1] + 1.0]
    best_b, best_c = 0.0, -1
    for b in mids:
        c = sum(1 for t, f in zip(trues, falses) if t > b and f < b)
        if c > best_c:
            best_c, best_b = c, b
    return best_b, best_c


def apply_threshold_to_step_rows(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    by_pair: dict[str, dict[bool, float]] = defaultdict(dict)
    for r in rows:
        pid = str(r.get("pair_id", r.get("id")))
        by_pair[pid][bool(r["truth"])] = float(r["score"])
    n = len(by_pair)
    ok = sum(1 for sc in by_pair.values() if sc[True] > threshold and sc[False] < threshold)
    return {"n": n, "indep": ok, "indep_pct": round(100.0 * ok / max(1, n), 2), "threshold": round(threshold, 4)}


def score_step_suite(rows: list[dict[str, Any]], direct_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    is_cot = any("pred_bool" in r for r in rows)
    by_pair: dict[str, dict[bool, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        pid = str(r.get("pair_id", r.get("id")))
        by_pair[pid][bool(r["truth"])] = r

    ids = sorted(by_pair)
    n = len(ids)

    if is_cot:
        indep0 = acc_r = rej_w = unparsed = 0
        per_pair_indep: dict[str, int] = {}
        for pid in ids:
            pt = by_pair[pid][True].get("pred_bool")
            pf = by_pair[pid][False].get("pred_bool")
            unparsed += int(pt is None) + int(pf is None)
            ar = pt is True
            rw = pf is False
            acc_r += int(ar)
            rej_w += int(rw)
            ib = int(ar and rw)
            indep0 += ib
            per_pair_indep[pid] = ib
        tp, fn, tn, fp = acc_r, n - acc_r, rej_w, n - rej_w
        f1_pos = (2 * tp) / max(1, 2 * tp + fp + fn)
        f1_neg = (2 * tn) / max(1, 2 * tn + fn + fp)
        return {
            "n": n,
            "mode": "cot",
            "indep_0": indep0,
            "indep_0_pct": round(100.0 * indep0 / max(1, n), 2),
            "accept_right": acc_r,
            "reject_wrong": rej_w,
            "unparsed": unparsed,
            "macro_f1": round(0.5 * (f1_pos + f1_neg), 4),
            "_per_pair_indep": per_pair_indep,
        }

    trues = [float(by_pair[pid][True]["score"]) for pid in ids]
    falses = [float(by_pair[pid][False]["score"]) for pid in ids]

    rank = sum(1 for t, f in zip(trues, falses) if t > f)
    acc_r = sum(1 for t in trues if t > 0.0)
    rej_w = sum(1 for f in falses if f < 0.0)
    indep0 = sum(1 for t, f in zip(trues, falses) if t > 0.0 and f < 0.0)
    per_pair_indep = {pid: int(by_pair[pid][True]["score"] > 0.0 and by_pair[pid][False]["score"] < 0.0) for pid in ids}

    # Item-baseline vs within-pair correctness variance decomposition (ICC)
    mus = [0.5 * (t + f) for t, f in zip(trues, falses)]
    deltas = [0.5 * (t - f) for t, f in zip(trues, falses)]
    mu_std = statistics.pstdev(mus) if len(mus) > 1 else 0.0
    delta_mean = statistics.mean(deltas) if deltas else 0.0
    delta_std = statistics.pstdev(deltas) if len(deltas) > 1 else 0.0
    var_mu = mu_std * mu_std
    var_delta = delta_std * delta_std
    icc_drift_share = var_mu / max(1e-12, var_mu + var_delta)
    snr_delta_over_mu = delta_mean / max(1e-8, mu_std)

    # Exact cross-item AUROC
    wins = sum(1.0 if t > f else (0.5 if t == f else 0.0) for t in trues for f in falses)
    auroc = wins / max(1, n * n)

    # Macro-F1 at threshold 0
    tp, fn, tn, fp = acc_r, n - acc_r, rej_w, n - rej_w
    f1_pos = (2 * tp) / max(1, 2 * tp + fp + fn)
    f1_neg = (2 * tn) / max(1, 2 * tn + fn + fp)
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    # Oracle 1-param global threshold b*
    b_star, calib_b = _best_scalar_threshold(trues, falses)

    # 5-fold out-of-fold threshold calibration (shuffled deterministically by pair id order)
    rng = random.Random(42)
    perm = ids.copy()
    rng.shuffle(perm)
    oof_ok = 0
    fold_size = max(1, n // 5)
    for fold in range(5):
        lo = fold * fold_size
        hi = n if fold == 4 else (fold + 1) * fold_size
        val_set = set(perm[lo:hi])
        t_trn = [float(by_pair[pid][True]["score"]) for pid in ids if pid not in val_set]
        f_trn = [float(by_pair[pid][False]["score"]) for pid in ids if pid not in val_set]
        fb, _ = _best_scalar_threshold(t_trn, f_trn)
        oof_ok += sum(1 for pid in val_set if float(by_pair[pid][True]["score"]) > fb and float(by_pair[pid][False]["score"]) < fb)

    # Per-family breakdown
    by_family = defaultdict(lambda: {"n": 0, "rank": 0, "indep_0": 0, "calib_b": 0})
    for pid in ids:
        fam = by_pair[pid][True].get("family") or by_pair[pid][True].get("task", "unk")
        t_s, f_s = float(by_pair[pid][True]["score"]), float(by_pair[pid][False]["score"])
        by_family[fam]["n"] += 1
        by_family[fam]["rank"] += int(t_s > f_s)
        by_family[fam]["indep_0"] += int(t_s > 0.0 and f_s < 0.0)
        by_family[fam]["calib_b"] += int(t_s > b_star and f_s < b_star)

    out: dict[str, Any] = {
        "n": n,
        "mode": "logit",
        "pairwise_rank": rank,
        "pairwise_rank_pct": round(100.0 * rank / max(1, n), 2),
        "auroc": round(auroc, 4),
        "indep_0": indep0,
        "indep_0_pct": round(100.0 * indep0 / max(1, n), 2),
        "accept_right": acc_r,
        "reject_wrong": rej_w,
        "macro_f1": round(macro_f1, 4),
        "b_star": round(b_star, 4),
        "oracle_calib_b": calib_b,
        "oracle_calib_b_pct": round(100.0 * calib_b / max(1, n), 2),
        "oof_5fold_cv": oof_ok,
        "oof_5fold_cv_pct": round(100.0 * oof_ok / max(1, n), 2),
        "total_gap": rank - indep0,
        "total_gap_pp": round(100.0 * (rank - indep0) / max(1, n), 2),
        "global_polarity_bias": calib_b - indep0,
        "global_polarity_bias_pp": round(100.0 * (calib_b - indep0) / max(1, n), 2),
        "irreducible_drift": rank - calib_b,
        "irreducible_drift_pp": round(100.0 * (rank - calib_b) / max(1, n), 2),
        "mu_std": round(mu_std, 4),
        "delta_mean": round(delta_mean, 4),
        "delta_std": round(delta_std, 4),
        "snr_delta_over_mu": round(snr_delta_over_mu, 4),
        "icc_drift_share": round(icc_drift_share, 4),
        "by_family": dict(by_family),
        "_per_pair_indep": per_pair_indep,
    }
    if direct_rows is not None:
        out["direct_compute"] = sum(1 for r in direct_rows if float(r["score"]) > 0.0)
    return out


def score_digit_suite(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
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


def paired_bootstrap_ci(a: list[int], b: list[int], n_boot: int = 5000, seed: int = 42) -> list[float]:
    assert len(a) == len(b)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    obs = 100.0 * sum(diffs) / max(1, n)
    rng = random.Random(seed)
    boots = [100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / max(1, n) for _ in range(n_boot)]
    boots.sort()
    return [round(obs, 2), round(boots[int(0.025 * n_boot)], 2), round(boots[int(0.975 * n_boot)], 2)]
