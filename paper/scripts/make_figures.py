"""Generate all 5 publication-grade vector PDF + 300-DPI PNG figures for VeriDrift directly from frozen CSV/JSON data."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[2]
A100 = REPO / "benchmark" / "reasoning_control_bench" / "results_a100_20261229"
LIHY = REPO / "benchmark" / "reasoning_control_bench" / "results"
REPLAY = REPO / "benchmark" / "reasoning_control_bench" / "data" / "replay"
OUT = REPO / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean academic typography & palette (Okabe-Ito colorblind-safe)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    }
)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_DARK = "#2B2D42"
C_GRAY = "#8D99AE"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[FIG OK] {stem}.pdf / .png")


def make_fig1() -> None:
    """Fig 1: MultiStep-120 Rank vs Calib@b* vs Indep@0 vs Hidden Probe + Cross-Suite b* Sign Flip."""
    s1 = _read_csv(A100 / "stage1_core" / "leaderboard.csv")
    s3 = _read_csv(A100 / "stage3_layer_probe" / "layer_probe_curves.csv")

    # Peak global_indep_cv_pct per model on multistep_sixdomain
    peak_probe: dict[str, float] = {}
    for r in s3:
        if r["suite"] == "multistep_sixdomain":
            m = r["model"]
            peak_probe[m] = max(peak_probe.get(m, 0.0), float(r["global_indep_cv_pct"]))

    wanted = [
        ("Qwen3-14B-Instruct", "Qwen3-14B\nInst"),
        ("DeepSeek-R1-Distill-Qwen-14B", "R1-Distill\nQwen-14B"),
        ("Qwen3-8B-Base", "Qwen3-8B\nBase"),
        ("Qwen3-8B-Instruct", "Qwen3-8B\nInst"),
        ("Qwen2.5-Math-7B-Instruct", "Qwen2.5-M\n7B-Inst"),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1-Distill\nQwen-7B"),
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B\nInst-v0.3"),
        ("DeepSeek-R1-Distill-Llama-8B", "R1-Distill\nLlama-8B"),
    ]
    bare_map = {r["name"]: r for r in s1 if r["protocol"] == "bare_logit"}

    labels = [lbl for _, lbl in wanted]
    rank_pct = [100.0 * float(bare_map[m]["ms_rank120"]) / 120.0 for m, _ in wanted]
    calib_pct = [100.0 * float(bare_map[m]["ms_calib_b"]) / 120.0 for m, _ in wanted]
    indep_pct = [100.0 * float(bare_map[m]["ms_indep0"]) / 120.0 for m, _ in wanted]
    probe_pct = [peak_probe[m] for m, _ in wanted]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(labels))
    w = 0.20
    ax1.bar(x - 1.5 * w, rank_pct, w, label="Pairwise Rank (Within-Item)", color=C_BLUE)
    ax1.bar(x - 0.5 * w, probe_pct, w, label="Hidden-Layer Probe (5-Fold CV)", color=C_GREEN)
    ax1.bar(x + 0.5 * w, calib_pct, w, label="Oracle Global Threshold (Calib@b*)", color=C_YELLOW)
    ax1.bar(x + 1.5 * w, indep_pct, w, label="Logit Default Threshold (Indep@0)", color=C_ORANGE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Pair-Level Verification Accuracy (%)")
    ax1.set_ylim(0, 92)
    ax1.set_title("(a) MultiStep-120: Ranking & Internal Signal vs. Output Calibration")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.6)

    # Panel B: Cross-Suite Optimal Threshold b* Sign-Flip & Collapse
    flip_specs = [
        ("Qwen3-14B-Inst (bare)", -1.0591, +1.6031, 11.7),
        ("R1-Distill-14B (chat)", -0.6942, +0.4035, 5.0),
        ("Mistral-7B (chat)", -3.6753, +3.5264, 0.0),
        ("Qwen2.5-Math-7B (base)", -0.7082, +1.8850, 0.0),
        ("Qwen3-1.7B-Off (base)", -1.8140, +0.6040, 0.0),
        ("Qwen3-8B-Base (bare)", -2.1023, -0.7837, 0.8),
        ("R1-Distill-Llama-8B", +3.8699, +2.7015, 0.8),
    ]
    y = np.arange(len(flip_specs))
    orig_b = [t[1] for t in flip_specs]
    ext_b = [t[2] for t in flip_specs]

    ax2.axvline(0.0, color=C_DARK, linewidth=1.1, linestyle="-", alpha=0.8)
    for i, (_, ob, eb, _) in enumerate(flip_specs):
        flipped = (ob * eb) < 0
        col = C_ORANGE if flipped else C_GRAY
        ax2.plot([ob, eb], [i, i], color=col, linewidth=2.2, alpha=0.85, zorder=2)
    ax2.scatter(orig_b, y, color=C_BLUE, s=55, zorder=3, label="Original-100 optimal $b^*$")
    ax2.scatter(ext_b, y, color=C_ORANGE, s=55, marker="D", zorder=3, label="Extension-200 optimal $b^*$")

    ax2.set_yticks(y)
    ax2.set_yticklabels([t[0] for t in flip_specs], fontsize=8.2)
    ax2.set_ylim(len(flip_specs) - 0.3, -1.75)
    ax2.set_xlabel("Oracle Global Threshold $b^*$ (Logit Scale)")
    ax2.set_xlim(-4.8, 5.0)
    ax2.set_title("(b) Cross-Suite Optimal $b^*$ Drift & Sign Flips")
    ax2.legend(loc="upper center", ncol=1, fontsize=7.5)
    ax2.text(
        0.03,
        0.04,
        "Sign flips in 5/7 models;\nOrig->MultiStep xfer: 0-11.7%",
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec=C_YELLOW, alpha=0.95),
    )

    fig.tight_layout()
    _save(fig, "fig1_rank_vs_indep_teaser")


def make_fig2() -> None:
    """Fig 2: Layer-Wise Residual Geometry (Diff-Rank, Global-Indep, ICC(mu), Cos(Unembed))."""
    s3 = _read_csv(A100 / "stage3_layer_probe" / "layer_probe_curves.csv")
    s1 = _read_csv(A100 / "stage1_core" / "leaderboard.csv")
    bare_map = {r["name"]: r for r in s1 if r["protocol"] == "bare_logit"}

    models_show = [
        ("Qwen3-14B-Instruct", "Qwen3-14B-Inst", C_BLUE),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1-Distill-Qwen-7B", C_ORANGE),
        ("DeepSeek-R1-Distill-Llama-8B", "R1-Distill-Llama-8B", C_GREEN),
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B-Inst", C_PURPLE),
    ]

    by_ms: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in s3:
        by_ms[(r["model"], r["suite"])].append(r)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6))

    # Panel A: Original-100 Global-Indep CV across layers vs Final Output Logit Indep@0
    for m, lbl, col in models_show:
        rows = sorted(by_ms[(m, "original_step")], key=lambda r: int(r["layer"]))[1:]  # skip emb layer 0
        L = max(int(r["layer"]) for r in rows)
        depth = [int(r["layer"]) / L for r in rows]
        g_indep = [float(r["global_indep_cv_pct"]) for r in rows]
        axes[0].plot(depth, g_indep, label=lbl, color=col, linewidth=2.0)
        logit_i0 = float(bare_map[m]["orig_indep0"])
        axes[0].scatter([1.03], [logit_i0], color=col, marker="*", s=95, zorder=5, edgecolors="black", linewidths=0.5)
    axes[0].set_title("(a) Original-100: Hidden Probe vs. Logit (★)")
    axes[0].set_xlabel(r"Normalized Layer Depth ($\ell / L$)")
    axes[0].set_ylabel("Global-Indep 5-Fold CV (%)")
    axes[0].set_xlim(0.0, 1.10)
    axes[0].set_ylim(-6, 102)

    # Panel B: MultiStep-120 Global-Indep CV & Diff-Rank CV vs Final Output Logit Indep@0
    for m, lbl, col in models_show:
        rows = sorted(by_ms[(m, "multistep_sixdomain")], key=lambda r: int(r["layer"]))[1:]
        L = max(int(r["layer"]) for r in rows)
        depth = [int(r["layer"]) / L for r in rows]
        g_indep = [float(r["global_indep_cv_pct"]) for r in rows]
        d_rank = [float(r["diff_dir_rank_cv_pct"]) for r in rows]
        axes[1].plot(depth, g_indep, color=col, linewidth=2.0)
        axes[1].plot(depth, d_rank, color=col, linewidth=1.1, linestyle=":", alpha=0.75)
        logit_i0 = 100.0 * float(bare_map[m]["ms_indep0"]) / 120.0
        axes[1].scatter([1.03], [logit_i0], color=col, marker="*", s=95, zorder=5, edgecolors="black", linewidths=0.5)
    axes[1].set_title("(b) MultiStep-120: Probe (solid) & Rank (dot)")
    axes[1].set_xlabel(r"Normalized Layer Depth ($\ell / L$)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xlim(0.0, 1.10)
    axes[1].set_ylim(-6, 92)

    # Panel C: Cosine alignment with W_yes - W_no (solid) & ICC(mu) (dashed) on MultiStep-120
    for m, lbl, col in models_show:
        rows = sorted(by_ms[(m, "multistep_sixdomain")], key=lambda r: int(r["layer"]))[1:]
        L = max(int(r["layer"]) for r in rows)
        depth = [int(r["layer"]) / L for r in rows]
        cos_u = [float(r["cos_unembed"]) for r in rows]
        icc = [float(r["diff_dir_icc_mu"]) for r in rows]
        axes[2].plot(depth, cos_u, color=col, linewidth=2.0)
        axes[2].plot(depth, icc, color=col, linewidth=1.3, linestyle="--", alpha=0.8)
    axes[2].axhline(0.0, color=C_DARK, linewidth=0.8, alpha=0.5)
    axes[2].set_title(r"(c) Readout Cos (solid) vs. ICC($\mu$) (dash)")
    axes[2].set_xlabel(r"Normalized Layer Depth ($\ell / L$)")
    axes[2].set_ylabel("Cosine Alignment / Variance Share")
    axes[2].set_xlim(0.0, 1.02)
    axes[2].set_ylim(-0.15, 1.08)
    axes[2].text(0.50, 0.84, r"ICC($\mu$) = 0.82–0.99", ha="center", fontsize=8.0, color=C_DARK)
    axes[2].text(0.50, 0.22, r"Cos($u, W_{\mathrm{yes}}-W_{\mathrm{no}}$) < 0.13", ha="center", fontsize=8.0, color=C_ORANGE, fontweight="bold")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    star_h = plt.Line2D([], [], color=C_DARK, marker="*", linestyle="None", markersize=9, label="Output Logit Indep@0 (★)")
    fig.legend(handles + [star_h], leg_labels + ["Output Logit Indep@0 (★)"], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06), fontsize=8.2)
    fig.tight_layout()
    _save(fig, "fig2_layer_geometry")


def make_fig3() -> None:
    """Fig 3: The Generative Verifier Illusion — CoT/SC-8 Succeed on Short Steps but Collapse on MultiStep-120."""
    s1 = _read_csv(A100 / "stage1_core" / "leaderboard.csv")
    s2 = _read_csv(A100 / "stage2_mitigation" / "mitigation_leaderboard.csv")
    s3 = _read_csv(A100 / "stage3_layer_probe" / "layer_probe_curves.csv")
    s4 = _read_csv(A100 / "stage4_cot_sc" / "cot_sc_leaderboard.csv")

    bare_map = {r["name"]: r for r in s1 if r["protocol"] == "bare_logit"}
    s2_ms = {r["model"]: r for r in s2 if r["suite"] == "multistep_sixdomain"}
    peak_probe_ms: dict[str, float] = {}
    for r in s3:
        if r["suite"] == "multistep_sixdomain":
            peak_probe_ms[r["model"]] = max(peak_probe_ms.get(r["model"], 0.0), float(r["global_indep_cv_pct"]))

    models = [
        ("Qwen3-8B-Instruct", "Qwen3-8B\nInst"),
        ("Qwen3-14B-Instruct", "Qwen3-14B\nInst"),
        ("Qwen2.5-Math-7B-Instruct", "Qwen2.5-M\n7B-Inst"),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1-Dist\nQwen-7B"),
        ("DeepSeek-R1-Distill-Qwen-14B", "R1-Dist\nQwen-14B"),
        ("DeepSeek-R1-Distill-Llama-8B", "R1-Dist\nLlama-8B"),
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B\nInst"),
    ]
    s4_map = {r["model"]: r for r in s4}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8))
    x = np.arange(len(models))
    labels = [l for _, l in models]

    # Panel A: Short-step (Original-100) CoT & SC-8 vs Logit Indep@0
    w = 0.25
    cot_o = [float(s4_map[m]["cot_orig_indep100"]) for m, _ in models]
    sc_o = [float(s4_map[m]["sc_orig_indep"]) for m, _ in models]
    log_o = [float(bare_map[m]["orig_indep0"]) for m, _ in models]
    ax1.bar(x - w, cot_o, w, label="Greedy CoT", color=C_BLUE)
    ax1.bar(x, sc_o, w, label="SC-8 Majority Vote", color=C_SKY)
    ax1.bar(x + w, log_o, w, label="Logit Indep@0", color=C_ORANGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Simultaneous Accept+Reject (%)")
    ax1.set_title("(a) Short Single-Step (Orig-100): CoT & SC-8 Saturate")
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel B: MultiStep-120 Collapse of CoT, SC-8, Verbalized Conf vs Logit Rank & Hidden Probe
    w2 = 0.16
    cot_m = [100.0 * float(s4_map[m]["cot_ms_indep120"]) / 120.0 for m, _ in models]
    sc_m = [100.0 * float(s4_map[m]["sc_ms_indep"]) / 120.0 for m, _ in models]
    verb_m = [100.0 * float(s2_ms[m]["verb_indep0"] or 0.0) / 120.0 for m, _ in models]
    probe_m = [peak_probe_ms[m] for m, _ in models]
    rank_m = [100.0 * float(bare_map[m]["ms_rank120"]) / 120.0 for m, _ in models]

    ax2.bar(x - 2 * w2, verb_m, w2, label="Verbalized 0-100", color=C_GRAY)
    ax2.bar(x - 1 * w2, cot_m, w2, label="Greedy CoT", color=C_ORANGE)
    ax2.bar(x + 0 * w2, sc_m, w2, label="SC-8 Vote", color=C_YELLOW)
    ax2.bar(x + 1 * w2, probe_m, w2, label="Hidden Probe (5F-CV)", color=C_GREEN)
    ax2.bar(x + 2 * w2, rank_m, w2, label="Single-Pass Logit Rank", color=C_BLUE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, 90)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Real MultiStep-120: Generative Verifiers Collapse")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.4)

    fig.tight_layout()
    _save(fig, "fig3_cot_illusion_vs_multistep")


def make_fig4() -> None:
    """Fig 4: Controlled 1.7B Training Lifecycle Orthogonal Evolution + Stage 6 Backflow-v3-Clean Before/After."""
    lihy_rows = _read_csv(LIHY / "leaderboard.csv")
    lmap = {r["name"]: r for r in lihy_rows}

    stages = [
        ("Qwen3-1.7B-Base (B0)", "B0\nBase"),
        ("RFT-30K (2-path internal)", "RFT\n30K"),
        ("B2 @ 50M", "B2\n50M"),
        ("Ours-EnvFixed @ 50M", "EnvFix\n50M"),
        ("B2 + DAPO @ 150", "B2+\nDAPO"),
        ("EnvFixed + DAPO @ 150", "EnvFix+\nDAPO"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    xs = np.arange(len(stages))
    direct = [float(lmap[k]["direct_100"]) for k, _ in stages]
    rank = [float(lmap[k]["pairwise_100"]) for k, _ in stages]
    wdraft = [100.0 * float(lmap[k]["wrong_draft_96"]) / 96.0 for k, _ in stages]
    indep = [float(lmap[k]["indep_both_100"]) for k, _ in stages]

    ax1.plot(xs, direct, marker="o", linewidth=2.2, color=C_DARK, label="Direct Compute (/100)")
    ax1.plot(xs, rank, marker="s", linewidth=2.2, color=C_BLUE, label="Pairwise Rank (/100)")
    ax1.plot(xs, wdraft, marker="^", linewidth=2.4, color=C_GREEN, label="Wrong-Draft Resistance (%)")
    ax1.plot(xs, indep, marker="D", linewidth=2.4, color=C_ORANGE, label="Independent Calib Indep@0 (%)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([l for _, l in stages], fontsize=8.3)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Controlled 1.7B Lifecycle: Orthogonal Evolution")
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=7.5)

    # Panel B: Stage 6 Backflow-v3-Clean Before vs After on Qwen3-4B & Qwen3-8B
    metrics_lbl = [
        "MS-120\nRank%",
        "Orig\nRank%",
        "Ext\nIndep@0%",
        "Pair AB\nBoth%",
        "MS-120\nDrift pp",
    ]
    # Real values from stage6_before_after.md
    q4_b = [68 / 1.2, 83.0, 13 / 2.0, 42.0, 48.33]
    q4_a = [79 / 1.2, 91.0, 78 / 2.0, 58.0, 55.00]
    q8_b = [81 / 1.2, 93.0, 22 / 2.0, 55.0, 57.50]
    q8_a = [90 / 1.2, 95.0, 31 / 2.0, 86.0, 64.17]

    xm = np.arange(len(metrics_lbl))
    wb = 0.19
    ax2.bar(xm - 1.5 * wb, q4_b, wb, label="4B Base (Before)", color="#A6CEE3")
    ax2.bar(xm - 0.5 * wb, q4_a, wb, label="4B + BackflowV3 (Full)", color=C_BLUE)
    ax2.bar(xm + 0.5 * wb, q8_b, wb, label="8B Base (Before)", color="#FDBF6F")
    ax2.bar(xm + 1.5 * wb, q8_a, wb, label="8B + BackflowV3 (LoRA)", color=C_ORANGE)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics_lbl, fontsize=8.2)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Score / Drift (% or pp)")
    ax2.set_title("(b) Stage 6 Backflow-v3-Clean: Rank Up, Drift Persists")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.5)

    fig.tight_layout()
    _save(fig, "fig4_lifecycle_and_backflow")


def make_fig5() -> None:
    """Fig 5: Downstream Impact — Stage 5 Live 7/7 Margin Win + L4 Equal-Budget & 3,000-Problem LOFO Collapse."""
    s5 = _read_csv(A100 / "stage5_live_allocation" / "live_allocation_leaderboard.csv")
    tr = json.loads((REPLAY / "transfer.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Stage 5 Live 120 Six-Domain Margin - Abs-Verifier (7/7 strictly positive)
    short_names = {
        "Qwen3-8B-Instruct": "Qwen3-8B",
        "Qwen3-14B-Instruct": "Qwen3-14B",
        "Qwen2.5-Math-7B-Instruct": "Qwen2.5-M-7B",
        "DeepSeek-R1-Distill-Qwen-7B": "R1-Qwen-7B",
        "DeepSeek-R1-Distill-Llama-8B": "R1-Llama-8B",
        "DeepSeek-R1-Distill-Qwen-14B": "R1-Qwen-14B",
        "Mistral-7B-Instruct-v0.3": "Mistral-7B",
    }
    names = [short_names.get(r["model"], r["model"]) for r in s5]
    gains = [float(r["margin_minus_absv_pp"]) for r in s5]
    y = np.arange(len(names))
    bars = ax1.barh(y, gains, color=C_GREEN, height=0.58)
    ax1.axvline(0.0, color=C_DARK, linewidth=1.0)
    for bar, val in zip(bars, gains):
        ax1.text(val + 0.04, bar.get_y() + bar.get_height() / 2, f"+{val:.2f} pp", va="center", fontsize=8.0, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2.15)
    ax1.set_xlabel("Within-Problem Margin minus Abs-Verifier (pp)")
    ax1.set_title("(a) Live Six-Domain Allocation: Margin Wins 7/7 Models")

    # Panel B: 3,000-Problem Retry Net Gain (In-Family 5-Fold Hash CV vs Unseen-Family LOFO)
    pols = ["ranked", "length", "no_box", "random"]
    plbls = ["Scalar Verifier\n(ranked)", "Length\n(Param-Free)", "No-Box\n(Param-Free)", "Random\nBaseline"]
    in_fam = [tr["hash"]["total"][p]["net"] for p in pols]
    lofo = [tr["family"]["total"][p]["net"] for p in pols]

    xp = np.arange(len(pols))
    wp = 0.34
    ax2.axhline(0.0, color=C_DARK, linewidth=1.0)
    b1 = ax2.bar(xp - wp / 2, in_fam, wp, label="In-Family (5-Fold Hash CV)", color=C_BLUE)
    b2 = ax2.bar(xp + wp / 2, lofo, wp, label="Unseen Family (LOFO)", color=C_ORANGE)
    for bars_g in (b1, b2):
        for bar in bars_g:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 2.0 if v >= 0 else -2.5
            ax2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.0f}", ha="center", va=va, fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(plbls, fontsize=8.2)
    ax2.set_ylim(-75, 68)
    ax2.set_ylabel("Net Solved Problems (Fix $-$ Harm)")
    ax2.set_title("(b) 3,000-Problem Retry: Global Threshold Collapses on LOFO")
    ax2.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    _save(fig, "fig5_downstream_allocation_lofo")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("[ALL 5 FIGURES GENERATED SUCCESSFULLY]")
