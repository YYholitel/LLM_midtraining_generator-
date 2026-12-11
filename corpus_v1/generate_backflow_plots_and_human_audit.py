"""Generate Publication-Grade Trajectory Distribution Plots & Stratified Human Audit Packet
(`corpus_v1/generate_backflow_plots_and_human_audit.py`).

Reads outputs from `run_backflow_curation_audit.py` + optional GPU `nll_entropy_scored_600.jsonl`,
merges reference NLL/entropy summaries into `backflow_metrics_summary.json`, produces 4 high-DPI PNG
figures, and writes the 60-item Stratified Human Audit Packet (`human_audit_v1.md` + JSONL).
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_OUT_DIR = PROJECT_ROOT / "raw_pools" / "backflow_v1_clean"
AUDIT_OUT_DIR = PROJECT_ROOT / "corpus_v1" / "outputs" / "backflow_audit_v1"
PLOTS_DIR = AUDIT_OUT_DIR / "plots"


def _quantiles(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 4),
        "std": round(float(np.std(a)), 4),
        "p10": round(float(np.percentile(a, 10)), 4),
        "p25": round(float(np.percentile(a, 25)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p75": round(float(np.percentile(a, 75)), 4),
        "p90": round(float(np.percentile(a, 90)), 4),
    }


def merge_nll_results(metrics_summary: Dict[str, Any], nll_path: Path) -> Dict[str, Dict[str, Any]]:
    """Merge GPU-computed Qwen3-1.7B-Base NLL & Policy Entropy into `metrics_summary`."""
    nll_by_doc: Dict[str, Dict[str, Any]] = {}
    if not nll_path.exists():
        return nll_by_doc

    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ln in nll_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        nm = row.get("nll_metrics")
        if not nm:
            continue
        nll_by_doc[row["doc_id"]] = nm
        src = row.get("source") or ""
        if row.get("pool") == "reasoning_backflow":
            by_group["reasoning_curated_20pct"].append(nm)
        elif src == "external_numinamath_cot":
            by_group["external_numina_curated"].append(nm)
            by_group["external_curated_10pct"].append(nm)
        elif src == "external_openr1_math":
            by_group["external_openr1_curated"].append(nm)
            by_group["external_curated_10pct"].append(nm)

    nll_summary_block: Dict[str, Any] = {}
    for gname, items in by_group.items():
        nlls = [x["ref_mean_nll"] for x in items]
        ents = [x["ref_mean_entropy"] for x in items]
        p90_ents = [x["ref_p90_entropy"] for x in items]
        hi_ents = [x["ref_high_entropy_frac"] for x in items]
        low_nlls = [x["ref_low_nll_frac"] for x in items]
        block = {
            "scored_sample_count": len(items),
            "ref_mean_nll": _quantiles(nlls),
            "ref_perplexity_median": round(math.exp(float(np.median(nlls))), 3),
            "ref_perplexity_mean_exp": round(math.exp(float(np.mean(nlls))), 3),
            "ref_mean_entropy_nats": _quantiles(ents),
            "ref_p90_entropy_nats": _quantiles(p90_ents),
            "ref_high_entropy_frac_gt1nat": _quantiles(hi_ents),
            "ref_low_nll_frac_lt0p1nat": _quantiles(low_nlls),
        }
        nll_summary_block[gname] = block
        if gname in metrics_summary.get("pool_summaries", {}):
            metrics_summary["pool_summaries"][gname]["reference_model_nll_entropy"] = block

    metrics_summary["gpu_qwen3_1p7b_nll_entropy_summary"] = nll_summary_block
    return nll_by_doc


def generate_plots(
    metrics_summary: Dict[str, Any],
    quarantine_manifest: Dict[str, Any],
    traj_rows: List[Dict[str, Any]],
    nll_rows: List[Dict[str, Any]],
) -> List[str]:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    saved: List[str] = []

    by_grp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in traj_rows:
        by_grp[r["group"]].append(r)

    # --- Figure 1: Dedup Survival Funnel & Per-Template Multiplicity Distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    stages = [
        ("0_input_decontaminated", "Decon\nInput"),
        ("1_after_hygiene_and_loop_filter", "Hygiene\n& Loop"),
        ("2_after_exact_sha256_dedup", "Exact\nSHA256"),
        ("3_after_minhash_0p80_dedup", "MinHash\n(0.80)"),
        ("4_after_template_cap_le4", "Template\nCap<=4"),
        ("5_after_density_quality_gate", "Density\nGate"),
    ]
    rb_f = metrics_summary["dedup_funnels"]["reasoning_backflow"]["stage_counts"]
    ex_f = metrics_summary["dedup_funnels"]["external_backflow"]["stage_counts"]
    x = np.arange(len(stages))
    rb_pct = [100.0 * rb_f[k] / max(1, rb_f["0_input_decontaminated"]) for k, _ in stages]
    ex_pct = [100.0 * ex_f[k] / max(1, ex_f["0_input_decontaminated"]) for k, _ in stages]

    w = 0.36
    b1 = axes[0].bar(x - w / 2, rb_pct, width=w, label=f"Reasoning Backflow (N={rb_f['0_input_decontaminated']:,})", color="#2563eb")
    b2 = axes[0].bar(x + w / 2, ex_pct, width=w, label=f"External Backflow (N={ex_f['0_input_decontaminated']:,})", color="#059669")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in stages])
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Retention Rate (% of Decon Input)")
    axes[0].set_title("5-Stage Dedup & Quality Curation Survival Funnel")
    axes[0].legend(loc="lower left", fontsize=8.5)

    # Panel B: Per-template multiplicity histogram (Before vs After Dedup for Reasoning vs External)
    for tag, lbl, col in (
        ("reasoning_before_dedup", "Reasoning (Before Dedup)", "#ef4444"),
        ("reasoning_curated", "Reasoning (Curated 20%)", "#2563eb"),
        ("external_numina_curated", "External Numina (Curated)", "#059669"),
        ("external_openr1_curated", "External OpenR1 (Curated)", "#d97706"),
    ):
        c_th = Counter(r["template_hash"] for r in by_grp.get(tag, []))
        mults = list(c_th.values())
        if not mults:
            continue
        bins = [1, 2, 3, 4, 5, 8, 15, 30]
        hist, _ = np.histogram(mults, bins=bins)
        hist_pct = 100.0 * hist / max(1, len(mults))
        axes[1].plot(range(len(hist)), hist_pct, marker="o", linewidth=2, label=f"{lbl} (U={len(mults):,})", color=col)
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels(["1", "2", "3", "4", "5-7", "8-14", "15+"])
    axes[1].set_xlabel("Trajectories per Unique Mother Problem (Template)")
    axes[1].set_ylabel("Share of Unique Templates (%)")
    axes[1].set_title("Template Multiplicity Distribution (Hard Cap <= 4)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p1 = PLOTS_DIR / "fig1_dedup_funnel_and_multiplicity.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # --- Figure 2: Solution Token Length & Composite Reasoning Density Distributions ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    palette = [
        ("reasoning_curated", "Reasoning Backflow (20%)", "#2563eb"),
        ("external_numina_curated", "External: NuminaMath-CoT", "#059669"),
        ("external_openr1_curated", "External: OpenR1-Math (Long-CoT)", "#d97706"),
    ]
    for tag, lbl, col in palette:
        toks = [min(4096, r["solution_tokens"]) for r in by_grp.get(tag, [])]
        if toks:
            axes[0].hist(toks, bins=40, density=True, alpha=0.38, color=col, label=f"{lbl} (P50={int(np.median(toks))})")
            axes[0].axvline(np.median(toks), color=col, linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Solution Token Length (clipped at 4096)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Curated Solution Token Length Distribution")
    axes[0].legend(fontsize=8.5)

    for tag, lbl, col in palette:
        dens = [r["density"] for r in by_grp.get(tag, [])]
        if dens:
            axes[1].hist(dens, bins=35, density=True, alpha=0.38, color=col, label=f"{lbl} (mean={np.mean(dens):.3f})")
            axes[1].axvline(np.mean(dens), color=col, linestyle="--", linewidth=1.5)
    axes[1].axvline(0.28, color="#dc2626", linestyle=":", linewidth=1.5, label="Min Density Gate (0.28)")
    axes[1].set_xlabel("Composite Reasoning Density Score [0, 1]")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Reasoning Information Density Across Backflow Sources")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p2 = PLOTS_DIR / "fig2_length_and_density_distributions.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # --- Figure 3: Real Qwen3-1.7B-Base Conditional NLL vs Token Policy Entropy Landscape ---
    if nll_rows:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
        g_map = {
            "reasoning_backflow": ("Reasoning Backflow (20%)", "#2563eb"),
            "external_numinamath_cot": ("External: NuminaMath-CoT", "#059669"),
            "external_openr1_math": ("External: OpenR1-Math", "#d97706"),
        }
        grouped_nll: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in nll_rows:
            if not r.get("nll_metrics"):
                continue
            key = "reasoning_backflow" if r["pool"] == "reasoning_backflow" else r["source"]
            grouped_nll[key].append(r["nll_metrics"])

        for key, (lbl, col) in g_map.items():
            pts = grouped_nll.get(key, [])
            if not pts:
                continue
            xs = [p["ref_mean_nll"] for p in pts]
            ys = [p["ref_mean_entropy"] for p in pts]
            axes[0].scatter(xs, ys, s=22, alpha=0.55, color=col, label=f"{lbl} (n={len(pts)}, PPL={math.exp(np.median(xs)):.2f})")
        axes[0].set_xlabel("Qwen3-1.7B-Base Conditional NLL on Solution (nats)")
        axes[0].set_ylabel("Mean Token Policy Entropy H_t (nats)")
        axes[0].set_title("Learnability (NLL) vs Exploration Entropy Landscape")
        axes[0].legend(fontsize=8.5)

        for key, (lbl, col) in g_map.items():
            pts = grouped_nll.get(key, [])
            if not pts:
                continue
            hi = [100.0 * p["ref_high_entropy_frac"] for p in pts]
            axes[1].hist(hi, bins=25, density=True, alpha=0.40, color=col, label=f"{lbl} (med={np.median(hi):.1f}%)")
            axes[1].axvline(np.median(hi), color=col, linestyle="--", linewidth=1.5)
        axes[1].set_xlabel("High-Entropy Bifurcation Tokens (% with H_t > 1.0 nat)")
        axes[1].set_ylabel("Density")
        axes[1].set_title("Exploration / Bifurcation Token Fraction by Source")
        axes[1].legend(fontsize=8.5)
        fig.tight_layout()
        p3 = PLOTS_DIR / "fig3_nll_entropy_landscape.png"
        fig.savefig(p3)
        plt.close(fig)
        saved.append(str(p3))

    # --- Figure 4: Test-Set Cosine Similarity Separation & Diversity Scorecard ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    ext_hist = quarantine_manifest["external_backflow_decon_summary"]["cos_sim_distribution"]
    rb_hist = quarantine_manifest["reasoning_backflow_decon_summary"]["cos_sim_distribution"]
    edges = ext_hist["hist_edges"]
    bin_labels = [f"{edges[i]:.2f}-{edges[i+1]:.2f}" for i in range(len(edges) - 1)]
    ex_c = np.array(ext_hist["hist_counts"], dtype=float)
    rb_c = np.array(rb_hist["hist_counts"], dtype=float)
    ex_p = 100.0 * ex_c / max(1.0, ex_c.sum())
    rb_p = 100.0 * rb_c / max(1.0, rb_c.sum())
    xi = np.arange(len(bin_labels))
    axes[0].bar(xi - 0.18, rb_p, width=0.36, color="#2563eb", label="Reasoning Backflow")
    axes[0].bar(xi + 0.18, ex_p, width=0.36, color="#059669", label="External Backflow (Raw)")
    axes[0].axvline(4.5, color="#f59e0b", linestyle="--", linewidth=1.5, label="Borderline Quarantine (0.55)")
    axes[0].axvline(6.5, color="#dc2626", linestyle="-", linewidth=1.5, label="Hard Reject (0.72)")
    axes[0].set_xticks(xi)
    axes[0].set_xticklabels(bin_labels, rotation=35, ha="right", fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Share of Candidates (%, log scale)")
    axes[0].set_title("Max Cosine Similarity Against All 1,987 Eval Questions")
    axes[0].legend(fontsize=8)

    # Panel B: Vendi Score & Normalized Vendi Ratio comparison
    ps = metrics_summary["pool_summaries"]
    comp_pools = [
        ("reasoning_curated_20pct", "Reasoning\n(Curated 20%)"),
        ("external_numina_curated", "External\nNumina"),
        ("external_openr1_curated", "External\nOpenR1"),
        ("combined_30pct_20R_10E", "Combined\n20%R + 10%E"),
    ]
    v_scores = [ps[k]["diversity"]["semantic_problem_diversity"]["vendi"]["vendi_score"] for k, _ in comp_pools]
    v_ratios = [100.0 * ps[k]["diversity"]["semantic_problem_diversity"]["vendi"]["normalized_vendi_ratio"] for k, _ in comp_pools]
    x2 = np.arange(len(comp_pools))
    bars = axes[1].bar(x2, v_scores, width=0.5, color=["#2563eb", "#059669", "#d97706", "#7c3aed"])
    for bar, vs, vr in zip(bars, v_scores, v_ratios):
        axes[1].text(bar.get_x() + bar.get_width() / 2, vs + 3, f"{vs:.1f}\n({vr:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([lbl for _, lbl in comp_pools])
    axes[1].set_ylim(0, max(v_scores) * 1.25)
    axes[1].set_ylabel("Vendi Score (Effective Independent Problems / 500)")
    axes[1].set_title("Semantic Problem Diversity (Vendi Score & Ratio)")
    fig.tight_layout()
    p4 = PLOTS_DIR / "fig4_decon_similarity_and_cluster_diversity.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))
    return saved


def build_human_audit_packet(
    bundle: Dict[str, Any],
    nll_by_doc: Dict[str, Dict[str, Any]],
) -> Tuple[Path, Path]:
    """Write stratified 60-item Human Audit Markdown sheet + machine-readable JSONL."""
    sections = [
        ("A. 洁净外部回流 — NuminaMath-CoT（按密度分位分层抽样 10 条）", "clean_external_numina_10", "clean"),
        ("B. 洁净外部回流 — OpenR1-Math Long-CoT（按密度分位分层抽样 10 条）", "clean_external_openr1_10", "clean"),
        ("C. 洁净推理回流 — 内部验真多臂与修复轨迹（分层抽样 12 条）", "clean_reasoning_internal_12", "clean"),
        ("D. 在线 DAPO 探索回流 — B2 + DAPO Rollout 样本", "clean_reasoning_dapo_online", "clean"),
        ("E. 去污染硬拦截对照（核验真撞题与考题隔离，8 条）", "decon_hard_rejected_8", "decon"),
        ("F. 去污染边界疑似样本（cos_sim ∈ [0.55, 0.72)，人工复核防漏杀/防误杀，10 条）", "decon_borderline_10", "decon"),
        ("G. 低推理密度 / 质量门禁拦截样本（核验无好轨迹误杀，10 条）", "low_density_rejected_10", "rejected"),
    ]

    md_lines: List[str] = [
        "# 数据回流人工核查工作单（Human Audit v1）",
        "",
        "> **用途**：对 20% 推理回流 + 10% 外部回流候选池、五级去污染拦截/边界样本、以及推理密度门禁拦截样本进行分层人工抽检。",
        "> **核查规则**：每条样本已附完整量化指标（Token 长度、Zlib 压缩密度、公式行占比、逻辑连接词密度、4-gram 复读率、综合推理密度、最高考题相似度及对应考题 ID、以及 Qwen3-1.7B-Base 实测 NLL/熵），请逐项勾选末尾核查框并写明准入/驳回结论。",
        "",
    ]
    jsonl_records: List[Dict[str, Any]] = []
    global_idx = 0

    for sec_title, key, kind in sections:
        items = bundle.get(key) or []
        md_lines.append(f"## {sec_title}（共 {len(items)} 条）")
        md_lines.append("")
        for item in items:
            global_idx += 1
            doc_id = str(item.get("doc_id") or f"audit_{global_idx:03d}")
            nll_m = nll_by_doc.get(doc_id)

            if kind == "decon":
                md_lines.extend(
                    [
                        f"### [{global_idx:02d}] `{doc_id}` | 来源：`{item.get('sub_source')}` | 命中层级：`{item.get('hit_level')}` | `cos_sim={item.get('cos_sim')}`",
                        f"- **匹配考场**：`{item.get('matched_benchmark')}` / 考题 ID：`{item.get('matched_eval_id')}`",
                        "- **候选外部题面（前 300 字）**：",
                        "```text",
                        str(item.get("candidate_prompt_preview") or "").strip(),
                        "```",
                        "- **对应考场原题（前 300 字）**：",
                        "```text",
                        str(item.get("eval_prompt_preview") or "").strip(),
                        "```",
                        "- **人工核查**：`[ ] 确认撞题/近同构（维持拦截并隔离该考题）` · `[ ] 确认为不同题（可放行）` · 备注：________",
                        "",
                    ]
                )
                jsonl_records.append({"audit_index": global_idx, "section": key, "kind": kind, **item})
            else:
                m = item.get("metrics") or {}
                nll_str = (
                    f"NLL=`{nll_m['ref_mean_nll']:.3f}` (PPL=`{nll_m['ref_perplexity']:.2f}`), "
                    f"H_t=`{nll_m['ref_mean_entropy']:.3f}` nats, HiEnt(>1)=`{nll_m['ref_high_entropy_frac']*100:.1f}%`"
                    if nll_m
                    else "NLL/Entropy=未入600抽样"
                )
                rej_str = f" | 拦截原因：`{item.get('reject_reason')}`" if item.get("reject_reason") else ""
                prompt_prev = str(item.get("prompt") or "").strip()[:500]
                sol_prev = str(item.get("solution") or "").strip()[:900]
                md_lines.extend(
                    [
                        f"### [{global_idx:02d}] `{doc_id}` | 来源：`{item.get('sub_source')}`{rej_str}",
                        (
                            f"- **量化指标**：sol_toks=`{m.get('solution_tokens')}` | steps=`{m.get('step_count')}` | "
                            f"zlib=`{m.get('zlib_compression_ratio')}` | eq_line=`{m.get('equation_line_ratio')}` | "
                            f"logic/100t=`{m.get('logical_connector_per_100tok')}` | rep4=`{m.get('ngram4_repetition_ratio')}` | "
                            f"**density=`{m.get('composite_reasoning_density')}`** | shell=`{m.get('shell_or_fence_hit')}`"
                        ),
                        (
                            f"- **考场隔离与模型读数**：max_eval_cos=`{item.get('decon_max_cos_sim')}` "
                            f"(nearest=`{item.get('decon_nearest_eval_benchmark')}:{item.get('decon_nearest_eval_id')}`) | {nll_str}"
                        ),
                        "- **题面**：",
                        "```text",
                        prompt_prev,
                        "```",
                        "- **推理轨迹预览（前 900 字）**：",
                        "```text",
                        sol_prev,
                        "```",
                        "- **人工核查**：`[ ] 题面完整` · `[ ] 无考题泄漏` · `[ ] 推导严谨无伪外壳` · `[ ] 最终答案正确` · 结论：`[ ] PASS` / `[ ] REJECT`",
                        "",
                    ]
                )
                jsonl_records.append(
                    {
                        "audit_index": global_idx,
                        "section": key,
                        "kind": kind,
                        "doc_id": doc_id,
                        "sub_source": item.get("sub_source"),
                        "reject_reason": item.get("reject_reason"),
                        "metrics": m,
                        "nll_metrics": nll_m,
                        "decon_max_cos_sim": item.get("decon_max_cos_sim"),
                        "decon_nearest_eval_benchmark": item.get("decon_nearest_eval_benchmark"),
                        "decon_nearest_eval_id": item.get("decon_nearest_eval_id"),
                        "prompt": prompt_prev,
                        "solution_preview": sol_prev,
                        "human_decision": None,
                    }
                )

    md_path = AUDIT_OUT_DIR / "human_audit_v1.md"
    jsonl_path = AUDIT_OUT_DIR / "human_audit_samples.jsonl"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in jsonl_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return md_path, jsonl_path


def main() -> int:
    metrics_path = AUDIT_OUT_DIR / "backflow_metrics_summary.json"
    quarantine_path = AUDIT_OUT_DIR / "quarantined_eval_items.json"
    traj_path = CLEAN_OUT_DIR / "trajectory_metrics_table.jsonl"
    nll_path = CLEAN_OUT_DIR / "nll_entropy_scored_600.jsonl"
    bundle_path = CLEAN_OUT_DIR / "human_audit_raw_bundle.json"

    metrics_summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    quarantine_manifest = json.loads(quarantine_path.read_text(encoding="utf-8"))
    traj_rows = [json.loads(ln) for ln in traj_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    nll_rows = (
        [json.loads(ln) for ln in nll_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if nll_path.exists()
        else []
    )
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    nll_by_doc = merge_nll_results(metrics_summary, nll_path)
    metrics_path.write_text(json.dumps(metrics_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    saved_plots = generate_plots(metrics_summary, quarantine_manifest, traj_rows, nll_rows)
    md_path, jsonl_path = build_human_audit_packet(bundle, nll_by_doc)
    print(json.dumps({"plots": saved_plots, "human_audit_md": str(md_path), "human_audit_jsonl": str(jsonl_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
