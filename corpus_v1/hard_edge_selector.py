"""Hard-Edge Backflow Selector: Prioritizing High-Value, Non-Memorized Reasoning Trajectories.

Motivation (grounded in empirical 720K & GPU NLL/Entropy audits):
- Unfiltered internal backflow has 74.8% of solution tokens at NLL < 0.1 (already memorized),
  and mixing easy shallow external items (EXP-720K-05) boosts L1-L3 (+3.1 pp) while diluting
  L4-L5 (-9 problems vs B2-Clean-3).
- Hard-Edge selection targets the frontier where learning signal is highest:
    1) Empirical pass-rate frontier: verified trajectories from problems with low pass@1
       (`pass_rate in (0, 0.35]`) or successful 2-turn error-recovery (`repaired_2turn`).
    2) Reference-model learnability & exploration band: prefers golden conditional NLL
       (`0.25 <= NLL <= 0.95`, down-weighting memorized `NLL < 0.15` and noisy `NLL > 1.8`)
       and higher bifurcation entropy (`HiEnt > 1.0 nat`).
    3) Pure-CPU structural derivation complexity (step depth, LaTeX operators, case-split /
       domain-constraint reasoning) while guarding density (`>= 0.45`) and low repetition.
    4) Strict diversity floor + cap: guarantees broad mother-problem coverage before adding
       additional trajectories per template (`max_per_template <= 3`).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

CASE_CONSTRAINT_RE = re.compile(
    r"\b(?:case\s*[12]|domain|extraneous|contradiction|induction|without loss of generality|"
    r"wlog|substitution|invariant|inequality|boundary|modulo|divisible|coprime)\b",
    re.IGNORECASE,
)


def _nll_golden_band_score(nll: float) -> float:
    """Bell-shaped learnability preference peaking in NLL in [0.35, 0.85]."""
    if nll <= 0.0:
        return 0.0
    if nll < 0.15:
        # Memorized boilerplate zone -> strong penalty
        return 0.15 * (nll / 0.15)
    if nll <= 0.85:
        # Sweet spot: smoothly climbs from 0.35 at 0.15 to 1.0 at 0.55-0.85
        return min(1.0, 0.35 + 0.65 * ((nll - 0.15) / 0.40))
    if nll <= 1.80:
        # Harder tail: gently decays from 1.0 down to 0.35
        return max(0.35, 1.0 - 0.65 * ((nll - 0.85) / 0.95))
    # Extreme NLL > 1.80: likely format mismatch or noisy reasoning
    return max(0.05, 0.35 * math.exp(-(nll - 1.80)))


def _pass_rate_frontier_score(pass_rate: float) -> float:
    """Peaks on hard-but-solvable problems (`0 < pass_rate <= 0.35`); down-weights trivial `1.0`."""
    pr = max(0.0, min(1.0, float(pass_rate)))
    if pr <= 0.35:
        return 1.0
    if pr <= 0.70:
        return 1.0 - 0.55 * ((pr - 0.35) / 0.35)
    # Trivial problems (pass_rate > 0.70 -> 1.0)
    return max(0.10, 0.45 - 0.35 * ((pr - 0.70) / 0.30))


def score_hard_edge_trajectory(record: Dict[str, Any]) -> Dict[str, float]:
    """Compute transparent Hard-Edge sub-scores and composite priority in [0, 1]."""
    sol = str(record.get("solution") or "")
    metrics = record.get("metrics") or {}

    sol_tokens = int(metrics.get("solution_tokens") or record.get("solution_tokens") or len(sol.split()))
    latex_ops = int(metrics.get("latex_ops_count") or record.get("latex_ops_count") or 0)
    density = float(metrics.get("composite_reasoning_density") or record.get("density") or 0.60)
    rep4 = float(metrics.get("ngram4_repetition_ratio") or 0.10)

    # 1. Structural complexity (0..1): rewards substantive multi-step derivations & algebraic density
    tok_comp = min(1.0, max(0.0, (sol_tokens - 120) / 520.0))
    latex_comp = min(1.0, latex_ops / 28.0)
    case_hits = len(CASE_CONSTRAINT_RE.findall(sol))
    case_comp = min(1.0, case_hits / 4.0)
    rep_guard = max(0.0, min(1.0, 1.0 - max(0.0, rep4 - 0.15) / 0.25))
    dens_guard = max(0.0, min(1.0, (density - 0.30) / 0.45))
    structural_score = (0.35 * tok_comp + 0.35 * latex_comp + 0.30 * case_comp) * (0.5 + 0.5 * rep_guard * dens_guard)

    # 2. Optional reference-model NLL & high-entropy bifurcation signal
    nll_val = record.get("ref_mean_nll")
    if nll_val is None and isinstance(record.get("nll_metrics"), dict):
        nll_val = record["nll_metrics"].get("ref_mean_nll")
    hient_val = record.get("ref_high_entropy_frac")
    if hient_val is None and isinstance(record.get("nll_metrics"), dict):
        hient_val = record["nll_metrics"].get("ref_high_entropy_frac")

    model_score: Optional[float] = None
    if nll_val is not None:
        nll_s = _nll_golden_band_score(float(nll_val))
        hi_s = min(1.0, float(hient_val) / 0.22) if hient_val is not None else 0.5
        model_score = 0.70 * nll_s + 0.30 * hi_s

    # 3. Optional empirical pass-rate / 2-turn repair signal
    pr_val = record.get("problem_pass_rate")
    sub = str(record.get("sub_source") or "")
    is_repaired = ("repaired" in sub.lower()) or bool(record.get("is_repaired_2turn"))
    frontier_score: Optional[float] = None
    if pr_val is not None:
        frontier_score = _pass_rate_frontier_score(float(pr_val))
        if is_repaired:
            frontier_score = min(1.0, frontier_score + 0.15)
    elif is_repaired:
        frontier_score = 0.85

    # Combine available signals dynamically
    parts: List[Tuple[float, float]] = [(0.35, structural_score)]
    if model_score is not None:
        parts.append((0.40, model_score))
    if frontier_score is not None:
        parts.append((0.25, frontier_score))
    w_sum = sum(w for w, _ in parts)
    composite = sum(w * s for w, s in parts) / max(1e-9, w_sum)

    return {
        "hard_edge_score": round(composite, 4),
        "structural_complexity": round(structural_score, 4),
        "model_surprise_score": round(model_score, 4) if model_score is not None else -1.0,
        "frontier_pass_score": round(frontier_score, 4) if frontier_score is not None else -1.0,
    }


def select_hard_edge_budget(
    records: Iterable[Dict[str, Any]],
    *,
    target_tokens: int,
    max_per_template: int = 3,
    min_hard_edge_score: float = 0.25,
    token_field: str = "total_tokens",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select Hard-Edge trajectories up to `target_tokens` with breadth-first mother-problem coverage.

    Pass 1 picks the single highest Hard-Edge trajectory per unique mother problem (`template_hash` /
    `problem_id`), sorted globally by `hard_edge_score` descending. Subsequent passes add rank-2..k
    trajectories (up to `max_per_template`) only if token budget remains.
    """
    scored_by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    total_in = 0
    dropped_low_edge = 0

    for r in records:
        total_in += 1
        sc = score_hard_edge_trajectory(r)
        if sc["hard_edge_score"] < min_hard_edge_score:
            dropped_low_edge += 1
            continue
        toks = int(r.get(token_field) or (r.get("metrics") or {}).get("total_tokens") or 0)
        if toks <= 0:
            continue
        gid = str(r.get("template_hash") or r.get("problem_id") or r.get("doc_id") or total_in)
        enriched = {**r, "hard_edge": sc, "_sel_tokens": toks}
        scored_by_group[gid].append(enriched)

    for gid in scored_by_group:
        scored_by_group[gid].sort(
            key=lambda x: (-x["hard_edge"]["hard_edge_score"], str(x.get("doc_id") or ""))
        )

    selected: List[Dict[str, Any]] = []
    used_tokens = 0
    per_group_used: Dict[str, int] = defaultdict(int)

    # Round-robin by within-template rank (0, 1, ..., max_per_template - 1),
    # globally ordered by hard_edge_score descending at each rank!
    for rank in range(max_per_template):
        tier = [grp[rank] for grp in scored_by_group.values() if len(grp) > rank]
        tier.sort(key=lambda x: (-x["hard_edge"]["hard_edge_score"], str(x.get("doc_id") or "")))
        for item in tier:
            toks = item["_sel_tokens"]
            if used_tokens + toks > target_tokens:
                continue
            gid = str(item.get("template_hash") or item.get("problem_id") or item.get("doc_id"))
            selected.append({k: v for k, v in item.items() if k != "_sel_tokens"})
            used_tokens += toks
            per_group_used[gid] += 1
            if used_tokens >= target_tokens:
                break
        if used_tokens >= target_tokens:
            break

    scores = [x["hard_edge"]["hard_edge_score"] for x in selected]
    summary = {
        "input_count": total_in,
        "dropped_below_min_edge": dropped_low_edge,
        "selected_count": len(selected),
        "selected_tokens": used_tokens,
        "target_tokens": target_tokens,
        "unique_templates_covered": len(per_group_used),
        "max_per_template_achieved": max(per_group_used.values()) if per_group_used else 0,
        "mean_hard_edge_score": round(sum(scores) / max(1, len(scores)), 4),
    }
    return selected, summary
