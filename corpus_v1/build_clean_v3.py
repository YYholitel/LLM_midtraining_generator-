"""Clean v3 Production Filter: Zero Code-Fences, Zero MCQ/Coaching Pollution, Clean LaTeX & Difficulty-Matched External Pool.

Builds directly on Clean v2 (`raw_pools/backflow_v2_clean/`) by enforcing the 4 hard rules
discovered during the Answer & Structural Contamination Audit:
  Rule 1: Zero tolerance for `code_or_tool_fence` across BOTH Reasoning & External pools.
  Rule 2: Drop MCQ options (`A:/B:/(A)/\\textbf{(A)}`) and reverse-order coaching dumps
          (`**Answer:**` appearing before `**Analysis:**`) so closed-book free-response
          derivation is never polluted by choice-letter habits.
  Rule 3: Strip/reject HTML/BBCode/URL/`Proposed by`, fullwidth/CJK noise (`(　　)`, `①②③`),
          multi-solution blog dumps (`Method 2` / `Proof 2`), and broken nested LaTeX boxed
          (`\\( ... $\\boxed{...}$ ... \\)`).
  Rule 4: Enforce strict `1 <= n_boxed <= 2` in solution (removes missing-boxed & multi-boxed clutter).

Also exports a difficulty-matched Clean v3 external slice (`external_clean_v3_hard_pilot.jsonl`)
prioritizing free-response competition/hard problems (`olympiads`, `aops_forum`, `cn_contest`,
`amc_aime`, high-step/high-latex `cn_k12` & `openr1`) over easy arithmetic (`gsm8k`/`orca_math`),
directly testing the Level 4-5 MATH-500 hypothesis.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V2_DIR = PROJECT_ROOT / "raw_pools" / "backflow_v2_clean"
V3_DIR = PROJECT_ROOT / "raw_pools" / "backflow_v3_clean"
OUT_DIR = PROJECT_ROOT / "corpus_v1" / "outputs" / "backflow_audit_v1"

CODE_TOOL_FENCE_RE = re.compile(
    r"```(?:python|output|sympy|bash|json|text)?|\bAction:\s*|\bObservation:\s*|sympy_verifier",
    re.IGNORECASE,
)
MCQ_PROMPT_RE = re.compile(
    r"(?:^|\n|\s)(?:\(?[A-D]\)|\\textbf\{\([A-D]\)\}|[A-D]\s*[:：\.])\s+\S+"
)
MCQ_BOXED_RE = re.compile(
    r"\\boxed\s*\{\s*(?:\\text(?:bf)?\s*\{)?\s*\(?[A-E]\)?\s*\}?\s*\}"
)
REVERSE_ANSWER_FIRST_RE = re.compile(
    r"\*\*Answer:?\*\*.*?\*\*Analysis:?\*\*", re.IGNORECASE | re.DOTALL
)
HTML_BBCODE_URL_RE = re.compile(
    r"\[/?(?:i|b|u|url|img|quote|code|color|size)\b|https?://|<(?:/?(?:br|p|div|span|table|tr|td|img|a))\b",
    re.IGNORECASE,
)
PROPOSED_BY_LINE_RE = re.compile(
    r"(?im)^\s*[*_\(\[]*\s*proposed\s+by\b[^\n]*$"
)
CJK_FULLWIDTH_RE = re.compile(r"[\u4e00-\u9fff\u3000①②③④⑤⑥⑦⑧⑨⑩]")
MULTI_SOL_RE = re.compile(
    r"(?:^|\n)\s*(?:#+\s*)?(?:Proof|Method|Solution|Approach|Way)\s*2\b",
    re.IGNORECASE,
)
BROKEN_NESTED_BOXED_RE = re.compile(r"\\\([^)]*\$\\boxed\{")
BOXED_ALL_RE = re.compile(r"\\boxed\s*\{")
PROMPT_TRAILING_MCQ_KEY_RE = re.compile(r"\(\s*[A-D]\s*\)\s*$")
THINK_CHAT_RE = re.compile(
    r"</?think>|<\|im_start\|>|<\|im_end\|>|(?:^|\n)\s*(?:User|Assistant|System)\s*:",
    re.IGNORECASE,
)
FILL_BLANK_UNDERSCORE_RE = re.compile(r"_{4,}")

# Preferred harder competition/olympiad free-response sub-sources for Level 4-5 boost
HARD_PRIORITY_SUBSOURCES = frozenset(
    {
        "numina:olympiads",
        "numina:aops_forum",
        "numina:amc_aime",
        "numina:synthetic_amc",
        "openr1:olympiads",
        "openr1:cn_contest",
        "openr1:aops_forum",
        "openr1:amc_aime",
        "openr1:inequalities",
        "openr1:number_theory",
        "openr1:olympiads_ref",
    }
)


def sanitize_light_metadata(text: str) -> str:
    """Strip harmless attribution footers like '*Proposed by Ivan Chan*' without altering math."""
    cleaned = PROPOSED_BY_LINE_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def filter_record_v3(r: Dict[str, Any], is_external: bool) -> Tuple[bool, str, Dict[str, Any]]:
    prompt = sanitize_light_metadata(str(r.get("prompt") or ""))
    sol = str(r.get("solution") or "").strip()
    full = prompt + "\n" + sol

    # Rule 1: Zero tolerance for code/tool fences & think/chat tags across BOTH pools
    if CODE_TOOL_FENCE_RE.search(full):
        return False, "code_or_tool_fence", r
    if THINK_CHAT_RE.search(full):
        return False, "think_or_chat_tags", r

    # Rule 2 (external): No MCQ options, no MCQ letter-only boxed, no reverse Answer-before-Analysis
    if is_external:
        if MCQ_PROMPT_RE.search(prompt) or PROMPT_TRAILING_MCQ_KEY_RE.search(prompt):
            return False, "mcq_options_in_prompt", r
        if MCQ_BOXED_RE.search(sol):
            return False, "mcq_letter_boxed", r
        if REVERSE_ANSWER_FIRST_RE.search(sol):
            return False, "reverse_answer_before_analysis", r

    # Rule 3: Clean structure — no HTML/BBCode/URL, no CJK/fullwidth, no Method 2 blog dump, no broken nested boxed
    if HTML_BBCODE_URL_RE.search(full):
        return False, "html_bbcode_or_url", r
    if CJK_FULLWIDTH_RE.search(full):
        return False, "cjk_or_fullwidth", r
    if MULTI_SOL_RE.search(sol):
        return False, "multi_solution_blog_dump", r
    if BROKEN_NESTED_BOXED_RE.search(sol):
        return False, "broken_nested_latex_boxed", r

    # Rule 4: Strict boxed answer count 1 <= n_boxed <= 2
    n_boxed = len(BOXED_ALL_RE.findall(sol))
    if n_boxed == 0:
        return False, "missing_boxed_in_solution", r
    if n_boxed > 2:
        return False, "many_boxed_gt2_in_solution", r

    updated = {**r, "prompt": prompt, "solution": sol}
    return True, "kept", updated


def run_pool(path: Path, is_external: bool) -> Tuple[List[Dict[str, Any]], Counter[str], Dict[str, int]]:
    kept: List[Dict[str, Any]] = []
    drops: Counter[str] = Counter()
    kept_by_sub: Counter[str] = Counter()
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            ok, reason, cleaned = filter_record_v3(r, is_external=is_external)
            if ok:
                kept.append(cleaned)
                kept_by_sub[str(cleaned.get("sub_source") or "unknown")] += 1
            else:
                drops[reason] += 1
    return kept, drops, dict(sorted(kept_by_sub.items()))


def main() -> int:
    V3_DIR.mkdir(parents=True, exist_ok=True)
    ext_v3, ext_drops, ext_subs = run_pool(V2_DIR / "external_clean_v2.jsonl", is_external=True)
    rb_v3, rb_drops, rb_subs = run_pool(V2_DIR / "reasoning_clean_v2.jsonl", is_external=False)

    with (V3_DIR / "external_clean_v3.jsonl").open("w", encoding="utf-8") as f:
        for r in ext_v3:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (V3_DIR / "reasoning_clean_v3.jsonl").open("w", encoding="utf-8") as f:
        for r in rb_v3:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build difficulty-matched Clean v3 compact pilot slice (for seq_len=1024 matched 720K pilot):
    # Prioritize competition/olympiad/AoPS/harder multi-step free-response problems (excluding easy gsm8k & orca_math)
    # and require richer derivation (>= 220 sol tokens or >= 8 latex ops).
    hard_pilot: List[Dict[str, Any]] = []
    for r in ext_v3:
        sub = str(r.get("sub_source") or "")
        if sub in ("numina:gsm8k", "numina:orca_math"):
            continue
        m = r.get("metrics") or {}
        tot = int(m.get("total_tokens", 9999))
        sol_tok = int(m.get("solution_tokens", 0))
        latex_ops = int(m.get("latex_ops_count", 0))
        dens = float(m.get("composite_reasoning_density", 0.0))
        if tot > 980 or sol_tok < 180:
            continue
        # Keep all competition sub-sources, plus high-latex / non-fill-blank cn_k12
        is_hard_sub = sub in HARD_PRIORITY_SUBSOURCES
        is_hard_k12 = (sub == "numina:cn_k12" and latex_ops >= 10 and sol_tok >= 260 and not FILL_BLANK_UNDERSCORE_RE.search(r["prompt"]))
        if not (is_hard_sub or is_hard_k12):
            continue
        # Priority score: competition sub-source + latex complexity + density
        score = (1.0 if is_hard_sub else 0.0) + min(1.0, latex_ops / 30.0) + dens
        hard_pilot.append(
            {
                "doc_id": r["doc_id"],
                "sub_source": sub,
                "prompt": r["prompt"],
                "solution": r["solution"],
                "total_tokens": tot,
                "solution_tokens": sol_tok,
                "latex_ops_count": latex_ops,
                "density": dens,
                "hard_priority_score": round(score, 4),
            }
        )
    hard_pilot.sort(key=lambda x: (-x["hard_priority_score"], x["doc_id"]))
    pilot_out = V3_DIR / "external_clean_v3_hard_pilot.jsonl"
    with pilot_out.open("w", encoding="utf-8") as f:
        for r in hard_pilot:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    hard_sub_dist = Counter(r["sub_source"] for r in hard_pilot)
    report = {
        "external_v2_input": len(ext_v3) + sum(ext_drops.values()),
        "external_v3_kept": len(ext_v3),
        "external_v3_survival_rate": round(len(ext_v3) / max(1, len(ext_v3) + sum(ext_drops.values())), 4),
        "external_v3_drops": dict(ext_drops),
        "external_v3_kept_by_subsource": ext_subs,
        "reasoning_v2_input": len(rb_v3) + sum(rb_drops.values()),
        "reasoning_v3_kept": len(rb_v3),
        "reasoning_v3_survival_rate": round(len(rb_v3) / max(1, len(rb_v3) + sum(rb_drops.values())), 4),
        "reasoning_v3_drops": dict(rb_drops),
        "reasoning_v3_kept_by_subsource": rb_subs,
        "hard_pilot_slice_count": len(hard_pilot),
        "hard_pilot_total_tokens": sum(r["total_tokens"] for r in hard_pilot),
        "hard_pilot_subsource_dist": dict(sorted(hard_sub_dist.items(), key=lambda kv: -kv[1])),
    }
    (OUT_DIR / "clean_v3_filter_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
