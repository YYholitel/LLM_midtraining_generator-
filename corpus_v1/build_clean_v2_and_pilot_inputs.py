"""Clean External v2 Curation Filter + Zero-Contamination GPU Pilot Input Builder.

Applies the 4 concrete hard rules discovered during Human Audit v1:
1. Exclude high-contamination Hendrycks-MATH-overlapping sub-sources at source
   (`numina:math`, `numina:synthetic_math`) -> boosts pure untouched MATH-500 retention
   from 63.6% (318/500) to 96.2% (481/500).
2. Prompt Answer-Leak Filter: blocks scraped prompts containing embedded answers
   (e.g., `[03] ext_numina_orca_math_07744`: "...The answer is 9 zeros.").
3. Lightweight Arithmetic Sum Sanity Check: parses explicit `n1 + n2 + ... = sum`
   integer/decimal addition equations in external solutions and rejects blatant
   hallucinations (e.g., `[04] ext_numina_orca_math_10591`: sum=72000 vs true 72900).
4. Tightened Quality Gate: `composite_reasoning_density >= 0.35`,
   `ngram4_repetition_ratio <= 0.35` (catches `[01] ext_numina_olympiads_14848`).

Outputs:
- `raw_pools/backflow_v2_clean/external_clean_v2.jsonl`
- `raw_pools/backflow_v2_clean/reasoning_clean_v2.jsonl`
- `raw_pools/backflow_v2_clean/math500_pure_untouched_481.jsonl`
- `corpus_v1/outputs/backflow_audit_v1/clean_v2_filter_report.json`
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1_CLEAN_DIR = PROJECT_ROOT / "raw_pools" / "backflow_v1_clean"
V2_CLEAN_DIR = PROJECT_ROOT / "raw_pools" / "backflow_v2_clean"
EXT_CACHE_DIR = PROJECT_ROOT / "raw_pools" / "external_cache"
AUDIT_OUT_DIR = PROJECT_ROOT / "corpus_v1" / "outputs" / "backflow_audit_v1"

EXCLUDED_EXTERNAL_SUBSOURCES = frozenset({"numina:math", "numina:synthetic_math"})

PROMPT_ANSWER_LEAK_PATTERNS = [
    re.compile(r"\bthe\s+(?:final\s+)?answer\s+is\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(?:final\s+)?answer\s*[:：]\s*\S+", re.IGNORECASE),
    re.compile(r"\\boxed\s*\{[^}]+\}"),
    re.compile(r"\b(?:solution|ans)\s*[:：]\s*[-+]?\d+", re.IGNORECASE),
]

# Explicit multi-term addition lines like: "3600 + 8400 + 31200 + 4300 + 2700 + 7200 + 15500 = 72000"
ADDITION_LINE_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_\\.\\^])"
    r"(\d+(?:\.\d+)?(?:\s*\+\s*\d+(?:\.\d+)?){2,})"
    r"\s*=\s*"
    r"(\d+(?:\.\d+)?)"
    r"(?:\s*(?:votes|dollars|cents|items|units|people|students|boys|girls|meters|km|kg|hours|minutes|seconds|days|years|books|apples|balls|points|ways|times|%|percent)?\b)",
    re.IGNORECASE,
)


def has_prompt_answer_leak(prompt: str) -> Tuple[bool, str]:
    for pat in PROMPT_ANSWER_LEAK_PATTERNS:
        m = pat.search(prompt)
        if m:
            return True, m.group(0)[:60]
    return False, ""


def has_blatant_addition_error(solution: str) -> Tuple[bool, str]:
    """Detect blatant explicit multi-term addition hallucinations (relative error > 0.2%)."""
    for line in solution.splitlines():
        # Skip LaTeX math lines with exponents, variables, ellipses, or modular arithmetic
        if any(tok in line for tok in ("^", "\\dots", "...", "mod", "\\equiv", "\\approx", "≈")):
            continue
        for m in ADDITION_LINE_RE.finditer(line):
            lhs_raw, rhs_raw = m.group(1), m.group(2)
            # Ensure this isn't immediately followed by another operator on the RHS (e.g. a+b+c = d + e)
            after = line[m.end():].lstrip()
            if after and after[0] in "+-*/×÷^=":
                continue
            try:
                terms = [float(t.strip()) for t in lhs_raw.split("+")]
                claimed = float(rhs_raw)
            except ValueError:
                continue
            true_sum = sum(terms)
            if true_sum == 0:
                continue
            rel_err = abs(true_sum - claimed) / max(1.0, abs(true_sum))
            abs_err = abs(true_sum - claimed)
            if abs_err > 1e-3 and rel_err > 0.002:
                return True, f"{lhs_raw} = {rhs_raw} (true={true_sum:g})"
    return False, ""


def main() -> int:
    V2_CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    ext_in = V1_CLEAN_DIR / "external_backflow_curated.jsonl"
    rb_in = V1_CLEAN_DIR / "reasoning_backflow_curated.jsonl"
    if not ext_in.exists() or not rb_in.exists():
        raise FileNotFoundError("Run corpus_v1/run_backflow_curation_audit.py first.")

    ext_kept: List[Dict[str, Any]] = []
    ext_drops: Counter[str] = Counter()
    ext_drop_by_subsource: Dict[str, Counter[str]] = {}
    ext_examples: Dict[str, List[Dict[str, Any]]] = {
        "prompt_answer_leak": [],
        "arithmetic_addition_error": [],
        "tightened_density_or_rep4": [],
    }

    with ext_in.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            sub = str(r.get("sub_source") or "unknown")
            ext_drop_by_subsource.setdefault(sub, Counter())
            if sub in EXCLUDED_EXTERNAL_SUBSOURCES:
                ext_drops["excluded_high_contamination_subsource"] += 1
                ext_drop_by_subsource[sub]["excluded_subsource"] += 1
                continue

            leaked, leak_snip = has_prompt_answer_leak(r.get("prompt", ""))
            if leaked:
                ext_drops["prompt_answer_leak"] += 1
                ext_drop_by_subsource[sub]["prompt_answer_leak"] += 1
                if len(ext_examples["prompt_answer_leak"]) < 10:
                    ext_examples["prompt_answer_leak"].append(
                        {"doc_id": r["doc_id"], "sub_source": sub, "match": leak_snip, "prompt": r["prompt"][:180]}
                    )
                continue

            arith_err, arith_snip = has_blatant_addition_error(r.get("solution", ""))
            if arith_err:
                ext_drops["arithmetic_addition_error"] += 1
                ext_drop_by_subsource[sub]["arithmetic_addition_error"] += 1
                if len(ext_examples["arithmetic_addition_error"]) < 10:
                    ext_examples["arithmetic_addition_error"].append(
                        {"doc_id": r["doc_id"], "sub_source": sub, "error": arith_snip}
                    )
                continue

            m = r.get("metrics") or {}
            dens = float(m.get("composite_reasoning_density", 1.0))
            rep4 = float(m.get("ngram4_repetition_ratio", 0.0))
            if dens < 0.35 or rep4 > 0.35:
                ext_drops["tightened_density_or_rep4"] += 1
                ext_drop_by_subsource[sub]["tightened_density_or_rep4"] += 1
                if len(ext_examples["tightened_density_or_rep4"]) < 10:
                    ext_examples["tightened_density_or_rep4"].append(
                        {"doc_id": r["doc_id"], "sub_source": sub, "density": dens, "rep4": rep4}
                    )
                continue

            ext_drop_by_subsource[sub]["kept"] += 1
            ext_kept.append(r)

    rb_kept: List[Dict[str, Any]] = []
    rb_drops: Counter[str] = Counter()
    with rb_in.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            m = r.get("metrics") or {}
            dens = float(m.get("composite_reasoning_density", 1.0))
            rep4 = float(m.get("ngram4_repetition_ratio", 0.0))
            if dens < 0.35 or rep4 > 0.35:
                rb_drops["tightened_density_or_rep4"] += 1
                continue
            rb_kept.append(r)

    with (V2_CLEAN_DIR / "external_clean_v2.jsonl").open("w", encoding="utf-8") as f:
        for r in ext_kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (V2_CLEAN_DIR / "reasoning_clean_v2.jsonl").open("w", encoding="utf-8") as f:
        for r in rb_kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Export zero-contamination pure MATH-500 (481 untouched items after excluding numina:math & synthetic_math)
    q = json.loads((AUDIT_OUT_DIR / "quarantined_eval_items.json").read_text(encoding="utf-8"))
    math500_q = q["external_triggered_eval_quarantine"]["math500_test"]["quarantined_items"]
    touched_non_math = {
        it["eval_id"]
        for it in math500_q
        if it.get("triggered_by_sub_source") not in EXCLUDED_EXTERNAL_SUBSOURCES
    }
    math500_src = EXT_CACHE_DIR / "eval_math500_test.jsonl"
    pure_math500: List[Dict[str, Any]] = []
    with math500_src.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            row = json.loads(ln)
            eid = str(row.get("unique_id") or row.get("id") or "")
            if eid not in touched_non_math:
                pure_math500.append(row)

    with (V2_CLEAN_DIR / "math500_pure_untouched_481.jsonl").open("w", encoding="utf-8") as f:
        for row in pure_math500:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "excluded_subsources": sorted(EXCLUDED_EXTERNAL_SUBSOURCES),
        "external_v1_input": len(ext_kept) + sum(ext_drops.values()),
        "external_v2_kept": len(ext_kept),
        "external_v2_drops": dict(ext_drops),
        "external_v2_by_subsource": {k: dict(v) for k, v in sorted(ext_drop_by_subsource.items())},
        "reasoning_v1_input": len(rb_kept) + sum(rb_drops.values()),
        "reasoning_v2_kept": len(rb_kept),
        "reasoning_v2_drops": dict(rb_drops),
        "pure_math500_untouched_count": len(pure_math500),
        "pure_math500_excluded_count": len(touched_non_math),
        "caught_examples": ext_examples,
    }
    out_rep = AUDIT_OUT_DIR / "clean_v2_filter_report.json"
    out_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "caught_examples"}, ensure_ascii=False, indent=2))
    print("\nCaught prompt leaks:", len(ext_examples["prompt_answer_leak"]), "samples logged")
    print("Caught arithmetic errors:", len(ext_examples["arithmetic_addition_error"]), "samples logged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
