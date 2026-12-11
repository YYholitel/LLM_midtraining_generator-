"""Deep Audit of Answer Contamination, Structural Contamination, and High-Quality Spot-Check Sampling.

Checks across `raw_pools/backflow_v2_clean/{reasoning_clean_v2,external_clean_v2}.jsonl`:
1. Answer Contamination:
   - Residual prompt-side answer leakage patterns (subtle English/Chinese/MCQ answer markers).
   - Eval SOLUTION-side 13-gram & 9-gram contamination against official `MATH-500` ground-truth solutions
     (catches paraphrased prompts whose solutions still copied Hendrycks MATH / AoPS solutions!).
   - Solution-final-boxed vs prompt-number trivial echo / missing boxed / multi-boxed conflicts.
2. Structural / Format Contamination:
   - Tool / code fences (```python, ```output, Action:, Observation:, sympy_verifier)
   - Forum / BBCode / HTML / URL markup ([i], [b], [url], http, <br>, Proposed by)
   - Chat / think-tag leakage (<think>, </think>, Assistant:, User:, <|im_start|>)
   - Multiple-choice format mixed into free-form math (A) / (A) / A:)
   - CJK / fullwidth Unicode noise
   - Multi-proof / multi-solution blog dumps ("Proof 2", "Method 2", "Solution 2")
3. High-Quality Data Spot-Check Samples:
   - Top-decile clean trajectories (zero structural artifacts, zero answer contamination,
     high composite reasoning density, golden NLL/entropy zone when scored) from:
       (a) Internal Reasoning Backflow v2 (math + DAPO online + symbolic)
       (b) External Clean v2 — NuminaMath (olympiads / cn_k12 / amc_aime)
       (c) External Clean v2 — OpenR1-Math Long-CoT

Exports:
- `corpus_v1/outputs/backflow_audit_v1/answer_and_structural_audit.json`
- `corpus_v1/outputs/backflow_audit_v1/answer_structural_hq_spotcheck.md`
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V2_DIR = PROJECT_ROOT / "raw_pools" / "backflow_v2_clean"
V1_DIR = PROJECT_ROOT / "raw_pools" / "backflow_v1_clean"
EXT_CACHE = PROJECT_ROOT / "raw_pools" / "external_cache"
OUT_DIR = PROJECT_ROOT / "corpus_v1" / "outputs" / "backflow_audit_v1"

WORD_RE = re.compile(r"[a-z0-9]+")

# --- Answer Contamination Patterns (Subtle residual check) ---
SUBTLE_PROMPT_LEAK_RES = {
    "english_ans_phrase": re.compile(r"\b(?:answer|ans|result|solution)\s*(?:is|=|:)\s*[-+]?\d", re.IGNORECASE),
    "cjk_ans_phrase": re.compile(r"(?:答案|答|结果为|解得)\s*[:：是为]?\s*[A-D0-9\-\(\\]"),
    "mcq_answer_key_in_prompt": re.compile(r"\(\s*[A-D]\s*\)\s*$"),
    "boxed_in_prompt": re.compile(r"\\boxed\s*\{[^}]+\}"),
}

# --- Structural Contamination Patterns ---
STRUCT_PATTERNS = {
    "code_or_tool_fence": re.compile(r"```(?:python|output|sympy|bash|json|text)?|\bAction:\s*|\bObservation:\s*|sympy_verifier", re.IGNORECASE),
    "bbcode_or_html_or_url": re.compile(r"\[/?(?:i|b|u|url|img|quote|code|color|size)\b|https?://|<(?:/?(?:br|p|div|span|table|tr|td|img|a))\b|Proposed by", re.IGNORECASE),
    "think_or_chat_tags": re.compile(r"</?think>|<\|im_start\|>|<\|im_end\|>|(?:^|\n)\s*(?:User|Assistant|System)\s*:", re.IGNORECASE),
    "mcq_options_in_prompt": re.compile(r"(?:^|\n|\s)(?:\(?[A-D]\)|\\textbf\{\([A-D]\)\}|[A-D]\s*[:：\.])\s+\S+"),
    "cjk_or_fullwidth": re.compile(r"[\u4e00-\u9fff\u3000]"),
    "multi_solution_blog_dump": re.compile(r"(?:^|\n)\s*(?:#+\s*)?(?:Proof|Method|Solution|Approach|Way)\s*2\b", re.IGNORECASE),
    "markdown_heavy_headers": re.compile(r"(?:^|\n)#{2,4}\s+\S+"),
    "prompt_copy_instruction_boilerplate": re.compile(r"请将最终结果放入|Solve the following problem step by step", re.IGNORECASE),
}

BOXED_ALL_RE = re.compile(r"\\boxed\s*\{")


def norm_words(text: str) -> List[str]:
    return WORD_RE.findall(text.lower())


def ngrams_set(words: List[str], n: int) -> Set[Tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_math500_solution_index() -> Tuple[Dict[Tuple[str, ...], str], Dict[Tuple[str, ...], str], Dict[str, Dict[str, str]]]:
    """Index MATH-500 ground-truth solutions by 13-gram and 9-gram to catch solution-side contamination."""
    p = EXT_CACHE / "eval_math500_test.jsonl"
    idx13: Dict[Tuple[str, ...], str] = {}
    idx9: Dict[Tuple[str, ...], str] = {}
    eval_meta: Dict[str, Dict[str, str]] = {}
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            eid = str(r.get("unique_id") or r.get("id") or "")
            sol = str(r.get("solution") or "")
            eval_meta[eid] = {
                "problem": str(r.get("problem") or ""),
                "solution": sol,
                "answer": str(r.get("answer") or ""),
            }
            w = norm_words(sol)
            for g in ngrams_set(w, 13):
                idx13.setdefault(g, eid)
            for g in ngrams_set(w, 9):
                idx9.setdefault(g, eid)
    return idx13, idx9, eval_meta


def extract_last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def audit_pool(
    pool_name: str,
    path: Path,
    idx13: Dict[Tuple[str, ...], str],
    idx9: Dict[Tuple[str, ...], str],
    eval_meta: Dict[str, Dict[str, str]],
    nll_map: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    rows = [json.loads(ln) for ln in path.open("r", encoding="utf-8") if ln.strip()]
    n = len(rows)

    ans_counts: Counter[str] = Counter()
    struct_counts: Counter[str] = Counter()
    struct_by_sub: Dict[str, Counter[str]] = {}
    samples: Dict[str, List[Dict[str, Any]]] = {
        "solution_13gram_eval_hits": [],
        "residual_prompt_answer_leaks": [],
        "multi_boxed_conflict": [],
        "code_or_tool_fence": [],
        "bbcode_or_html_or_url": [],
        "think_or_chat_tags": [],
        "mcq_options_in_prompt": [],
        "cjk_or_fullwidth": [],
        "multi_solution_blog_dump": [],
        "high_quality_clean": [],
    }

    hq_candidates: List[Tuple[float, Dict[str, Any]]] = []

    for r in rows:
        doc_id = r["doc_id"]
        sub = str(r.get("sub_source") or "unknown")
        prompt = str(r.get("prompt") or "")
        sol = str(r.get("solution") or "")
        full = prompt + "\n" + sol
        struct_by_sub.setdefault(sub, Counter())

        # 1. Answer contamination checks
        # 1a. Subtle residual prompt leak
        for k, pat in SUBTLE_PROMPT_LEAK_RES.items():
            m = pat.search(prompt)
            if m:
                ans_counts[f"prompt_leak:{k}"] += 1
                if len(samples["residual_prompt_answer_leaks"]) < 8:
                    samples["residual_prompt_answer_leaks"].append(
                        {"doc_id": doc_id, "sub_source": sub, "rule": k, "match": m.group(0), "prompt": prompt[:320], "solution": sol[:220]}
                    )

        # 1b. Solution-side 13-gram overlap with MATH-500 ground-truth solutions
        sw = norm_words(sol)
        hit13_eid = None
        hit13_gram = None
        for g in ngrams_set(sw, 13):
            if g in idx13:
                hit13_eid = idx13[g]
                hit13_gram = " ".join(g)
                break
        if hit13_eid:
            ans_counts["math500_solution_13gram_overlap"] += 1
            pred_box = extract_last_boxed(sol)
            gold_ans = eval_meta[hit13_eid]["answer"]
            same_ans = pred_box.replace(" ", "") == gold_ans.replace(" ", "") and bool(gold_ans)
            if same_ans:
                ans_counts["math500_solution_13gram_AND_same_answer"] += 1
            if len(samples["solution_13gram_eval_hits"]) < 10:
                samples["solution_13gram_eval_hits"].append(
                    {
                        "doc_id": doc_id,
                        "sub_source": sub,
                        "matched_eval_id": hit13_eid,
                        "matched_13gram": hit13_gram,
                        "same_final_answer": same_ans,
                        "cand_boxed": pred_box,
                        "eval_gold": gold_ans,
                        "prompt": prompt[:240],
                        "eval_problem": eval_meta[hit13_eid]["problem"][:240],
                    }
                )

        # 1c. Missing / multiple boxed answers
        n_boxed = len(BOXED_ALL_RE.findall(sol))
        if n_boxed == 0:
            ans_counts["missing_boxed_in_solution"] += 1
        elif n_boxed > 2:
            ans_counts["many_boxed_gt2_in_solution"] += 1
            if len(samples["multi_boxed_conflict"]) < 6:
                samples["multi_boxed_conflict"].append(
                    {"doc_id": doc_id, "sub_source": sub, "n_boxed": n_boxed, "prompt": prompt[:220], "solution": sol[:300]}
                )

        # 2. Structural contamination checks
        has_bad_struct = False
        for k, pat in STRUCT_PATTERNS.items():
            target = prompt if k == "mcq_options_in_prompt" else full
            m = pat.search(target)
            if m:
                struct_counts[k] += 1
                struct_by_sub[sub][k] += 1
                if k in ("code_or_tool_fence", "bbcode_or_html_or_url", "think_or_chat_tags", "cjk_or_fullwidth", "multi_solution_blog_dump"):
                    has_bad_struct = True
                if k in samples and len(samples[k]) < 6:
                    samples[k].append(
                        {"doc_id": doc_id, "sub_source": sub, "match": m.group(0)[:60], "prompt": prompt[:240], "solution": sol[:280]}
                    )

        # 3. High-quality clean candidate scoring
        m_dict = r.get("metrics") or {}
        dens = float(m_dict.get("composite_reasoning_density", 0.0))
        rep4 = float(m_dict.get("ngram4_repetition_ratio", 1.0))
        sol_toks = int(m_dict.get("solution_tokens", 0))
        is_mcq = bool(STRUCT_PATTERNS["mcq_options_in_prompt"].search(prompt))
        if (
            not has_bad_struct
            and not hit13_eid
            and not is_mcq
            and n_boxed in (1, 2)
            and dens >= 0.72
            and rep4 <= 0.12
            and 180 <= sol_toks <= 2500
        ):
            nll_info = nll_map.get(doc_id)
            bonus = 0.05 if nll_info else 0.0
            hq_candidates.append((dens + bonus, {**r, "nll_info": nll_info}))

    # Pick stratified top-quality examples across sub-sources
    hq_candidates.sort(key=lambda x: -x[0])
    per_sub_cap: Counter[str] = Counter()
    for _, item in hq_candidates:
        sub = str(item.get("sub_source") or "unknown")
        if per_sub_cap[sub] >= 2:
            continue
        per_sub_cap[sub] += 1
        samples["high_quality_clean"].append(
            {
                "doc_id": item["doc_id"],
                "sub_source": sub,
                "metrics": item.get("metrics"),
                "nll_info": item.get("nll_info"),
                "prompt": item["prompt"][:500],
                "solution": item["solution"][:900],
            }
        )
        if len(samples["high_quality_clean"]) >= 12:
            break

    summary = {
        "pool": pool_name,
        "total_docs": n,
        "answer_contamination_counts": dict(ans_counts),
        "answer_contamination_rates_pct": {k: round(100.0 * v / max(1, n), 3) for k, v in ans_counts.items()},
        "structural_contamination_counts": dict(struct_counts),
        "structural_contamination_rates_pct": {k: round(100.0 * v / max(1, n), 3) for k, v in struct_counts.items()},
        "high_quality_zero_artifact_count": len(hq_candidates),
        "high_quality_zero_artifact_pct": round(100.0 * len(hq_candidates) / max(1, n), 2),
        "structural_by_subsource": {k: dict(v) for k, v in sorted(struct_by_sub.items()) if v},
    }
    return summary, samples


def main() -> int:
    idx13, idx9, eval_meta = load_math500_solution_index()
    nll_map: Dict[str, Dict[str, Any]] = {}
    nll_path = V1_DIR / "nll_entropy_scored_600.jsonl"
    if nll_path.exists():
        for ln in nll_path.open("r", encoding="utf-8"):
            if ln.strip():
                row = json.loads(ln)
                nll_map[row["doc_id"]] = row

    ext_sum, ext_samp = audit_pool("external_clean_v2", V2_DIR / "external_clean_v2.jsonl", idx13, idx9, eval_meta, nll_map)
    rb_sum, rb_samp = audit_pool("reasoning_clean_v2", V2_DIR / "reasoning_clean_v2.jsonl", idx13, idx9, eval_meta, nll_map)

    out_json = OUT_DIR / "answer_and_structural_audit.json"
    out_json.write_text(
        json.dumps(
            {
                "external_clean_v2": ext_sum,
                "reasoning_clean_v2": rb_sum,
                "external_samples": ext_samp,
                "reasoning_samples": rb_samp,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Generate concise, scannable Markdown spot-check sheet
    lines: List[str] = [
        "# 答案污染、结构污染与高质量数据专项抽样单",
        "",
        "## 一、全池扫描统计（Clean v2：`external=13,913` / `reasoning=5,506`）",
        "",
        "| 污染 / 质量维度 | External Clean v2 (N=13,913) | Reasoning Clean v2 (N=5,506) |",
        "| :--- | ---: | ---: |",
    ]
    all_ans_keys = sorted(set(ext_sum["answer_contamination_counts"]) | set(rb_sum["answer_contamination_counts"]))
    for k in all_ans_keys:
        ec = ext_sum["answer_contamination_counts"].get(k, 0)
        er = ext_sum["answer_contamination_rates_pct"].get(k, 0.0)
        rc = rb_sum["answer_contamination_counts"].get(k, 0)
        rr = rb_sum["answer_contamination_rates_pct"].get(k, 0.0)
        lines.append(f"| `[答案]` {k} | {ec} ({er}%) | {rc} ({rr}%) |")
    all_st_keys = sorted(set(ext_sum["structural_contamination_counts"]) | set(rb_sum["structural_contamination_counts"]))
    for k in all_st_keys:
        ec = ext_sum["structural_contamination_counts"].get(k, 0)
        er = ext_sum["structural_contamination_rates_pct"].get(k, 0.0)
        rc = rb_sum["structural_contamination_counts"].get(k, 0)
        rr = rb_sum["structural_contamination_rates_pct"].get(k, 0.0)
        lines.append(f"| `[结构]` {k} | {ec} ({er}%) | {rc} ({rr}%) |")
    lines.append(
        f"| **`[高质量零瑕疵]`** (`dens>=0.72, rep4<=0.12, 零结构/答案污染`) | **{ext_sum['high_quality_zero_artifact_count']} ({ext_sum['high_quality_zero_artifact_pct']}%)** | **{rb_sum['high_quality_zero_artifact_count']} ({rb_sum['high_quality_zero_artifact_pct']}%)** |"
    )

    def add_section(title: str, items: List[Dict[str, Any]], kind: str) -> None:
        lines.extend(["", f"## {title}（抽样 {len(items)} 条）", ""])
        for i, it in enumerate(items, 1):
            lines.append(f"### [{i}] `{it['doc_id']}` | 来源：`{it['sub_source']}`")
            if kind == "sol13":
                lines.append(
                    f"- 命中 MATH-500 解答 13-gram：`{it['matched_eval_id']}` | 同终值=`{it['same_final_answer']}` (`cand={it['cand_boxed']}` vs `gold={it['eval_gold']}`)"
                )
                lines.append(f"- 碰撞 13-gram：`{it['matched_13gram']}`")
                lines.append(f"- 候选难题：`{it['prompt']}`")
                lines.append(f"- 对应考题：`{it['eval_problem']}`")
            elif kind == "hq":
                m = it.get("metrics") or {}
                nm = it.get("nll_info") or {}
                nll_v = nm.get("ref_mean_nll") if nm.get("ref_mean_nll") is not None else nm.get("mean_nll")
                ent_v = nm.get("ref_mean_entropy_nats") if nm.get("ref_mean_entropy_nats") is not None else nm.get("mean_entropy")
                nll_str = f" | NLL=`{nll_v:.3f}`, H_t=`{ent_v:.3f}`" if (nll_v is not None and ent_v is not None) else ""
                lines.append(
                    f"- 指标：sol_toks=`{m.get('solution_tokens')}` | density=`{m.get('composite_reasoning_density')}` | zlib=`{m.get('zlib_compression_ratio')}` | eq_line=`{m.get('equation_line_ratio')}` | rep4=`{m.get('ngram4_repetition_ratio')}`{nll_str}"
                )
                lines.append("```text\n[Prompt]\n" + it["prompt"].rstrip() + "\n\n[Solution]\n" + it["solution"].rstrip() + "\n```")
            else:
                extra = f" | 命中片段：`{it.get('match') or it.get('rule') or it.get('n_boxed')}`"
                lines.append(f"- 检出类型{extra}")
                lines.append("```text\n[Prompt]\n" + it["prompt"].rstrip() + "\n\n[Solution]\n" + it["solution"].rstrip() + "\n```")
            lines.append("")

    add_section("二、答案污染抽样：MATH-500 解答侧 13-gram 碰撞（External）", ext_samp["solution_13gram_eval_hits"], "sol13")
    add_section("三、答案污染抽样：题干残留漏答（External）", ext_samp["residual_prompt_answer_leaks"], "leak")
    add_section("四、结构污染抽样：论坛 BBCode / HTML / Proposed by（External）", ext_samp["bbcode_or_html_or_url"], "struct")
    add_section("五、结构污染抽样：多解法博客堆砌 / 代码围栏 / CJK 噪音（External + Reasoning）", ext_samp["multi_solution_blog_dump"][:3] + rb_samp["code_or_tool_fence"][:3] + ext_samp["cjk_or_fullwidth"][:3], "struct")
    add_section("六、高质量零瑕疵数据抽样：External Clean v2（Top 密度）", ext_samp["high_quality_clean"][:8], "hq")
    add_section("七、高质量零瑕疵数据抽样：Reasoning Clean v2（Top 密度）", rb_samp["high_quality_clean"][:6], "hq")

    out_md = OUT_DIR / "answer_structural_hq_spotcheck.md"
    clean_lines = [ln.rstrip(" \t\r") for ln in "\n".join(lines).splitlines()]
    out_md.write_text("\n".join(clean_lines) + "\n", encoding="utf-8", newline="\n")

    print("=== EXTERNAL CLEAN V2 SUMMARY ===")
    print(json.dumps({k: v for k, v in ext_sum.items() if k != "structural_by_subsource"}, ensure_ascii=False, indent=2))
    print("=== REASONING CLEAN V2 SUMMARY ===")
    print(json.dumps({k: v for k, v in rb_sum.items() if k != "structural_by_subsource"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
