"""Offline review of the frozen 3,000-question Raw and auto-cue arms."""

from __future__ import annotations

import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

import sympy as sp

from eval_pipeline.analyze_raw_short_slice import (
    BARE_RELATION, EXPRESSION, FINAL, RELATION, normalize,
)
from eval_pipeline.analyze_skip_error_rate import fisher_two_sided
from menv_v2.schemas import read_jsonl
from menv_v2.verifier import SymPyTimeoutError, run_with_timeout

OUTPUTS = Path(__file__).resolve().parent / "outputs"
ARMS = ("B0_raw", "B0_auto_cue")
FAMILIES = {
    "transcendental_sub_integral": "A",
    "domain_constrained_eq": "B",
    "parametric_simplification": "C",
}
SEED = 20261125
FORMULA_BLOCK = re.compile(
    r"(?P<display>\$\$(?P<dollar>.*?)\$\$|\\\[(?P<bracket>.*?)\\\]|"
    r"\\begin\{(?P<env>align\*?|aligned|eqnarray\*?|equation\*?|gather\*?|split)\}"
    r"(?P<aligned>.*?)(?:\\end\{(?P=env)\}|\Z))|"
    r"(?<!\$)\$(?!\$)(?P<inline>[^$\n]+)\$(?!\$)|\\\((?P<paren>[^\n]*?)\\\)",
    re.S,
)
CODE_FENCE = re.compile(r"^ {0,3}(?:\x60{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}(?:\x60{3,}|~{3,})[^\n]*$|\Z)", re.M | re.S)
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
X = sp.Symbol("x", real=True)
SYMBOLS = {"x": X, "C": sp.Symbol("C", real=True), "c": sp.Symbol("c", real=True)}

# Human review of all PROCESS_FAIL rows in the frozen inputs.
PROCESS_REVIEW = {
    ("B0_raw", "menv2_A_361_879d5145"):
        "u=3x³+3x−1 的导数是 9x²+3，紧接的 du 却写成 (3x²+1)dx，差了因子 3。"
        "后续积分和终值碰巧恢复正确系数，过程矛盾仍成立。",
    ("B0_raw", "menv2_A_653_49029cc5"):
        "u=2x²+4x+2 应有 du/dx=4x+4，模型写成 4x+2，"
        "并将 8x+8 错写成 4(2x+1)。终值正确，过程矛盾成立。",
    ("B0_auto_cue", "menv2_B_825_f1b1a0b3"):
        "平方根非负，必须有 2x+4≥0，即 x≥−2。模型反写 x≤−2，"
        "随后用原式代入正确保留了 x=−1，但这与它自己声明的定义域冲突。",
}

# Human review of the preselected 3×4 WRONG/EMPTY strata.
PARSE_REVIEW = {
    "menv2_A_896_839a766f": ("material_math_error", "换元后仍把随 x 变化的 1/(x−2) 当常量积分，框内原函数不同。"),
    "menv2_A_968_6f2fdc52": ("material_math_error", "框内系数 3/28，应为 3/7。导数只有正确被积式的 1/4。"),
    "menv2_A_012_8ee39aae": ("material_math_error", "框内多了随 x 变化的因子，源于换元后错误约分并把 x 当常量。"),
    "menv2_B_394_f6c05a8b": ("material_math_error", "清分母后的展开错。框内如实提取三个根，其中只有 0 正确，漏写 3。"),
    "menv2_B_513_7cd8a3fc": ("material_math_error", "清分母步骤漏项。框内只有 −16/9，而原式的解为 5。"),
    "menv2_B_634_2b47b898": ("material_math_error", "输出的因式分解与其三次式不符，框内三个根都不是标准根。"),
    "menv2_B_301_a72f524a": ("material_math_error", "明确框出空集。代入 x=7 时 147−196+50=1，不是 0，误删有效根。"),
    "menv2_B_045_01ac0048": ("material_math_error", "明确框出空集。代入 x=7 时根号下是 36，不是 32，误删有效根。"),
    "menv2_B_601_b880b988": ("material_math_error", "明确框出空集。根号内不等式的阈值算错，x=6 实际满足原式。附带代码未执行。"),
    "menv2_C_511_76c1080d": ("material_math_error", "符号选择正确，乘积中的 x 项展开错。框内有无关分式，正确结果 x−11。"),
    "menv2_C_219_64346ae0": ("domain_equiv_false_reject",
        "在 −4<x<0，|x+4|=x+4 且 |x|=−x。框内 3|x+4|+3|x|−x−4 恒等于 8−x。"
        "提取及语法解析正确，Layer 2 未使用题设区间判等。"),
    "menv2_C_969_33ca0aad": ("domain_equiv_false_reject",
        "在 0<x<6，|x−6|=6−x。框内 4x+3|x−6|−18 恒等于 x。"
        "提取及语法解析正确，Layer 2 未使用题设区间判等。"),
}


def preanswer(row):
    """Return prose/math before the final answer, using a no-box fallback."""
    text = CODE_FENCE.sub("", row["raw_output"])
    box_starts = [m.start() for m in BOX.finditer(text)]
    if box_starts:
        return text[:box_starts[-1]]
    headers = list(FINAL.finditer(text))
    if headers:
        return text[:headers[-1].start()]
    answer = row["verification_record"]["extracted_ans"]
    if answer and (at := text.rfind(answer)) >= 0:
        if re.fullmatch(r"[\s$\\\])}.,;:*]*", text[at+len(answer):]):
            return text[:at]
    return text


def formula_lines(row, prompt):
    """Count distinct non-echo formula lines. Each align row counts separately."""
    text = preanswer(row)
    echoes = set()
    for match in FORMULA_BLOCK.finditer(prompt):
        echoes.add(normalize(next(value for name in ("dollar", "bracket", "aligned", "inline", "paren")
                                  if (value := match[name]) is not None)))
    seen = set()
    inline_at = {}

    def usable(span, allow_expression):
        cleaned = normalize(span).lstrip("=")
        if (not cleaned or cleaned in echoes or cleaned.endswith(tuple("=<>≤≥≠≈→⇒"))
                or not re.search(r"[\da-zA-Z]", cleaned)):
            return None
        if RELATION.search(span) or (allow_expression and EXPRESSION.search(span)):
            return cleaned
        return None

    for match in FORMULA_BLOCK.finditer(text):
        inline = match["inline"] or match["paren"]
        if inline is not None:
            start = text.rfind("\n", 0, match.start()) + 1
            end = text.find("\n", match.end())
            tail = text[match.end():end] if end >= 0 else text[match.end():]
            standalone = not (text[start:match.start()].strip() or tail.strip(" \t.,;"))
            if key := usable(inline, standalone):
                line = text.count("\n", 0, match.start())
                inline_at.setdefault(line, []).append(key)
        else:
            block = next(match[name] for name in ("dollar", "bracket", "aligned") if match[name] is not None)
            for part in re.split(r"\\\\", block):
                if key := usable(part, True):
                    seen.add(key)
    # Preserve line numbering while blanking explicit math spans. A physical
    # line with multiple inline or bare formulas still contributes one row.
    residue = FORMULA_BLOCK.sub(lambda m: "\n" * m[0].count("\n"), text)
    for index, line in enumerate(residue.split("\n")):
        bare = line.replace("&", "").strip("$ ")
        keys = inline_at.get(index, [])
        if BARE_RELATION.search(bare) and (key := usable(bare, False)):
            keys.append(key)
        if keys and not any(key in seen for key in keys):
            seen.add(keys[0])
    return len(seen)


def family(row):
    return FAMILIES[row["family"]]


def ratio_subtype(pred, gold):
    deriv = sp.diff(pred, X)
    if deriv == 0:
        return "A_zero_derivative", {"derivative": "0"}
    if deriv.free_symbols - {X}:
        return "A_unresolved_symbols", {"symbols": sorted(map(str, deriv.free_symbols - {X}))}
    ratio = sp.factor_terms(deriv / gold)
    if ratio.free_symbols:
        # Values that differ rule out a constant. Exact symbolic cancellation
        # is required before assigning a coefficient or sign subtype.
        values = []
        for x in (-2, -1, sp.Rational(1, 3), 1, 2):
            value = ratio.subs(X, x).evalf(35)
            if value.is_finite and value.is_real:
                values.append(value)
                if abs(value-values[0]) > sp.Float("1e-22") * max(1, abs(value), abs(values[0])):
                    return "A_integral_structure", {"test": "nonconstant_derivative_ratio"}
        ratio = sp.simplify(ratio)
    if ratio.is_real and ratio.is_finite and not ratio.free_symbols:
        kind = "A_equiv_candidate" if ratio == 1 else "A_sign_only" if ratio == -1 else "A_constant_factor"
        return kind, {"derivative_ratio": str(ratio)}
    return "A_integral_structure", {"test": "no_real_constant_ratio"}


def sign_terms(problem):
    """Weighted, correctly signed terms and unaffected offset for the C generator."""
    p = problem["provenance"]["params"]
    a, c1, c2 = p.get("a"), p["c1"], p["c2"]
    subtype = problem["certificate"]["subtype"]
    if subtype == "abs_radical_interval":
        b, d = p["b"], p["d"]
        terms = [c1*(X-a), c2*(b-X), p["c3"]*(X-d if p["side"] == "left" else d-X)]
        return terms, 0, (sp.Integer(a), sp.Integer(b)), {}
    if subtype == "radical_rational_cancel":
        upward = p["direction"] == "gt"
        interval = (sp.Integer(a), sp.oo) if upward else (-sp.oo, sp.Integer(a))
        return [(1 if upward else -1)*c1*(X+p["b"])], c2*(X+a), interval, {}
    quad = p["quad"]
    cos_sign, sin_sign = {2: (-1, 1), 3: (-1, -1), 4: (1, -1)}[quad]
    cos, sin = sp.cos(X), sp.sin(X)
    return ([c1*cos_sign*cos, c2*sin_sign*sin], p["c3"]*cos+p["c4"]*sin,
            ((quad-1)*sp.pi/2, quad*sp.pi/2), {cos: cos_sign, sin: sin_sign})


def refine_on_interval(expr, interval, trig_sign):
    """Resolve Abs of linear factors or known quadrant functions on the full interval."""
    lo, hi = interval
    def principal_sqrt(power):
        base = power.base
        if base.is_polynomial(X):
            return sp.sqrt(sp.factor(base))
        for fn, other in ((sp.sin(X), sp.cos(X)), (sp.cos(X), sp.sin(X))):
            if sp.expand(base-(1-fn**2)) == 0:
                return sp.Abs(other)
        return power

    expr = expr.replace(lambda t: t.is_Pow and t.exp == sp.S.Half, principal_sqrt)
    replacements = {}
    for atom in expr.atoms(sp.Abs):
        arg = atom.args[0]
        if arg in trig_sign:
            replacements[atom] = trig_sign[arg]*arg
        elif -arg in trig_sign:
            replacements[atom] = -trig_sign[-arg]*arg
        elif arg.is_polynomial(X):
            affine = sp.Poly(arg, X)
            if affine.degree() != 1:
                continue
            slope, offset = affine.all_coeffs()
            if slope.is_real is not True:
                continue
            root = -offset/slope
            if (root-lo).is_extended_nonpositive:
                replacements[atom] = sp.sign(slope)*arg
            elif (root-hi).is_extended_nonnegative:
                replacements[atom] = -sp.sign(slope)*arg
    return expr.xreplace(replacements)


def c_subtype(pred, problem):
    terms, offset, interval, trig_sign = sign_terms(problem)
    resolved = sp.cancel(refine_on_interval(pred, interval, trig_sign))
    gold = sp.sympify(problem["gold_answer"]["exprs"][0], locals=SYMBOLS)
    if sp.cancel(resolved-gold) == 0:
        return "C_domain_equiv_candidate", {"interval": list(map(str, interval)), "resolved": str(resolved)}
    for signs in itertools.product((1, -1), repeat=len(terms)):
        if -1 in signs and sp.cancel(resolved-offset-sum(s*t for s, t in zip(signs, terms))) == 0:
            return "C_sign_flip_signature", {"term_signs_relative_to_gold": signs, "resolved": str(resolved)}
    return "C_other_algebra_signature", {"resolved": str(resolved)}


def subtype(row, problem):
    vr = row["verification_record"]
    fam, grade, reject = family(row), vr["outcome_grade"], vr["reject_tag"]
    detail = (vr["error_detail"] or {}).get("layer2", {})
    if reject == "INFRA_FAIL":
        return f"{fam}_{grade.lower()}", {"stop_reason": row["stop_reason"], **(vr["error_detail"] or {})}
    if reject == "PROCESS_FAIL":
        return f"{fam}_process_fail", {"failed_gates": [g for g, v in vr["gate_results"].items() if v == "FAIL"]}
    if reject != "MATH_FAIL":
        raise ValueError(f"Unexpected failure tag for {row['problem_id']}: {reject}")
    if fam == "B":
        return f"B_{grade.lower()}", detail
    def compare():
        pred = sp.sympify(detail["pred_parsed"], locals=SYMBOLS)
        if fam == "A":
            gold = sp.sympify(problem["gold_answer"]["integrand"], locals=SYMBOLS)
            return ratio_subtype(pred, gold)
        return c_subtype(pred, problem)
    try:
        return run_with_timeout(compare, timeout_sec=1.0)
    except (SymPyTimeoutError, KeyError, ValueError, TypeError, NotImplementedError, sp.SympifyError) as exc:
        return f"{fam}_diagnostic_unresolved", {"diagnostic_error": f"{type(exc).__name__}: {exc}"}


def rate(count, total):
    return f"{count}/{total} ({count/total:.2%})" if total else f"{count}/0 (NA)"


def ptext(p):
    return f"{p:.5g}" if p is not None else "NA"


def add_quote(lines, raw, full=False):
    if not full and len(raw) > 1200:
        raw = raw[:650] + "\n[中段省略]\n" + raw[-500:]
    lines.extend(["~~~~text", raw.rstrip(), "~~~~", ""])


def summarize_slices(lines, panels):
    lines.extend(["## 真跳步上限切片", "",
                  "切片及互补组分母均排除 INFRA_FAIL。错误率以 MATH_FAIL 为事件，"
                  "PROCESS_FAIL 仍计入分母。<2 行包含 0 行和 1 行。", "",
                  "| Arm | 切片 | 占非 INFRA | 捕获该 Arm 全部 MATH_FAIL | 切片 MATH_FAIL 率 | 互补组 MATH_FAIL 率 | Fisher 双侧 p |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for arm, records in panels.items():
        eligible = [r for r in records if r["verification_record"]["reject_tag"] != "INFRA_FAIL"]
        all_errors = sum(r["verification_record"]["reject_tag"] == "MATH_FAIL" for r in eligible)
        for name, match in (
            ("<200 tokens", lambda r: r["gen_tokens"] < 200),
            ("<2 公式行", lambda r: r["formula_lines"] < 2),
            ("二者满足其一", lambda r: r["gen_tokens"] < 200 or r["formula_lines"] < 2),
        ):
            subset = [r for r in eligible if match(r)]
            a = sum(r["verification_record"]["reject_tag"] == "MATH_FAIL" for r in subset)
            n, other = len(subset), len(eligible)-len(subset)
            c = all_errors-a
            lines.append(f"| {arm} | {name} | {rate(n,len(eligible))} | {rate(a,all_errors)} | "
                         f"{rate(a,n)} | {rate(c,other)} | {ptext(fisher_two_sided(a,n-a,c,other-c))} |")
    lines.extend(["", "两个切片是可见的极端形态。正文较长或含公式的回答仍可能省掉某个关键步骤。"
                  "Fisher 结果用于描述该切片在本数据中的关联，题型和题目难度未被控制。", ""])


def summarize_layer3(lines, panels):
    observed = {(arm, r["problem_id"]): r for arm, rows in panels.items() for r in rows
                if r["verification_record"]["reject_tag"] == "PROCESS_FAIL"}
    if observed.keys() != PROCESS_REVIEW.keys():
        raise ValueError(f"PROCESS_FAIL review does not cover these input rows: {observed.keys()}")
    lines.extend(["## PROCESS_FAIL 逐条全检", "",
                  "3 条均有可定位的过程矛盾，观察到的误杀为 0/3。就本批次而言，"
                  "若完全不看原文、把所有 PROCESS_FAIL 都算作误杀，原始上限为 Raw 2/3000，Auto 1/3000。"
                  "全检后，已确认的误杀为两臂各 0/3000。单独估计未来误杀率需要更大样本。", ""])
    for (arm, pid), row in observed.items():
        lines.extend([f"### {arm} / {pid}", "", PROCESS_REVIEW[arm, pid], ""])
        add_quote(lines, row["raw_output"], full=True)

    lines.extend(["## Gate Recall 代理", "",
                  "分母是 accept=True 且 has_not_found_gate=True 的作答。"
                  "代理命中需 ≥250 tokens 且 ≥3 个有效公式行。"
                  "该统计衡量漏 Gate 的作答中有多少写了较完整的数学文字。"
                  "它不提供真正的 Gate recall，需要逐 Gate 标注原文是否确实执行该步。", "",
                  "| Arm | Family | accept | accept 中有 NOT_FOUND | 代理命中 / NOT_FOUND | NOT_FOUND 最多的 Gate |",
                  "|---|---|---:|---:|---:|---|"])
    rng = random.Random(SEED)
    samples = []
    for arm, records in panels.items():
        for fam in ("A", "B", "C", "全部"):
            accepted = [r for r in records if r["verification_record"]["accept"] and (fam == "全部" or family(r) == fam)]
            missing = [r for r in accepted if r["verification_record"]["has_not_found_gate"]]
            hits = [r for r in missing if r["gen_tokens"] >= 250 and r["formula_lines"] >= 3]
            gates = Counter(g for r in missing for g, status in r["verification_record"]["gate_results"].items()
                            if status == "NOT_FOUND")
            high = ", ".join(f"{g} {n}" for g, n in gates.most_common(2))
            lines.append(f"| {arm} | {fam} | {len(accepted)} | {rate(len(missing),len(accepted))} | "
                         f"{rate(len(hits),len(missing))} | {high} |")
            if fam != "全部":
                wanted = 4 if fam == "A" else 3
                misses = [r for r in missing if r not in hits]
                preview = rng.sample(misses, min(1,len(misses))) + rng.sample(hits, min(wanted-min(1,len(misses)),len(hits)))
                if len(preview) < wanted:
                    preview += rng.sample([r for r in missing if r not in preview], wanted-len(preview))
                samples.extend((arm, fam, r) for r in preview)
    if len(samples) != 20:
        raise ValueError(f"Expected 20 previews, got {len(samples)}")
    lines.extend(["", "### 20 条分层原文预览", "",
                  "每臂 A/B/C 各 4/3/3 条。每层有代理未命中的样本时抽其中 1 条。", ""])
    for arm, fam, row in samples:
        vr = row["verification_record"]
        lines.extend([f"#### {arm} / {fam} / {row['problem_id']}", "",
                      f"{row['gen_tokens']} tokens，{row['formula_lines']} 行，Gate {vr['gate_results']}", ""])
        add_quote(lines, row["raw_output"])


def summarize_failures(lines, rows, problems):
    failures = sorted((r for r in rows if not r["verification_record"]["accept"]), key=lambda r: r["problem_id"])
    counts = Counter(family(r) for r in failures)
    if counts != {"A": 575, "B": 243, "C": 181}:
        raise ValueError(f"Unexpected Auto Cue failure counts: {counts}")
    breakdown = {fam: Counter() for fam in counts}
    result_rows = []
    for row in failures:
        p = problems[row["problem_id"]]
        vr = row["verification_record"]
        label, evidence = subtype(row, p)
        breakdown[family(row)][label] += 1
        result_rows.append({"problem_id": row["problem_id"], "family": family(row),
                            "generator_subtype": p["certificate"]["subtype"], "accept": vr["accept"],
                            "reject_tag": vr["reject_tag"], "outcome_grade": vr["outcome_grade"],
                            "subtype": label, "gen_tokens": row["gen_tokens"], "formula_lines": row["formula_lines"],
                            "extracted_answer": vr["extracted_ans"], "evidence": evidence})
    lines.extend(["## Auto Cue 999 条失败的诊断", "",
                  "保留原始 accept/reject_tag。A 比较框内原函数求导与被积式的比值。"
                  "C 按完整题设区间消去可证的绝对值，再与正确式及反号候选做符号比较。"
                  "命中反号候选只说明终式相符，未命中的剩余代数差异也可能包含多种错误。"
                  "区间等价候选需核对原文和定义点。B 沿用原始根集合分级。", "",
                  "| Family | 子类 | 条数 |", "|---|---|---:|"])
    for fam, categories in breakdown.items():
        for label, n in categories.most_common():
            lines.append(f"| {fam} | {label} | {n} |")

    rng = random.Random(SEED)
    reviewed = []
    lines.extend(["", "### 12 条 WRONG / EMPTY 原文复核", "",
                  "Family A WRONG、B WRONG、B EMPTY、C WRONG 各抽 3 条，固定种子。"
                  "其中 2 条是已确认的定义域等价漏判，0 条是新的答案提取或语法解析误杀。", ""])
    for fam, grade in (("A","WRONG"), ("B","WRONG"), ("B","EMPTY"), ("C","WRONG")):
        cohort = [r for r in failures if family(r) == fam and r["verification_record"]["outcome_grade"] == grade]
        for row in rng.sample(cohort, 3):
            pid = row["problem_id"]
            label, comment = PARSE_REVIEW[pid]
            reviewed.append({"problem_id": pid, "review": label, "comment": comment})
            lines.extend([f"#### {pid} / {grade}", "", comment, ""])
            add_quote(lines, row["raw_output"])
    if {r["problem_id"] for r in reviewed} != PARSE_REVIEW.keys():
        raise ValueError("The 12 frozen manual checks no longer match the sample.")
    return {"arm": "B0_auto_cue", "total": len(failures), "family_counts": dict(counts),
            "subtype_counts": {fam: dict(categories) for fam, categories in breakdown.items()},
            "manual_wrong_empty_audit": reviewed, "rows": result_rows}


def main():
    problems = {p["problem_id"]: p for p in read_jsonl(OUTPUTS / "generated_3000_problems_seed2026.jsonl")}
    panels = {}
    for arm in ARMS:
        rows = sorted(read_jsonl(OUTPUTS / "real_3000" / f"{arm}_verified.jsonl"), key=lambda r: r["problem_id"])
        if len(rows) != 3000 or len(problems) != 3000 or {r["problem_id"] for r in rows} != problems.keys():
            raise ValueError(f"Incomplete or duplicate problem coverage in {arm}")
        for row in rows:
            vr = row["verification_record"]
            if (row["arm"] != arm or vr["accept"] != (vr["reject_tag"] == "NONE")
                    or row["family"] != problems[row["problem_id"]]["family"]
                    or vr["has_not_found_gate"] != ("NOT_FOUND" in vr["gate_results"].values())):
                raise ValueError(f"Inconsistent frozen record for {arm}/{row['problem_id']}")
            row["formula_lines"] = formula_lines(row, problems[row["problem_id"]]["prompt"])
        panels[arm] = rows
    lines = ["# 3000 题双臂 Layer 3 与跳步复核", "",
             "本地 CPU 读取两臂各 3000 条冻结作答，不重跑模型或修改判分。"
             "公式行统计截止最后一个框内答案之前，无框时用显式终答标记或末尾已提取答案作边界。"
             "独立展示式（含独占一行的单美元公式）、align 各行、同一原文行的内联或裸关系式分别计数。"
             "剔除原样题面回显、重复公式和代码块。文本计数不检查公式是否成立。", ""]
    summarize_slices(lines, panels)
    summarize_layer3(lines, panels)
    result = summarize_failures(lines, panels["B0_auto_cue"], problems)
    md = OUTPUTS / "layer3_and_skip_verdict_3000.md"
    dest = OUTPUTS / "b0_auto_cue_999_subtypes.json"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines[:18]))
    print(json.dumps(result["subtype_counts"], ensure_ascii=False))
    print(f"Saved {md} and {dest}")


if __name__ == "__main__":
    main()
