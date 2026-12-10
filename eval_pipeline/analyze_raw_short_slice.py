"""Count short responses and missing formula markers in the saved 3,000-question Raw arm."""

import re
from pathlib import Path

from menv_v2.schemas import read_jsonl
from menv_v2.verifier import _extract_math_spans

OUTPUT = Path(__file__).parent / "outputs"
RELATION = re.compile(r"[=<>≤≥≠≈→⇒]|\\(?:geq?|leq?|ne[q]?|approx|equiv|implies|iff|rightarrow|Rightarrow)\b")
EXPRESSION = re.compile(r"\\(?:int|frac|sqrt|sin|cos|log|ln)\b|[+*/^]|(?<=\w)-(?=\w)")
DISPLAY = re.compile(r"\$\$(.*?)\$\$|\\\[(.*?)\\\]", re.S)
ENVIRONMENT = re.compile(r"\\begin\{(align\*?|equation\*?|gather\*?)\}(.*?)(?:\\end\{\1\}|\Z)", re.S)
FINAL = re.compile(r"(?:final\s+(?:answer|result|solution)(?:\s+(?:is|set))?\s*[:：]|\bfinal\s+answer\s+is\b)", re.I)
BARE_RELATION = re.compile(r"(?<=[\w)\]}])\s*(?:[=<>≤≥≠≈→⇒]|\\(?:geq?|leq?|neq|approx)\b)\s*(?=[\w\\({[+\-−])")


def normalize(text):
    return re.sub(r"[\s&,]|\\(?:left|right|[,;!]|quad\b|qquad\b)", "", text).strip(".:;")


def has_formula(row, prompt):
    raw = row["raw_output"]
    extracted = row["verification_record"]["extracted_ans"]
    final_headers = list(FINAL.finditer(raw))
    if final_headers:
        raw = raw[:final_headers[-1].start()]
    box = raw.rfind(r"\boxed{")
    if box >= 0:
        raw = raw[:box]
    if extracted and box < 0 and not final_headers:
        last_answer = raw.rfind(extracted)
        if last_answer >= 0:
            raw = raw[:last_answer]
    prompt_math = {normalize(span) for span in _extract_math_spans(prompt)}
    display = [next(value for value in match.groups() if value is not None) for match in DISPLAY.finditer(raw)]
    # The final box may appear inside an align block. Its earlier rows still
    # count when clipping the final answer leaves the block open.
    display += [line for match in ENVIRONMENT.finditer(raw) for line in re.split(r"\\\\|\n", match[2])]
    for span in set(_extract_math_spans(raw) + display):
        cleaned = normalize(span)
        if cleaned and cleaned not in prompt_math and (
            RELATION.search(span) and cleaned[-1] not in "=<>≤≥≠≈→⇒"
            or span in display and EXPRESSION.search(span)
        ):
            return True
    # Also allow formulas with no LaTeX math delimiters. Drop exact echoes and the
    # contents of math spans already considered above.
    for line in raw.splitlines():
        bare = re.sub(r"\$[^$]*\$|\\\([^\n]*?\\\)", "", line).replace("&", "").strip("$ ")
        if normalize(bare) not in prompt_math and BARE_RELATION.search(bare):
            return True
    return False


def main():
    rows = read_jsonl(OUTPUT / "real_3000" / "B0_raw_verified.jsonl")
    dataset = read_jsonl(OUTPUT / "generated_3000_problems_seed2026.jsonl")
    prompts = {row["problem_id"]: row["prompt"] for row in dataset}
    if len(rows) != 3000 or {r["problem_id"] for r in rows} != prompts.keys() or any(r["arm"] != "B0_raw" for r in rows):
        raise ValueError("Expected one Raw output for each of the 3000 saved prompts.")
    labeled = [(row, row["gen_tokens"] < 200, not has_formula(row, prompts[row["problem_id"]])) for row in rows]
    groups = [
        ("全部 Raw", lambda short, no_formula: True),
        ("<200 tokens", lambda short, no_formula: short),
        ("未检出公式", lambda short, no_formula: no_formula),
        ("两个条件同时满足", lambda short, no_formula: short and no_formula),
        ("至少满足一个条件", lambda short, no_formula: short or no_formula),
        ("其余样本", lambda short, no_formula: not short and not no_formula),
    ]
    lines = [
        "# 3000 题 Raw 臂的短输出和公式切片", "",
        "复用 2048 token 档的原文、续写 token 数和既有判分。输出篇幅按严格小于 200 划分。",
        "公式通过文本标记检测，包括等式、不等式、变换箭头、有运算的独立展示公式和未加定界符的关系式。",
        "检测范围截止到终答，剔除与题面一致的公式。写法变化的题面复述可能被计入，"
        "纯文字推导或未识别的公式格式可能漏检。分组依据不要求公式正确。", "",
        "非 EQUIV 包含格式失败和截断。数学错误列使用 MATH_FAIL，分母排除 INFRA_FAIL。", "",
        "| 切片 | 占 Raw | 非 EQUIV | 数学错误（排除基础设施失败） |",
        "|---|---:|---:|---:|",
    ]

    def rate(k, n):
        return f"{k}/{n}（{k/n:.2%}）" if n else "NA"

    def summarize(cohort):
        for name, include in groups:
            selected = [r["verification_record"] for r, short, no_formula in cohort if include(short, no_formula)]
            n = len(selected)
            equiv = sum(r["outcome_grade"] == "EQUIV" for r in selected)
            infra = sum(r["reject_tag"] == "INFRA_FAIL" for r in selected)
            math_fail = sum(r["reject_tag"] == "MATH_FAIL" for r in selected)
            lines.append(f"| {name} | {rate(n, len(cohort))} | {rate(n-equiv, n)} | {rate(math_fail, n-infra)} |")

    summarize(labeled)
    lines += ["", "## 同题型对照", "",
              "短输出均出现在 Family C。以下仅在这 1000 题内比较。", "",
              "| 切片 | 占 Family C Raw | 非 EQUIV | 数学错误（排除基础设施失败） |",
              "|---|---:|---:|---:|"]
    summarize([item for item in labeled if item[0]["family"] == "parametric_simplification"])
    lines += ["", "这是 Raw 臂内的描述统计。题型、题目难度、截断和格式都可能影响比较。"]
    report = "\n".join(lines) + "\n"
    (OUTPUT / "real_3000_raw_short_slice.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
