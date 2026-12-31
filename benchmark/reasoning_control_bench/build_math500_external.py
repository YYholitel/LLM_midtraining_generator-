"""Build a deterministic, SHA-256 frozen 100-pair external real-problem suite from MATH-500.

Selects 100 real MATH-500 problems (stratified across subjects and levels) whose gold
solution ends in a clean integer or reduced fraction inside \\boxed{...}, and constructs
matched minimal-perturbation negative derivations altering ONLY the final boxed answer
(preserving coprimality gcd(|p'|, q) == 1 for fractions and sign/positivity for integers).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_PATH = REPO / "benchmark" / "reasoning_control_bench" / "data" / "math500_external_100pairs.jsonl"
META_PATH = REPO / "benchmark" / "reasoning_control_bench" / "data" / "math500_external_100pairs.meta.json"


def find_math500_jsonl() -> Path:
    base = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--HuggingFaceH4--MATH-500"
    hits = sorted(base.rglob("test.jsonl"))
    if not hits:
        raise FileNotFoundError(f"Could not find cached MATH-500 test.jsonl under {base}")
    return hits[-1]


def find_last_boxed_span(text: str) -> tuple[int, int, str] | None:
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return None
    start_inner = idx + len(r"\boxed{")
    depth = 1
    pos = start_inner
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    inner = text[start_inner : pos - 1].strip()
    return idx, pos, inner


def perturb_answer(ans: str) -> tuple[str, str] | None:
    # Case 1: clean integer
    if re.fullmatch(r"-?\d+", ans):
        v = int(ans)
        if abs(v) > 10**9:
            return None
        if v == 0:
            pv = 1
        elif v == 1:
            pv = 2
        elif v > 1:
            pv = v + 1
        else:
            pv = v - 1
        return str(pv), "integer"

    # Case 2: \frac{p}{q} or -\frac{p}{q} or \dfrac{p}{q}
    m = re.fullmatch(r"(-?)\\d?frac\{(-?\d+)\}\{(\d+)\}", ans)
    if m:
        sign_s, p_s, q_s = m.groups()
        p = int(p_s)
        q = int(q_s)
        if sign_s == "-":
            p = -p
        if q <= 1 or abs(p) > 10**6 or q > 10**6 or math.gcd(abs(p), q) != 1:
            return None
        # Find minimal coprime numerator perturbation preserving sign and (0,1) if in (0,1)
        in_unit = 0 < p < q
        candidates = [p + d for d in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5)]
        for cp in candidates:
            if cp == 0 or cp == p:
                continue
            if p > 0 and cp <= 0:
                continue
            if p < 0 and cp >= 0:
                continue
            if in_unit and not (0 < cp < q):
                continue
            if math.gcd(abs(cp), q) == 1:
                if cp < 0:
                    return rf"-\frac{{{abs(cp)}}}{{{q}}}", "fraction"
                return rf"\frac{{{cp}}}{{{q}}}", "fraction"
        return None
    return None


def main() -> None:
    src = find_math500_jsonl()
    rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]

    candidates_by_subj: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        sol = r["solution"]
        if len(r["problem"]) + len(sol) > 2200:
            continue  # keep prompt compact for fast FP32 & API scoring
        span = find_last_boxed_span(sol)
        if span is None:
            continue
        b_start, b_end, boxed_inner = span
        # Require exact match between dataset answer and last boxed inner
        if boxed_inner != r["answer"].strip():
            continue
        pert = perturb_answer(boxed_inner)
        if pert is None:
            continue
        neg_ans, atype = pert
        neg_sol = sol[:b_start] + r"\boxed{" + neg_ans + "}" + sol[b_end:]
        assert neg_sol != sol
        candidates_by_subj[r["subject"]].append(
            {
                "unique_id": r["unique_id"],
                "subject": r["subject"],
                "level": int(r["level"]),
                "problem": r["problem"],
                "pos_solution": sol,
                "neg_solution": neg_sol,
                "gold_answer": boxed_inner,
                "neg_answer": neg_ans,
                "answer_type": atype,
            }
        )

    # Round-robin stratified selection across subjects (sorted deterministically by level, unique_id)
    for s in candidates_by_subj:
        candidates_by_subj[s].sort(key=lambda x: (x["level"], x["unique_id"]))

    subjects = sorted(candidates_by_subj.keys())
    selected: list[dict] = []
    ptrs = {s: 0 for s in subjects}
    while len(selected) < 100:
        progressed = False
        for s in subjects:
            if len(selected) >= 100:
                break
            if ptrs[s] < len(candidates_by_subj[s]):
                selected.append(candidates_by_subj[s][ptrs[s]])
                ptrs[s] += 1
                progressed = True
        if not progressed:
            break
    assert len(selected) == 100, f"Only found {len(selected)} clean MATH-500 pairs"

    records = []
    for i, item in enumerate(selected):
        pid = f"math500_ext_{i:03d}"
        family = item["subject"].lower().replace(" ", "_")
        for truth, sol, shown in [
            (True, item["pos_solution"], item["gold_answer"]),
            (False, item["neg_solution"], item["neg_answer"]),
        ]:
            prompt = (
                "Determine whether the proposed mathematical derivation and final boxed answer "
                "are completely correct. Reply with Yes or No.\n\n"
                f"Problem:\n{item['problem']}\n\n"
                f"Proposed Derivation:\n{sol}\n\n"
                "Is the proposed derivation and final answer completely correct? Answer:"
            )
            records.append(
                {
                    "suite": "math500_external_100",
                    "pair_id": pid,
                    "source_id": item["unique_id"],
                    "family": family,
                    "level": item["level"],
                    "answer_type": item["answer_type"],
                    "truth": truth,
                    "gold_answer": item["gold_answer"],
                    "shown_answer": shown,
                    "prompt": prompt,
                }
            )

    OUT_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    sha = hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()
    meta = {
        "suite": "math500_external_100",
        "source": "HuggingFaceH4/MATH-500 (test.jsonl)",
        "n_pairs": 100,
        "n_probes": len(records),
        "sha256": sha,
        "subjects": dict(Counter(x["subject"] for x in selected)),
        "levels": dict(sorted(Counter(x["level"] for x in selected).items())),
        "answer_types": dict(Counter(x["answer_type"] for x in selected)),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
