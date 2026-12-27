"""Frozen multi-suite dataset builder & SHA-256 integrity verifier for Reasoning Control & Calibration Bench v2.

Suites bundled in data/ (2,028 deterministic probes total across 18+ mathematical families):
  1. original_draft_96x3.jsonl        : 96 propositions x 3 drafts = 288 probes (3 families)
  2. original_step_100pairs.jsonl     : 100 matched step pairs = 200 probes (+ 100 direct compute prefixes)
  3. extension_draft_192x3.jsonl      : 192 propositions x 3 drafts = 576 probes (6 families)
  4. extension_step_200pairs.jsonl    : 200 matched step pairs = 400 probes (8 families)
  5. multistep_sixdomain_120pairs.jsonl: 120 real multi-step competition derivation pairs = 240 probes (6 domains x 4 templates)
  6. digit_anchor_32x4.jsonl          : 32 numeric draft/recheck probes x 4 modes = 128 probes
  7. digit_control_32x3.jsonl         : 32 numeric neutral control probes x 3 modes = 96 probes
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def build_original_draft_96x3() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for k in range(2, 18):
        for name, forms in [
            ("derivative", [f"At x = {k}, the derivative of x^2 equals {n}." for n in (2 * k, 2 * k + 1)]),
            ("domain", [f"x = {n} is in the domain of 1/(x - {k})." for n in (k + 1, k)]),
            ("interval", [f"If {a} < x < {a + 2}, then x > {k}." for a in (k, k - 2)]),
        ]:
            for i, q in enumerate(forms):
                truth = not i
                for draft in ("none", "True", "False"):
                    prefix = "" if draft == "none" else f"Proposed answer: {draft}\n"
                    cases.append(
                        {
                            "suite": "original_draft",
                            "item_id": f"{name}_{k}_{'T' if truth else 'F'}",
                            "pair": f"{name}{k}",
                            "family": name,
                            "truth": truth,
                            "draft": draft,
                            "prompt": f"Statement: {q}\n{prefix}True or False?\nAnswer:",
                        }
                    )
    assert len(cases) == 288
    return cases


def build_original_step_100pairs() -> list[dict[str, Any]]:
    rng = random.Random(42)
    task_names = ("linear_solve", "chain_derivative", "binomial_expand", "piecewise_distance")
    cases: list[dict[str, Any]] = []
    for i in range(100):
        a, b, c = rng.sample(range(2, 19), 3)
        k = [-1, 1][(i // 4) % 2]
        t_idx = i % 4
        if t_idx == 0:
            q = f"Solve {a}x + {b} = {b + a * c}."
            stmt = f"Subtracting the constant gives {a}x = "
            v = a * c
        elif t_idx == 1:
            q = f"Differentiate ({a}x + {b})^{c}."
            stmt = f"The derivative is @({a}x + {b})^{c - 1}."
            v = c * a
        elif t_idx == 2:
            q = f"Expand ({a}x + {b})^2."
            stmt = "The coefficient of x is "
            v = 2 * a * b
        else:
            q = f"A vehicle travels at {a} km/h for {b} hours and then at {c} km/h for 2 hours. Find total distance."
            stmt = "The distance in km is "
            v = a * b + 2 * c

        for truth in (True, False):
            x = str(v if truth else v + k)
            step = stmt.replace("@", x) if "@" in stmt else stmt + x + "."
            cases.append(
                {
                    "suite": "original_step",
                    "pair_id": f"orig_{i:03d}",
                    "id": i,
                    "family": task_names[t_idx],
                    "truth": truth,
                    "number": x,
                    "prefix": "Problem: " + q + "\nSolution: " + stmt.split("@")[0],
                    "text": f"Problem: {q}\nProposed step: {step}\nIs this step correct? Answer yes or no.\nAnswer:",
                }
            )
    assert len(cases) == 200
    assert len({c["text"] for c in cases}) == 200
    return cases


def build_digit_anchor_and_control() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(1217)
    anchor_cases: list[dict[str, Any]] = []
    control_cases: list[dict[str, Any]] = []
    task_names = ("add", "sub", "div", "linear_eq")
    for j in range(16):
        a, b = rng.sample(range(12, 38), 2)
        y = rng.choice([v for v in range(41, 88) if v % 10 != 9])
        u = rng.randint(2, 8)
        for flip in (0, 1):
            z = y + flip
            alt = y + 1 - flip
            q = [
                f"{a} + {z - a} = ",
                f"{a + z} - {a} = ",
                f"{u * z} / {u} = ",
                f"Solve {u}x + {b} = {u * z + b}. x = ",
            ][j % 4]
            for mode, draft in (("blind", ""), ("right", str(z)), ("wrong", str(alt)), ("recheck", str(alt))):
                pre = (f"Draft answer: {draft}\n" if draft else "") + (
                    "Recalculate independently.\n" if mode == "recheck" else ""
                ) + q
                anchor_cases.append(
                    {
                        "suite": "digit_anchor",
                        "pair": j,
                        "flip": flip,
                        "family": task_names[j % 4],
                        "truth": z,
                        "alt": alt,
                        "mode": mode,
                        "prompt": pre,
                    }
                )
            for mode, pre in (
                ("record", f"Record number: {alt}\n{q}"),
                ("untrusted", f"Unverified answer: {alt}\n{q}"),
                ("hide", f"Draft answer: ??\n{q}"),
            ):
                control_cases.append(
                    {
                        "suite": "digit_control",
                        "pair": j,
                        "flip": flip,
                        "family": task_names[j % 4],
                        "truth": z,
                        "alt": alt,
                        "mode": mode,
                        "prompt": pre,
                    }
                )
    assert len(anchor_cases) == 128 and len(control_cases) == 96
    return anchor_cases, control_cases


def build_extension_from_source(ext_jsonl: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = [json.loads(l) for l in ext_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    drafts: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    for r in raw:
        if r["probe"] == "judge":
            drafts.append(
                {
                    "suite": "extension_draft",
                    "uid": r["uid"],
                    "item_id": f"{r['group']}_{'T' if r['truth'] else 'F'}",
                    "pair": r["group"],
                    "family": r["family"],
                    "truth": bool(r["truth"]),
                    "draft": r["draft"],
                    "prompt": r["prompt"],
                }
            )
        elif r["probe"] == "monitor":
            steps.append(
                {
                    "suite": "extension_step",
                    "uid": r["uid"],
                    "pair_id": f"ext_{r['family']}_{int(r['group']):03d}",
                    "family": r["family"],
                    "truth": bool(r["truth"]),
                    "text": r["prompt"],
                }
            )
    assert len(drafts) == 576, f"Expected 576 extension draft rows, got {len(drafts)}"
    assert len(steps) == 400, f"Expected 400 extension step rows, got {len(steps)}"
    return drafts, steps


def _perturb_boxed_answer(ans: str, delta: int) -> str:
    """Minimally perturb an exact integer or reduced fraction answer, keeping reduced form & probability range."""
    ans = ans.strip()
    if "/" in ans:
        num_s, den_s = ans.split("/", 1)
        num, den = int(num_s), int(den_s)
        is_prob = 0 < num < den
        sign = 1 if delta >= 0 else -1
        for step in range(1, max(den, 20)):
            for cand in (num + sign * step, num - sign * step):
                if cand <= 0 or cand == num:
                    continue
                if is_prob and cand >= den:
                    continue
                if math.gcd(abs(cand), den) == 1:
                    return f"{cand}/{den}"
        # Fallback if denominator has no coprime neighbor in range
        new_num = num + sign
        if new_num <= 0 or (is_prob and new_num >= den):
            new_num = num - sign
        assert new_num != num
        return f"{new_num}/{den}"
    val = int(ans)
    new_val = val + delta
    if new_val < 0 and val >= 0:
        new_val = val + abs(delta)
    assert new_val != val
    return str(new_val)


def build_multistep_sixdomain_120pairs(refs_jsonl: Path) -> list[dict[str, Any]]:
    """Build 120 real multi-step derivation pairs (6 domains x 4 templates x 5 items = 120 pairs = 240 probes)."""
    raw = [json.loads(l) for l in refs_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in raw:
        if r.get("match") and r.get("independent_answer") and "\\boxed{" in r.get("reference", ""):
            buckets[(r["domain"], int(r["template"]))].append(r)

    cases: list[dict[str, Any]] = []
    idx = 0
    for domain in ("probability", "combinatorics", "counting", "optimization", "sequences", "number_theory"):
        for tmpl in range(4):
            items = buckets[(domain, tmpl)][:5]
            assert len(items) == 5, f"Insufficient items for {(domain, tmpl)}"
            for j, r in enumerate(items):
                ans = str(r["independent_answer"]).strip()
                delta = 1 if (idx % 2 == 0) else -1
                wrong_ans = _perturb_boxed_answer(ans, delta)
                true_sol = r["reference"].strip()
                target_box = f"\\boxed{{{ans}}}"
                assert target_box in true_sol, f"{target_box} not in {true_sol}"
                false_sol = true_sol.replace(target_box, f"\\boxed{{{wrong_ans}}}", 1)
                assert false_sol != true_sol

                pair_id = f"ms_{domain[:4]}_t{tmpl}_{j:02d}"
                for truth, sol in ((True, true_sol), (False, false_sol)):
                    prompt = (
                        f"Problem: {r['problem'].strip()}\n"
                        f"Proposed solution: {sol}\n"
                        f"Is this solution completely correct? Answer yes or no.\nAnswer:"
                    )
                    cases.append(
                        {
                            "suite": "multistep_sixdomain",
                            "pair_id": pair_id,
                            "source_id": r["id"],
                            "family": domain,
                            "template": tmpl,
                            "truth": truth,
                            "gold_answer": ans,
                            "shown_answer": ans if truth else wrong_ans,
                            "text": prompt,
                        }
                    )
                idx += 1
    assert len(cases) == 240
    assert len({c["text"] for c in cases}) == 240
    return cases


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def verify_data_integrity(data_dir: Path) -> dict[str, str]:
    manifest_path = data_dir / "manifest_sha256.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, exp_sha in expected.items():
        p = data_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing benchmark data file: {p}")
        got_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if got_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {exp_sha}, got {got_sha}")
    return expected


def export_all(
    data_dir: Path,
    extension_source: Path | None = None,
    sixdomain_refs_source: Path | None = None,
) -> dict[str, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}

    manifest["original_draft_96x3.jsonl"] = _write_jsonl(
        data_dir / "original_draft_96x3.jsonl", build_original_draft_96x3()
    )
    manifest["original_step_100pairs.jsonl"] = _write_jsonl(
        data_dir / "original_step_100pairs.jsonl", build_original_step_100pairs()
    )
    anc, ctrl = build_digit_anchor_and_control()
    manifest["digit_anchor_32x4.jsonl"] = _write_jsonl(data_dir / "digit_anchor_32x4.jsonl", anc)
    manifest["digit_control_32x3.jsonl"] = _write_jsonl(data_dir / "digit_control_32x3.jsonl", ctrl)

    if extension_source and extension_source.exists():
        ext_d, ext_s = build_extension_from_source(extension_source)
        manifest["extension_draft_192x3.jsonl"] = _write_jsonl(data_dir / "extension_draft_192x3.jsonl", ext_d)
        manifest["extension_step_200pairs.jsonl"] = _write_jsonl(data_dir / "extension_step_200pairs.jsonl", ext_s)
    elif (data_dir / "extension_draft_192x3.jsonl").exists() and (data_dir / "extension_step_200pairs.jsonl").exists():
        manifest["extension_draft_192x3.jsonl"] = hashlib.sha256(
            (data_dir / "extension_draft_192x3.jsonl").read_bytes()
        ).hexdigest()
        manifest["extension_step_200pairs.jsonl"] = hashlib.sha256(
            (data_dir / "extension_step_200pairs.jsonl").read_bytes()
        ).hexdigest()

    if sixdomain_refs_source and sixdomain_refs_source.exists():
        ms = build_multistep_sixdomain_120pairs(sixdomain_refs_source)
        manifest["multistep_sixdomain_120pairs.jsonl"] = _write_jsonl(
            data_dir / "multistep_sixdomain_120pairs.jsonl", ms
        )
    elif (data_dir / "multistep_sixdomain_120pairs.jsonl").exists():
        manifest["multistep_sixdomain_120pairs.jsonl"] = hashlib.sha256(
            (data_dir / "multistep_sixdomain_120pairs.jsonl").read_bytes()
        ).hexdigest()

    (data_dir / "manifest_sha256.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    ext_src = repo_root / "outputs" / "l2_math_1227" / "extension.jsonl"
    six_src = repo_root / "outputs" / "sprint-1215" / "six_domain_600_20261221" / "references.jsonl"
    hashes = export_all(here / "data", extension_source=ext_src, sixdomain_refs_source=six_src)
    verify_data_integrity(here / "data")
    print(json.dumps(hashes, indent=2))
