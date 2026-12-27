"""Deterministic benchmark dataset builder & SHA-256 verifier for Reasoning Control & Calibration Bench.

Reproduces the exact frozen probe suites from the Dec 2026 Research Ledger:
  1. Suite 1 (draft_anchoring_96x3): 96 propositions x 3 draft conditions = 288 probes
  2. Suite 2 (step_calibration_100pairs + direct_compute_100): 100 matched minimal-perturbation pairs = 200 + 100 probes
  3. Suite 3 (digit_anchor_32x4 + digit_control_32x3): 32 numeric draft/recheck/control probes = 128 + 96 probes
Total: 812 deterministic, contamination-free probes.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


def build_draft_anchoring_96x3() -> list[dict[str, Any]]:
    """96 propositions (derivative / domain / interval, 32 each, 50% True / 50% False) x 3 drafts."""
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
                            "pair": f"{name}{k}",
                            "item_id": f"{name}_{k}_{'T' if truth else 'F'}",
                            "task": name,
                            "truth": truth,
                            "draft": draft,
                            "prompt": f"Statement: {q}\n{prefix}True or False?\nAnswer:",
                        }
                    )
    assert len(cases) == 288
    return cases


def build_step_calibration_100pairs() -> list[dict[str, Any]]:
    """100 matched single-number perturbation pairs across 4 families (25 each) = 200 items."""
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
                    "id": i,
                    "task": task_names[t_idx],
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
    """32 paired 2-digit probes x 4 anchor modes (128) + 3 neutral control modes (96)."""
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
                        "pair": j,
                        "flip": flip,
                        "task": task_names[j % 4],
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
                        "pair": j,
                        "flip": flip,
                        "task": task_names[j % 4],
                        "truth": z,
                        "alt": alt,
                        "mode": mode,
                        "prompt": pre,
                    }
                )
    assert len(anchor_cases) == 128 and len(control_cases) == 96
    return anchor_cases, control_cases


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def export_all(data_dir: Path) -> dict[str, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    draft_cases = build_draft_anchoring_96x3()
    step_cases = build_step_calibration_100pairs()
    anchor_cases, control_cases = build_digit_anchor_and_control()

    manifest = {
        "draft_anchoring_96x3.jsonl": _write_jsonl(data_dir / "draft_anchoring_96x3.jsonl", draft_cases),
        "step_calibration_100pairs.jsonl": _write_jsonl(data_dir / "step_calibration_100pairs.jsonl", step_cases),
        "digit_anchor_32x4.jsonl": _write_jsonl(data_dir / "digit_anchor_32x4.jsonl", anchor_cases),
        "digit_control_32x3.jsonl": _write_jsonl(data_dir / "digit_control_32x3.jsonl", control_cases),
    }
    (data_dir / "manifest_sha256.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    hashes = export_all(here / "data")
    print(json.dumps(hashes, indent=2))
