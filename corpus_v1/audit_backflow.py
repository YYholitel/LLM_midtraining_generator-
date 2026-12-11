"""4-Stratum Stratified Human Audit Exporter & 95% Gate Scorer (`corpus_v1/audit_backflow.py`).

Workflow:
  1. `export`: Reads `branch_backflow_clean` & `branch_rewrite_verified` JSONLs, partitions
     records into 4 risk strata (30% low-pass/near-miss, 30% Track B mutated, 20% long/check,
     20% random Track A baseline), shuffles blindly into `audit_packet.jsonl` + `audit_packet.md`,
     and writes `audit_key.json` separately from reviewer files.
  2. `score`: Ingests completed 4-item binary (0/1) human judgments (`problem_valid`,
     `reasoning_sound`, `clean_style`, `uncontaminated_novel`), computes exact Wilson 95% CI,
     per-stratum breakdown, and enforces the hard release gate:
       PASS iff `all4_precision >= 0.95` AND `contamination_suspects == 0`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .schema import CorpusRecord, read_corpus_jsonl

RUBRIC_FIELDS: Tuple[str, ...] = (
    "problem_valid",
    "reasoning_sound",
    "clean_style",
    "uncontaminated_novel",
)

DEFAULT_STRATUM_WEIGHTS: Dict[str, float] = {
    "low_pass_high_risk": 0.30,
    "track_b_mutated": 0.30,
    "long_or_self_check": 0.20,
    "random_track_a_baseline": 0.20,
}

SELF_CHECK_RE = re.compile(
    r"\b(?:verify|verifying|check|checking|substitute\s+back|domain\s+constraint|extraneous)\b|"
    r"验根|验算|检验|定义域",
    re.IGNORECASE,
)


def classify_audit_stratum(rec: CorpusRecord, *, long_token_threshold: int = 800) -> str:
    """Assign a CorpusRecord to one of the 4 risk-stratified human audit buckets."""
    meta = rec.meta or {}
    pass_rate = meta.get("group_pass_rate")
    if pass_rate is None:
        pass_rate = meta.get("parent_pass_rate")

    # Stratum 1: Low-pass-rate (<= 2/8) or post-rewrite near-miss similarity warning
    if meta.get("near_miss_warning") or meta.get("risk_tier") == "low_pass_high_risk":
        return "low_pass_high_risk"
    if pass_rate is not None and float(pass_rate) <= 0.25 + 1e-9 and rec.branch == "branch_backflow_clean":
        return "low_pass_high_risk"

    # Stratum 2: Track B mutated/synthesized problems
    if rec.branch == "branch_rewrite_verified" or meta.get("track") == "track_b_rewrite":
        return "track_b_mutated"

    # Stratum 3: Long trajectories or explicit self-verification/check trajectories
    if rec.token_len >= long_token_threshold or SELF_CHECK_RE.search(rec.text):
        return "long_or_self_check"

    # Stratum 4: Random Track A baseline
    return "random_track_a_baseline"


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def build_audit_packet(
    records: Sequence[CorpusRecord],
    *,
    output_dir: Union[str, Path],
    sample_size: int = 80,
    seed: int = 42,
    long_token_threshold: int = 800,
    stratum_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Sample a 4-stratum blind human audit packet and write JSONL, Markdown, and secret key."""
    if not records:
        raise ValueError("Cannot build audit packet from empty record list")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    weights = dict(stratum_weights or DEFAULT_STRATUM_WEIGHTS)

    buckets: Dict[str, List[CorpusRecord]] = defaultdict(list)
    for rec in records:
        s = classify_audit_stratum(rec, long_token_threshold=long_token_threshold)
        buckets[s].append(rec)

    for s in buckets:
        rng.shuffle(buckets[s])

    target_n = min(int(sample_size), len(records))
    quotas: Dict[str, int] = {
        s: int(round(target_n * w)) for s, w in weights.items()
    }
    # Adjust rounding drift on largest stratum
    drift = target_n - sum(quotas.values())
    if drift != 0:
        first_s = next(iter(weights.keys()))
        quotas[first_s] = max(0, quotas[first_s] + drift)

    selected: List[Tuple[str, CorpusRecord]] = []
    used_doc_ids: set[str] = set()
    for s, q in quotas.items():
        avail = [r for r in buckets.get(s, []) if r.doc_id not in used_doc_ids]
        take = avail[:q]
        for r in take:
            selected.append((s, r))
            used_doc_ids.add(r.doc_id)

    # Top up from remaining records if any stratum had fewer items than its quota
    if len(selected) < target_n:
        remainder: List[Tuple[str, CorpusRecord]] = []
        for s, recs in buckets.items():
            for r in recs:
                if r.doc_id not in used_doc_ids:
                    remainder.append((s, r))
        rng.shuffle(remainder)
        for s, r in remainder[: target_n - len(selected)]:
            selected.append((s, r))
            used_doc_ids.add(r.doc_id)

    # Blind shuffle so reviewer cannot infer stratum from order
    rng.shuffle(selected)

    packet_path = out_dir / "audit_packet.jsonl"
    md_path = out_dir / "audit_packet.md"
    key_path = out_dir / "audit_key.json"

    key_map: Dict[str, Dict[str, Any]] = {}
    stratum_counts: Counter[str] = Counter()

    md_lines: List[str] = [
        "# RL Backflow & Rewrite Blind Human Audit Packet",
        "",
        f"- Total items: **{len(selected)}** (seed={seed})",
        "- Score each item with **0 or 1** on 4 binary criteria:",
        "  1. `problem_valid`: Problem statement is unambiguous, mathematically valid, and leak-free.",
        "  2. `reasoning_sound`: Derivation is logically sound (no spurious lucky guess / fatal math error).",
        "  3. `clean_style`: Natural prose with zero fake code fences, chat filler, or repetition loops.",
        "  4. `uncontaminated_novel`: Not a trivial number-swap copy and not suspected benchmark leakage.",
        "- Hard Release Gate: **4/4 Precision >= 95.0%** AND **0 contamination suspects** (`uncontaminated_novel == 0`).",
        "",
        "---",
        "",
    ]

    with packet_path.open("w", encoding="utf-8", newline="\n") as pf:
        for idx, (stratum, rec) in enumerate(selected, start=1):
            review_id = f"AUD-{idx:03d}"
            stratum_counts[stratum] += 1
            packet_row = {
                "review_id": review_id,
                "domain": rec.domain,
                "token_len": rec.token_len,
                "text": rec.text,
                "problem_valid": None,
                "reasoning_sound": None,
                "clean_style": None,
                "uncontaminated_novel": None,
                "note": "",
            }
            pf.write(json.dumps(packet_row, ensure_ascii=False) + "\n")

            key_map[review_id] = {
                "doc_id": rec.doc_id,
                "branch": rec.branch,
                "source": rec.source,
                "domain": rec.domain,
                "stratum": stratum,
                "template_hash": rec.template_hash,
                "token_len": rec.token_len,
                "meta": rec.meta,
            }

            md_lines.extend(
                [
                    f"## {review_id} (`{rec.domain}`, {rec.token_len} tokens)",
                    "",
                    "```text",
                    rec.text,
                    "```",
                    "",
                    "- [ ] `problem_valid` (0/1)",
                    "- [ ] `reasoning_sound` (0/1)",
                    "- [ ] `clean_style` (0/1)",
                    "- [ ] `uncontaminated_novel` (0/1)",
                    "- Note: ",
                    "",
                    "---",
                    "",
                ]
            )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    key_payload = {
        "seed": seed,
        "sample_size": len(selected),
        "available_by_stratum": {k: len(v) for k, v in buckets.items()},
        "sampled_by_stratum": dict(stratum_counts),
        "items": key_map,
    }
    key_path.write_text(json.dumps(key_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "total_input_records": len(records),
        "sampled_count": len(selected),
        "available_by_stratum": {k: len(v) for k, v in buckets.items()},
        "sampled_by_stratum": dict(stratum_counts),
        "outputs": {
            "audit_packet_jsonl": str(packet_path),
            "audit_packet_md": str(md_path),
            "audit_key_json": str(key_path),
        },
    }


def score_audit_judgments(
    judgments_path: Union[str, Path],
    key_path: Union[str, Path],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    min_precision: float = 0.95,
    max_contamination_suspects: int = 0,
) -> Dict[str, Any]:
    """Score completed human audit judgments and compute the PASS/REJECT release gate."""
    key_obj = json.loads(Path(key_path).read_text(encoding="utf-8"))
    key_items: Dict[str, Dict[str, Any]] = key_obj["items"]

    judgments: Dict[str, Dict[str, Any]] = {}
    with Path(judgments_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row["review_id"])
            judgments[rid] = row

    missing_ids = sorted(set(key_items.keys()) - set(judgments.keys()))
    if missing_ids:
        raise ValueError(f"Incomplete audit judgments; missing {len(missing_ids)} review_ids: {missing_ids[:5]}")

    total = len(key_items)
    all4_pass = 0
    per_field_pass: Counter[str] = Counter()
    per_stratum_total: Counter[str] = Counter()
    per_stratum_pass: Counter[str] = Counter()
    contamination_suspects: List[Dict[str, Any]] = []
    failed_items: List[Dict[str, Any]] = []

    for rid, meta in sorted(key_items.items()):
        j = judgments[rid]
        vals: Dict[str, int] = {}
        for field in RUBRIC_FIELDS:
            v = j.get(field)
            if v not in (0, 1, True, False):
                raise ValueError(f"Invalid binary score for {rid}.{field}: {v!r}")
            vals[field] = int(bool(v))
            per_field_pass[field] += vals[field]

        stratum = meta["stratum"]
        per_stratum_total[stratum] += 1
        item_ok = all(vals[f] == 1 for f in RUBRIC_FIELDS)
        if item_ok:
            all4_pass += 1
            per_stratum_pass[stratum] += 1
        else:
            failed_fields = [f for f in RUBRIC_FIELDS if vals[f] == 0]
            rec_info = {
                "review_id": rid,
                "doc_id": meta["doc_id"],
                "branch": meta["branch"],
                "stratum": stratum,
                "failed_fields": failed_fields,
                "note": str(j.get("note") or ""),
            }
            failed_items.append(rec_info)
            if vals["uncontaminated_novel"] == 0:
                contamination_suspects.append(rec_info)

    precision = all4_pass / float(max(total, 1))
    ci_low, ci_high = wilson_ci_95(all4_pass, total)

    gate_reasons: List[str] = []
    if precision < min_precision:
        gate_reasons.append(f"precision={precision:.4f} < min_precision={min_precision:.4f}")
    if len(contamination_suspects) > max_contamination_suspects:
        gate_reasons.append(
            f"contamination_suspects={len(contamination_suspects)} > max_allowed={max_contamination_suspects}"
        )
    gate_pass = len(gate_reasons) == 0

    per_stratum_report: Dict[str, Dict[str, Any]] = {}
    for s in sorted(per_stratum_total.keys()):
        st_n = per_stratum_total[s]
        st_p = per_stratum_pass[s]
        st_ci = wilson_ci_95(st_p, st_n)
        per_stratum_report[s] = {
            "passed": st_p,
            "total": st_n,
            "precision": round(st_p / float(max(st_n, 1)), 4),
            "wilson_ci95": list(st_ci),
        }

    report: Dict[str, Any] = {
        "total_reviewed": total,
        "all4_passed": all4_pass,
        "all4_precision": round(precision, 4),
        "wilson_ci95": [ci_low, ci_high],
        "per_criterion_pass_rate": {
            f: round(per_field_pass[f] / float(max(total, 1)), 4) for f in RUBRIC_FIELDS
        },
        "per_stratum": per_stratum_report,
        "contamination_suspect_count": len(contamination_suspects),
        "contamination_suspects": contamination_suspects,
        "failed_items": failed_items,
        "gate_thresholds": {
            "min_precision": min_precision,
            "max_contamination_suspects": max_contamination_suspects,
        },
        "gate_status": "PASS" if gate_pass else "REJECT",
        "gate_pass": gate_pass,
        "gate_failure_reasons": gate_reasons,
    }

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "audit_gate_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        md = [
            "# RL Backflow Human Audit Gate Report",
            "",
            f"- **Gate Status**: `{report['gate_status']}`",
            f"- **4/4 Precision**: **{all4_pass}/{total} ({precision*100:.2f}%)** | 95% Wilson CI `[{ci_low*100:.2f}%, {ci_high*100:.2f}%]`",
            f"- **Contamination Suspects**: **{len(contamination_suspects)}** (max allowed: {max_contamination_suspects})",
            "",
            "## Per-Stratum Breakdown",
            "",
            "| Stratum | Passed | Total | Precision | 95% Wilson CI |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for s, st in per_stratum_report.items():
            md.append(
                f"| `{s}` | {st['passed']} | {st['total']} | {st['precision']*100:.2f}% | "
                f"[{st['wilson_ci95'][0]*100:.2f}%, {st['wilson_ci95'][1]*100:.2f}%] |"
            )
        if gate_reasons:
            md.extend(["", "## Gate Failure Reasons", ""] + [f"- {r}" for r in gate_reasons])
        (out_p / "audit_gate_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="4-Stratum Human Audit Exporter & Gate Scorer for RL Backflow.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export blind 4-stratum human audit packet.")
    p_exp.add_argument("--input", type=Path, action="append", required=True, help="CorpusRecord JSONL file(s).")
    p_exp.add_argument("--output_dir", type=Path, required=True)
    p_exp.add_argument("--sample_size", type=int, default=80)
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--long_token_threshold", type=int, default=800)

    p_sc = sub.add_parser("score", help="Score completed judgments and evaluate 95% release gate.")
    p_sc.add_argument("--judgments", type=Path, required=True)
    p_sc.add_argument("--key", type=Path, required=True)
    p_sc.add_argument("--output_dir", type=Path, default=None)
    p_sc.add_argument("--min_precision", type=float, default=0.95)
    p_sc.add_argument("--max_contamination_suspects", type=int, default=0)

    args = parser.parse_args(argv)
    if args.cmd == "export":
        recs: List[CorpusRecord] = []
        for p in args.input:
            recs.extend(read_corpus_jsonl(p))
        res = build_audit_packet(
            recs,
            output_dir=args.output_dir,
            sample_size=args.sample_size,
            seed=args.seed,
            long_token_threshold=args.long_token_threshold,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    rep = score_audit_judgments(
        args.judgments,
        args.key,
        output_dir=args.output_dir,
        min_precision=args.min_precision,
        max_contamination_suspects=args.max_contamination_suspects,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
