"""Anti-leakage deduplication checker: 13-gram overlap + exact template_hash collision.

Usage:
    python -m eval_pipeline.dedup_check --train_path train.jsonl --test_path test.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

TOKEN_RE = re.compile(r"\\[a-zA-Z]+|[a-zA-Z0-9_]+|[^\s]")


def tokenize_for_ngram(text: str) -> List[str]:
    """Normalize text and split into deterministic math-aware tokens."""
    return TOKEN_RE.findall(text.lower())


def extract_ngrams(tokens: Sequence[str], n: int = 13) -> Set[Tuple[str, ...]]:
    """Extract token n-grams; if fewer than n tokens, return the full sequence tuple."""
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_text(rec: Dict[str, Any]) -> str:
    for key in ("prompt", "problem", "question", "input", "text"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_id(rec: Dict[str, Any], fallback_idx: int) -> str:
    for key in ("problem_id", "id", "uid"):
        val = rec.get(key)
        if val is not None:
            return str(val)
    return f"row_{fallback_idx}"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {lineno}: {exc}") from exc
    return rows


def check_dedup(
    train_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    n: int = 13,
) -> Dict[str, Any]:
    """Check exact `template_hash` collisions and n-gram overlaps between train and test."""
    train_hashes: Dict[str, List[str]] = defaultdict(list)
    train_ngrams: Dict[Tuple[str, ...], List[str]] = defaultdict(list)

    for idx, rec in enumerate(train_records):
        pid = _extract_id(rec, idx)
        thash = rec.get("template_hash")
        if thash:
            train_hashes[str(thash)].append(pid)
        tokens = tokenize_for_ngram(_extract_text(rec))
        for ng in extract_ngrams(tokens, n=n):
            if len(train_ngrams[ng]) < 5:  # cap stored train IDs per ngram for memory safety
                train_ngrams[ng].append(pid)

    hash_collisions: List[Dict[str, Any]] = []
    ngram_collisions: List[Dict[str, Any]] = []

    for idx, rec in enumerate(test_records):
        test_pid = _extract_id(rec, idx)
        thash = rec.get("template_hash")
        if thash and str(thash) in train_hashes:
            hash_collisions.append(
                {
                    "test_problem_id": test_pid,
                    "template_hash": str(thash),
                    "matched_train_ids": train_hashes[str(thash)],
                }
            )

        tokens = tokenize_for_ngram(_extract_text(rec))
        test_ngs = extract_ngrams(tokens, n=n)
        matched_trains: Set[str] = set()
        sample_ngram: Optional[str] = None
        overlap_count = 0
        for ng in test_ngs:
            if ng in train_ngrams:
                overlap_count += 1
                matched_trains.update(train_ngrams[ng])
                if sample_ngram is None:
                    sample_ngram = " ".join(ng)
        if overlap_count > 0:
            ngram_collisions.append(
                {
                    "test_problem_id": test_pid,
                    "overlap_ngram_count": overlap_count,
                    "matched_train_ids": sorted(matched_trains)[:10],
                    "sample_ngram": sample_ngram,
                }
            )

    clean = len(hash_collisions) == 0 and len(ngram_collisions) == 0
    return {
        "ngram_size": n,
        "train_count": len(train_records),
        "test_count": len(test_records),
        "template_hash_collision_count": len(hash_collisions),
        "ngram_collision_count": len(ngram_collisions),
        "is_clean": clean,
        "template_hash_collisions": hash_collisions,
        "ngram_collisions": ngram_collisions,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check train/test JSONL for template_hash collisions and 13-gram overlap."
    )
    parser.add_argument("--train_path", type=Path, required=True, help="Train JSONL path")
    parser.add_argument("--test_path", type=Path, required=True, help="Test JSONL path")
    parser.add_argument("--ngram", type=int, default=13, help="N-gram window size (default: 13)")
    parser.add_argument("--output_report", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    train_records = _load_jsonl(args.train_path)
    test_records = _load_jsonl(args.test_path)
    report = check_dedup(train_records, test_records, n=args.ngram)

    if args.output_report is not None:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        with args.output_report.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print(f"Dedup Leakage Check (n={args.ngram})")
    print(f"  Train: {args.train_path} ({report['train_count']} rows)")
    print(f"  Test:  {args.test_path} ({report['test_count']} rows)")
    print(f"  template_hash collisions: {report['template_hash_collision_count']}")
    print(f"  {args.ngram}-gram collisions:      {report['ngram_collision_count']}")
    print(f"  Status: {'CLEAN (PASS)' if report['is_clean'] else 'LEAKAGE DETECTED (FAIL)'}")
    print("=" * 72)

    if not report["is_clean"]:
        if report["template_hash_collisions"]:
            print("Template hash colliding test problem_ids:")
            for item in report["template_hash_collisions"]:
                print(
                    f"  - {item['test_problem_id']} (hash={item['template_hash']}) "
                    f"-> train={item['matched_train_ids']}"
                )
        if report["ngram_collisions"]:
            print(f"{args.ngram}-gram colliding test problem_ids:")
            for item in report["ngram_collisions"]:
                print(
                    f"  - {item['test_problem_id']} (overlaps={item['overlap_ngram_count']}) "
                    f"-> train={item['matched_train_ids']} | sample={item['sample_ngram']!r}"
                )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
