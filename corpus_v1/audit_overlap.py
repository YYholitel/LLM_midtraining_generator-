"""Audit actual source and benchmark problem text, with input fingerprints."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from .decontaminate import extract_core_problem_body


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?m)^\s*请将最终结果放入\s*\\boxed\{\.\.\.\}[。.]?\s*$", "", text)
    core = extract_core_problem_body(text).casefold()
    return " ".join(re.findall(r"\w+|[^\w\s]", core))


def grams(text: str) -> set[tuple[str, ...]]:
    tokens = text.split()
    return {tuple(tokens[i:i + 13]) for i in range(len(tokens) - 12)}


def audit(sources, benchmarks, min_coverage: float = 0.5) -> dict:
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    fields = {}

    def read(spec):
        name, path, field = spec
        if name in fields:
            raise ValueError(f"Dataset name reused: {name}")
        digest, count, template_count = hashlib.sha256(), 0, 0
        with Path(path).open("rb") as stream:
            for line_no, line in enumerate(stream, 1):
                digest.update(line)
                if not line.strip():
                    continue
                item = json.loads(line.decode("utf-8-sig"))
                value = item.get(field)
                body = normalized(value) if isinstance(value, str) else ""
                if not body:
                    raise ValueError(f"Missing/empty {field!r} at {path}:{line_no}")
                count += 1
                template = item.get("template_hash")
                template_count += bool(template)
                yield line_no, body, template
        if not count:
            raise ValueError(f"No records in {path}")
        fields[name] = {"path": str(path), "field": field, "sha256": digest.hexdigest(),
                        "rows": count, "rows_with_template_hash": template_count}

    exact = defaultdict(list)
    indexed_grams = defaultdict(list)
    templates = defaultdict(list)
    sizes = {}
    for spec in benchmarks:
        for line_no, body, template in read(spec):
            ref = (spec[0], line_no)
            exact[hashlib.sha256(body.encode()).hexdigest()].append(ref)
            if template:
                templates[template].append(ref)
            unique_grams = grams(body)
            sizes[ref] = len(unique_grams)
            for gram in unique_grams:
                indexed_grams[gram].append(ref)

    pairs = {}
    findings = []
    for spec in sources:
        source = spec[0]
        counts = {b[0]: Counter() for b in benchmarks}
        for line_no, body, template in read(spec):
            sha = hashlib.sha256(body.encode()).hexdigest()
            candidates = Counter(ref for gram in grams(body) for ref in indexed_grams.get(gram, ()))
            exact_refs = set(exact.get(sha, ()))
            template_refs = set(templates.get(template, ()))
            reasons = defaultdict(set)
            for ref in sorted(exact_refs | template_refs | candidates.keys()):
                coverage = candidates[ref] / sizes[ref] if sizes[ref] else 0.0
                tags = [tag for tag, hit in (
                    ("normalized_exact", ref in exact_refs), ("template_hash", ref in template_refs),
                    ("any_13gram", candidates[ref] > 0), ("benchmark_coverage", coverage >= min_coverage),
                ) if hit]
                reasons[ref[0]].update(tags)
                if any(tag != "any_13gram" for tag in tags):
                    findings.append({"source": source, "source_line": line_no, "benchmark": ref[0],
                                     "benchmark_line": ref[1], "tags": tags,
                                     "benchmark_13gram_coverage": coverage})
            for benchmark, tags in reasons.items():
                counts[benchmark].update(tags)
        for benchmark, count in counts.items():
            pairs[f"{source} vs {benchmark}"] = {key: count[key] for key in (
                "normalized_exact", "template_hash", "any_13gram", "benchmark_coverage",
            )}
    return {"inputs": fields, "min_benchmark_13gram_coverage": min_coverage,
            "matching_source_rows": pairs, "flagged_pairs": findings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs=3, action="append", required=True, metavar=("NAME", "JSONL", "TEXT_FIELD"))
    parser.add_argument("--benchmark", nargs=3, action="append", required=True, metavar=("NAME", "JSONL", "TEXT_FIELD"))
    parser.add_argument("--min-coverage", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.benchmark, args.min_coverage), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
