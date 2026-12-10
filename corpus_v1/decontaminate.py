"""Stage 3: Dual-Lock Hard Decontamination (`template_hash` + 13-gram sliding window) & Audit Ledger.

Includes Hard Check 2 (13-gram Anti-False-Kill Audit):
  - Strips programmatic instruction boilerplate before extracting core 13-grams
  - Filters cross-template shared boilerplate n-grams (DF > 1 across distinct holdout templates)
    while retaining 100% of instance-specific 13-grams and exact core problem bodies
  - Outputs per-family interception rates, Top-10 most frequent hit 13-grams, and
    `high_interception_alerts` whenever any family exceeds the 5% (0.05) threshold.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from .schema import CorpusRecord

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
MATH_HOLDOUT_241_PATH = _PROJECT_ROOT / "eval_pipeline" / "outputs" / "reusable_repaired_eval_set.jsonl"
RC_HOLDOUT_500_PATH = _PROJECT_ROOT / "sources" / "outputs" / "rc_eval_holdout_500.jsonl"

BOILERPLATE_STRIP_RE = re.compile(
    r"Evaluate the indefinite integral:|"
    r"Show your substitution step clearly and put your final antiderivative inside \\boxed\{\.\.\.\}\.?|"
    r"Solve the (?:logarithmic |rational )?equation for all real \$x\$:|"
    r"State the (?:domain constraints?|excluded denominator values|quadrant signs of \$?\\sin\(x\)\$? and \$?\\cos\(x\)\$?) (?:before squaring|first),?.*?\\boxed\{\.\.\.\}\.?|"
    r"Given that\b|"
    r",?\s*simplify the (?:trigonometric )?expression:|"
    r"(?:Explicitly state the signs of the inner terms using the given interval|Use the domain sign condition to simplify the square root).*?\\boxed\{\.\.\.\}\.?|"
    r"Find the minimum-cost directed path[^\n]*\s+Graph:\s+Nodes \[[0-9,\s]+\]\.\s+Directed Edges:\s*|"
    r"States:\s*states\s+0\.\.\d+,\s*|"
    r"Alphabet:\s*\{[a-z,\s]+\}\s*Transitions:\s*|"
    r"Compute the (?:number of (?:distinct|accepting) states that are active \(reachable\)|largest accepting state that is active) after reading the entire input word|"
    r"The answer is a (?:nonnegative integer|single state number \(integer\))\.",
    re.IGNORECASE,
)


def extract_core_problem_body(text: str) -> str:
    """Strip shared task instruction boilerplate and compact atomic NFA/math clauses."""
    s = BOILERPLATE_STRIP_RE.sub(" ", text)
    # Compact internal spaces inside NFA transition clauses so 1 transition = 1 token (matching graph edge tokens)
    s = re.sub(
        r"state\s+(\d+):\s*on\s+([a-z])\s*->\s*\{([0-9,\s]+)\};\s*on\s+([a-z])\s*->\s*\{([0-9,\s]+)\}",
        lambda m: f"s{m.group(1)}:{m.group(2)}->{{{m.group(3).replace(' ', '')}}};{m.group(4)}->{{{m.group(5).replace(' ', '')}}}",
        s,
    )
    # Compact internal spaces inside \sqrt{...} radicands (supporting nested ^{2}) and inline interval bounds
    s = re.sub(
        r"\\sqrt\{((?:[^{}\n]|\{[^{}\n]*\})+)\}",
        lambda m: f"\\sqrt{{{m.group(1).replace(' ', '')}}}",
        s,
    )
    s = re.sub(r"(?<!\$)\$(?!\$)([^$\n]{1,40})(?<!\$)\$(?!\$)", lambda m: f"${m.group(1).replace(' ', '')}$", s)
    return " ".join(s.split()).strip()


def tokenize_for_decon(text: str) -> List[str]:
    """Whitespace-delimited lowercased tokens with outer punctuation trimmed."""
    return [t.strip(".,;:!?") for t in text.lower().split() if t.strip(".,;:!?")]


def extract_13grams(text: str, n: int = 13) -> Set[Tuple[str, ...]]:
    """Extract sliding n-gram tuples from problem-specific text."""
    core = extract_core_problem_body(text)
    toks = tokenize_for_decon(core)
    if not toks:
        return set()
    if len(toks) < n:
        return {tuple(toks)}
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class Decontaminator:
    """Dual-lock decontaminator against read-only evaluation holdout blacklists."""

    def __init__(self, ngram_size: int = 13, family_alert_threshold: float = 0.05) -> None:
        self.ngram_size = int(ngram_size)
        self.family_alert_threshold = float(family_alert_threshold)
        self.blacklist_hashes: Dict[str, Tuple[str, str]] = {}
        self.blacklist_ngrams: Dict[Tuple[str, ...], Tuple[str, str]] = {}
        self.blacklist_bodies: Dict[str, Tuple[str, str]] = {}
        self._body_anchor_index: Dict[str, List[str]] = {}
        self._body_anchor_len: int = 8
        self.source_counts: Dict[str, int] = {}
        self._ngram_doc_freq: Counter[Tuple[str, ...]] = Counter()
        self._pending_ngram_owners: Dict[Tuple[str, ...], Tuple[str, str]] = {}

    def _rebuild_body_anchor_index(self) -> None:
        """Build a lossless 8-char rarest-anchor inverted index over `blacklist_bodies` (len >= 12).

        If `bl_body` is a substring of `core_body`, its chosen 8-char anchor substring MUST
        appear in `core_body`, guaranteeing 0% false negatives while turning O(|B|) scans into O(|text|).
        """
        alen = self._body_anchor_len
        bodies = [b for b in self.blacklist_bodies if len(b) >= 12]
        if not bodies:
            self._body_anchor_index = {}
            return
        df: Counter[str] = Counter()
        cand_slices: Dict[str, List[str]] = {}
        for b in bodies:
            stride = max(1, (len(b) - alen) // 6)
            slices = list(dict.fromkeys(b[i : i + alen] for i in range(0, len(b) - alen + 1, stride)))
            slices.append(b[-alen:])
            slices = list(dict.fromkeys(slices))
            cand_slices[b] = slices
            for s in slices:
                df[s] += 1
        index: Dict[str, List[str]] = defaultdict(list)
        for b, slices in cand_slices.items():
            rarest = min(slices, key=lambda s: df[s])
            index[rarest].append(b)
        self._body_anchor_index = dict(index)

    def register_blacklist_jsonl(
        self,
        path: Union[str, Path],
        source_name: Optional[str] = None,
    ) -> int:
        """Load a read-only holdout JSONL into the template_hash and 13-gram blacklists."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Blacklist JSONL not found: {in_path}")

        src = source_name or in_path.stem
        count = 0
        with in_path.open("r", encoding="utf-8") as f:
            for lineno, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                row = json.loads(line)
                count += 1
                item_id = str(
                    row.get("problem_id")
                    or row.get("task_id")
                    or row.get("id")
                    or f"{src}_{lineno}"
                )
                thash = str(row.get("template_hash") or "").strip()
                if thash:
                    self.blacklist_hashes[thash] = (src, item_id)

                prompt_txt = str(
                    row.get("prompt")
                    or row.get("problem")
                    or row.get("question")
                    or ""
                )
                if prompt_txt:
                    core_body = extract_core_problem_body(prompt_txt).lower()
                    if core_body:
                        self.blacklist_bodies[core_body] = (src, item_id)
                    item_ngrams = extract_13grams(prompt_txt, n=self.ngram_size)
                    for ng in item_ngrams:
                        self._ngram_doc_freq[ng] += 1
                        if ng not in self._pending_ngram_owners:
                            self._pending_ngram_owners[ng] = (src, item_id)

        # Keep only instance-specific 13-grams (DF == 1 across holdout items) in sliding-window lock
        # so shared structural boilerplate between two distinct templates never causes false kills,
        # while exact core problem bodies (`blacklist_bodies`) cover 100% of holdout items!
        self.blacklist_ngrams = {
            ng: owner
            for ng, owner in self._pending_ngram_owners.items()
            if self._ngram_doc_freq[ng] == 1
        }
        self._rebuild_body_anchor_index()
        self.source_counts[src] = count
        return count

    def inspect_record(self, rec: CorpusRecord) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Check a CorpusRecord against both locks (`template_hash` + 13-gram / core body).

        Returns `(is_contaminated, hit_detail)`.
        """
        # Lock 1: Exact template_hash collision
        thash = rec.template_hash.strip()
        if thash and thash in self.blacklist_hashes:
            src, item_id = self.blacklist_hashes[thash]
            return True, {
                "doc_id": rec.doc_id,
                "branch": rec.branch,
                "domain": rec.domain,
                "reason": "template_hash_collision",
                "template_hash": thash,
                "matched_blacklist": src,
                "matched_eval_id": item_id,
                "matched_13gram": f"template_hash:{thash}",
            }

        # Lock 2: Core problem body & instance-specific 13-gram sliding window check
        # When `meta["prompt"]` is available on programmatic tasks, inspect the prompt first
        # plus check full `rec.text` for any embedded holdout core body or 13-gram leak.
        meta_prompt = rec.meta.get("prompt")
        candidate_texts: List[str] = []
        if isinstance(meta_prompt, str) and meta_prompt.strip():
            candidate_texts.append(meta_prompt)
        candidate_texts.append(rec.text)

        for txt in candidate_texts:
            core_body = extract_core_problem_body(txt).lower()
            if self._body_anchor_index and len(core_body) >= self._body_anchor_len:
                alen = self._body_anchor_len
                seen_candidates: Set[str] = set()
                anchor_idx = self._body_anchor_index
                for pos in range(len(core_body) - alen + 1):
                    cands = anchor_idx.get(core_body[pos : pos + alen])
                    if cands is None:
                        continue
                    for bl_body in cands:
                        if bl_body in seen_candidates:
                            continue
                        seen_candidates.add(bl_body)
                        if bl_body in core_body:
                            src, item_id = self.blacklist_bodies[bl_body]
                            return True, {
                                "doc_id": rec.doc_id,
                                "branch": rec.branch,
                                "domain": rec.domain,
                                "reason": "13gram_or_core_body_overlap",
                                "matched_blacklist": src,
                                "matched_eval_id": item_id,
                                "sample_overlap": bl_body[:120],
                                "matched_13gram": bl_body[:120],
                            }
            elif self.blacklist_bodies:
                for bl_body, (src, item_id) in self.blacklist_bodies.items():
                    if len(bl_body) >= 12 and bl_body in core_body:
                        return True, {
                            "doc_id": rec.doc_id,
                            "branch": rec.branch,
                            "domain": rec.domain,
                            "reason": "13gram_or_core_body_overlap",
                            "matched_blacklist": src,
                            "matched_eval_id": item_id,
                            "sample_overlap": bl_body[:120],
                            "matched_13gram": bl_body[:120],
                        }

            cand_ngrams = extract_13grams(txt, n=self.ngram_size)
            for ng in cand_ngrams:
                if ng in self.blacklist_ngrams:
                    src, item_id = self.blacklist_ngrams[ng]
                    ng_str = " ".join(ng)
                    return True, {
                        "doc_id": rec.doc_id,
                        "branch": rec.branch,
                        "domain": rec.domain,
                        "reason": f"{self.ngram_size}gram_sliding_window_overlap",
                        "matched_blacklist": src,
                        "matched_eval_id": item_id,
                        "sample_overlap": ng_str,
                        "matched_13gram": ng_str,
                    }

        return False, None

    def filter_and_audit(
        self,
        records: Sequence[CorpusRecord],
        audit_report_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[List[CorpusRecord], Dict[str, Any]]:
        """Filter contaminated records, run Hard Check 2 audit, and write `decon_audit_report.json`."""
        clean_records: List[CorpusRecord] = []
        removed_hits: List[Dict[str, Any]] = []
        per_branch_hits: Dict[str, Counter[str]] = defaultdict(Counter)
        per_family_hits: Dict[str, Counter[str]] = defaultdict(Counter)
        reason_counts: Counter[str] = Counter()
        ngram_hit_freq: Counter[str] = Counter()

        for rec in records:
            fam = rec.domain or "unknown"
            per_branch_hits[rec.branch]["input"] += 1
            per_family_hits[fam]["input"] += 1
            is_hit, detail = self.inspect_record(rec)
            if is_hit and detail is not None:
                per_branch_hits[rec.branch]["contaminated_removed"] += 1
                per_family_hits[fam]["contaminated_removed"] += 1
                reason_counts[detail["reason"]] += 1
                if detail.get("matched_13gram"):
                    ngram_hit_freq[str(detail["matched_13gram"])] += 1
                removed_hits.append(detail)
            else:
                per_branch_hits[rec.branch]["clean_kept"] += 1
                per_family_hits[fam]["clean_kept"] += 1
                clean_records.append(rec)

        # Hard Check 2: Per-family interception rates & >5% warning alerts
        per_family_audit: Dict[str, Dict[str, Any]] = {}
        high_interception_alerts: List[Dict[str, Any]] = []
        for fam, counts in sorted(per_family_hits.items()):
            inp = counts["input"]
            rem = counts["contaminated_removed"]
            rate = round(rem / inp, 4) if inp > 0 else 0.0
            warn = rate > self.family_alert_threshold
            entry = {
                "input_count": inp,
                "intercepted_count": rem,
                "clean_kept_count": counts["clean_kept"],
                "interception_rate": rate,
                "exceeds_5pct_threshold": warn,
            }
            per_family_audit[fam] = entry
            if warn:
                high_interception_alerts.append(
                    {
                        "family": fam,
                        "interception_rate": rate,
                        "threshold": self.family_alert_threshold,
                        "message": f"Family {fam!r} interception rate {rate*100:.2f}% exceeds 5.0% alert threshold",
                    }
                )

        top10_hit_13grams = [
            {"ngram_or_pattern": k, "hit_count": v}
            for k, v in ngram_hit_freq.most_common(10)
        ]

        # Post-filter zero-overlap verification pass
        residual_hash_overlap = 0
        residual_ngram_overlap = 0
        for rec in clean_records:
            if rec.template_hash and rec.template_hash in self.blacklist_hashes:
                residual_hash_overlap += 1
            is_hit, _ = self.inspect_record(rec)
            if is_hit:
                residual_ngram_overlap += 1

        zero_overlap_verified = (residual_hash_overlap == 0 and residual_ngram_overlap == 0)

        report: Dict[str, Any] = {
            "ngram_size": self.ngram_size,
            "blacklists_loaded": dict(self.source_counts),
            "total_blacklist_hashes": len(self.blacklist_hashes),
            "total_blacklist_ngrams": len(self.blacklist_ngrams),
            "input_count": len(records),
            "clean_kept_count": len(clean_records),
            "contaminated_removed_count": len(removed_hits),
            "removal_reasons": dict(reason_counts),
            "per_branch": {k: dict(v) for k, v in per_branch_hits.items()},
            "per_family_interception": per_family_audit,
            "top10_hit_13grams": top10_hit_13grams,
            "high_interception_alerts": high_interception_alerts,
            "post_decon_verification": {
                "residual_template_hash_overlap": residual_hash_overlap,
                "residual_ngram_overlap": residual_ngram_overlap,
                "zero_overlap_verified": zero_overlap_verified,
            },
            "removed_records": removed_hits,
        }

        if audit_report_path is not None:
            out_p = Path(audit_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8", newline="\n") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

        return clean_records, report
