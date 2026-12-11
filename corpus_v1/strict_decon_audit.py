"""Strict 5-Level Decontamination & Evaluation Benchmark Quarantine Engine (`corpus_v1/strict_decon_audit.py`).

Checks every candidate backflow problem against ALL registered test benchmarks across 5 escalating locks:
  Level 1: Exact `template_hash` collision
  Level 2: Exact normalized prompt SHA-256 match
  Level 3: Core-body lossless substring match (8-char rarest-anchor inverted index)
  Level 4: Sliding 13-gram AND 9-gram word overlap (post-boilerplate stripping)
  Level 5: TF-IDF (word + char_wb) cosine similarity against ALL test prompts:
           - `cos_sim >= hard_cos_threshold` (default 0.72) -> HARD REJECT + QUARANTINE eval item
           - `borderline_cos_threshold <= cos_sim < hard_cos_threshold` (default [0.55, 0.72)) ->
             BORDERLINE FLAG (quarantined from clean scoring OR routed to mandatory human audit!)

Produces TWO mandatory outputs:
  1. Zero-leakage training candidates (every hit on Level 1-5 hard lock removed)
  2. Benchmark Quarantine Manifest (`quarantined_eval_items.json`): every evaluation question
     touched by the raw external source is explicitly quarantined so it is NEVER selected as a
     scoring item without clean separation.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .decontaminate import extract_13grams, extract_core_problem_body, tokenize_for_decon


def normalize_prompt_strict(text: str) -> str:
    """Aggressive canonical normalization for exact & near-exact math prompt matching."""
    s = extract_core_problem_body(text).lower()
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\\left|\\right|\\displaystyle|\\,|\\;|\\!|\\quad|\\qquad", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(normalize_prompt_strict(text).encode("utf-8")).hexdigest()


@dataclass
class EvalItem:
    benchmark: str
    item_id: str
    prompt: str
    template_hash: str = ""
    norm_prompt: str = ""
    sha256: str = ""

    def __post_init__(self) -> None:
        self.norm_prompt = normalize_prompt_strict(self.prompt)
        self.sha256 = hashlib.sha256(self.norm_prompt.encode("utf-8")).hexdigest()


class StrictBenchmarkGuard:
    """5-Level Decontamination & Eval-Set Quarantine Auditor."""

    def __init__(
        self,
        *,
        hard_cos_threshold: float = 0.72,
        borderline_cos_threshold: float = 0.55,
        anchor_len: int = 8,
    ) -> None:
        self.hard_cos_threshold = float(hard_cos_threshold)
        self.borderline_cos_threshold = float(borderline_cos_threshold)
        self.anchor_len = int(anchor_len)
        self.eval_items: List[EvalItem] = []
        self.by_benchmark: Dict[str, List[EvalItem]] = defaultdict(list)

        # Indices built by `build_indices()`
        self._hash_to_eval: Dict[str, EvalItem] = {}
        self._sha_to_eval: Dict[str, EvalItem] = {}
        self._body_to_eval: Dict[str, EvalItem] = {}
        self._body_anchor_idx: Dict[str, List[str]] = {}
        self._ng13_to_eval: Dict[Tuple[str, ...], EvalItem] = {}
        self._ng9_to_eval: Dict[Tuple[str, ...], EvalItem] = {}
        self._word_vec: Optional[TfidfVectorizer] = None
        self._char_vec: Optional[TfidfVectorizer] = None
        self._eval_word_mat: Any = None
        self._eval_char_mat: Any = None

    def register_eval_items(self, benchmark_name: str, items: Sequence[EvalItem]) -> int:
        added = 0
        for it in items:
            if not it.prompt.strip():
                continue
            self.eval_items.append(it)
            self.by_benchmark[benchmark_name].append(it)
            added += 1
        return added

    def build_indices(self) -> Dict[str, Any]:
        """Compile all 5 lock indices over the registered evaluation items."""
        self._hash_to_eval.clear()
        self._sha_to_eval.clear()
        self._body_to_eval.clear()
        self._body_anchor_idx.clear()

        ng13_df: Counter[Tuple[str, ...]] = Counter()
        ng13_owner: Dict[Tuple[str, ...], EvalItem] = {}
        ng9_df: Counter[Tuple[str, ...]] = Counter()
        ng9_owner: Dict[Tuple[str, ...], EvalItem] = {}

        for it in self.eval_items:
            if it.template_hash:
                self._hash_to_eval[it.template_hash] = it
            self._sha_to_eval[it.sha256] = it
            if len(it.norm_prompt) >= 16:
                self._body_to_eval[it.norm_prompt] = it

            toks = tokenize_for_decon(it.norm_prompt)
            if len(toks) >= 13:
                for ng in {tuple(toks[i : i + 13]) for i in range(len(toks) - 12)}:
                    ng13_df[ng] += 1
                    ng13_owner.setdefault(ng, it)
            if len(toks) >= 9:
                for ng in {tuple(toks[i : i + 9]) for i in range(len(toks) - 8)}:
                    ng9_df[ng] += 1
                    ng9_owner.setdefault(ng, it)

        # Keep instance-specific n-grams (DF <= 2 across all eval benchmarks) to avoid boilerplate false kills
        self._ng13_to_eval = {ng: ow for ng, ow in ng13_owner.items() if ng13_df[ng] <= 2}
        self._ng9_to_eval = {ng: ow for ng, ow in ng9_owner.items() if ng9_df[ng] == 1}

        # Lossless 8-char rarest-anchor index for substring matching
        alen = self.anchor_len
        bodies = list(self._body_to_eval.keys())
        df: Counter[str] = Counter()
        slices_map: Dict[str, List[str]] = {}
        for b in bodies:
            stride = max(1, (len(b) - alen) // 6)
            sls = list(dict.fromkeys([b[i : i + alen] for i in range(0, len(b) - alen + 1, stride)] + [b[-alen:]]))
            slices_map[b] = sls
            for s in sls:
                df[s] += 1
        idx_map: Dict[str, List[str]] = defaultdict(list)
        for b, sls in slices_map.items():
            idx_map[min(sls, key=lambda s: df[s])].append(b)
        self._body_anchor_idx = dict(idx_map)

        # Level 5: Dual TF-IDF (word 1-2gram + char_wb 4-5gram) for fast exact+paraphrase cosine matching
        eval_corpus = [it.norm_prompt for it in self.eval_items]
        self._word_vec = TfidfVectorizer(
            max_features=25_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\\?[a-zA-Z0-9_]+|[\u4e00-\u9fff]",
        )
        self._char_vec = TfidfVectorizer(
            max_features=30_000,
            analyzer="char_wb",
            ngram_range=(4, 5),
            sublinear_tf=True,
        )
        self._eval_word_mat = self._word_vec.fit_transform(eval_corpus)
        self._eval_char_mat = self._char_vec.fit_transform(eval_corpus)

        return {
            "total_eval_items": len(self.eval_items),
            "by_benchmark": {k: len(v) for k, v in self.by_benchmark.items()},
            "indexed_template_hashes": len(self._hash_to_eval),
            "indexed_13grams": len(self._ng13_to_eval),
            "indexed_9grams": len(self._ng9_to_eval),
            "indexed_anchors": len(self._body_anchor_idx),
            "hard_cos_threshold": self.hard_cos_threshold,
            "borderline_cos_threshold": self.borderline_cos_threshold,
        }

    def audit_candidates(
        self,
        candidates: Sequence[Dict[str, Any]],
        *,
        batch_size: int = 2048,
        quarantine_borderline: bool = True,
        l5_exclude_benchmarks: Optional[Sequence[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run all 5 levels over `candidates`.

        `l5_exclude_benchmarks`: optional benchmark names (e.g. same-generator programmatic
        templates `math_holdout_241` / `rc_holdout_500` when auditing internal programmatic
        trajectories) where L1-L4 exact/hash/13-gram locks remain strictly enforced while L5
        cosine similarity is restricted to natural-language benchmarks to prevent false kills
        across distinct parameterized template instances.

        Returns:
          - `clean_candidates`: items passing all 5 hard locks
          - `audit_report`: detailed breakdown + `quarantined_eval_items` per benchmark + sample hits.
        """
        assert self._word_vec is not None and self._char_vec is not None, "Call build_indices() first"

        n = len(candidates)
        norm_prompts = [normalize_prompt_strict(str(c.get("prompt") or "")) for c in candidates]
        shas = [hashlib.sha256(np_txt.encode("utf-8")).hexdigest() for np_txt in norm_prompts]

        l5_excl = set(l5_exclude_benchmarks or ())
        l5_mask = np.array([it.benchmark not in l5_excl for it in self.eval_items], dtype=bool)
        if not np.any(l5_mask):
            l5_mask = np.ones(len(self.eval_items), dtype=bool)

        # Batch compute Level-5 max cosine similarity (average of word-TFIDF and char-TFIDF cosine)
        max_cos_scores = np.zeros(n, dtype=np.float32)
        best_eval_indices = np.zeros(n, dtype=np.int32)

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            chunk = norm_prompts[start:end]
            qw = self._word_vec.transform(chunk)
            qc = self._char_vec.transform(chunk)
            sw = (qw @ self._eval_word_mat.T).toarray()
            sc = (qc @ self._eval_char_mat.T).toarray()
            comb = 0.5 * sw + 0.5 * sc
            if l5_excl:
                comb[:, ~l5_mask] = -1.0
            b_idx = np.argmax(comb, axis=1)
            b_val = comb[np.arange(end - start), b_idx]
            best_eval_indices[start:end] = b_idx
            max_cos_scores[start:end] = np.maximum(0.0, b_val)

        clean_candidates: List[Dict[str, Any]] = []
        hard_rejected: List[Dict[str, Any]] = []
        borderline_flagged: List[Dict[str, Any]] = []

        reason_counts: Counter[str] = Counter()
        by_subsource: Dict[str, Counter[str]] = defaultdict(Counter)
        quarantined_eval_map: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

        alen = self.anchor_len
        anchor_idx = self._body_anchor_idx

        for i, cand in enumerate(candidates):
            sub_src = str(cand.get("sub_source") or cand.get("source") or "unknown")
            by_subsource[sub_src]["input"] += 1
            np_txt = norm_prompts[i]
            th = str(cand.get("template_hash") or "").strip()
            cos_val = float(max_cos_scores[i])
            best_eval = self.eval_items[int(best_eval_indices[i])]

            hit_level: Optional[str] = None
            matched_eval: Optional[EvalItem] = None

            # Level 1: template_hash
            if th and th in self._hash_to_eval:
                hit_level = "L1_template_hash"
                matched_eval = self._hash_to_eval[th]
            # Level 2: normalized SHA-256
            elif shas[i] in self._sha_to_eval:
                hit_level = "L2_exact_norm_sha256"
                matched_eval = self._sha_to_eval[shas[i]]
            # Level 3: lossless substring match via anchor index
            elif len(np_txt) >= alen:
                seen_b: Set[str] = set()
                for pos in range(len(np_txt) - alen + 1):
                    cands_b = anchor_idx.get(np_txt[pos : pos + alen])
                    if cands_b is None:
                        continue
                    for bl_body in cands_b:
                        if bl_body in seen_b:
                            continue
                        seen_b.add(bl_body)
                        if bl_body in np_txt:
                            hit_level = "L3_core_body_substring"
                            matched_eval = self._body_to_eval[bl_body]
                            break
                    if hit_level is not None:
                        break

            # Level 4: 13-gram or 9-gram overlap
            if hit_level is None:
                toks = tokenize_for_decon(np_txt)
                if len(toks) >= 13:
                    for j in range(len(toks) - 12):
                        ng = tuple(toks[j : j + 13])
                        if ng in self._ng13_to_eval:
                            hit_level = "L4_13gram_overlap"
                            matched_eval = self._ng13_to_eval[ng]
                            break
                if hit_level is None and len(toks) >= 9:
                    for j in range(len(toks) - 8):
                        ng = tuple(toks[j : j + 9])
                        if ng in self._ng9_to_eval:
                            hit_level = "L4_9gram_overlap"
                            matched_eval = self._ng9_to_eval[ng]
                            break

            # Level 5: Semantic TF-IDF cosine similarity
            if hit_level is None and cos_val >= self.hard_cos_threshold:
                hit_level = "L5_tfidf_cosine_hard"
                matched_eval = best_eval

            cand["decon_max_cos_sim"] = round(cos_val, 4)
            cand["decon_nearest_eval_benchmark"] = best_eval.benchmark
            cand["decon_nearest_eval_id"] = best_eval.item_id

            if hit_level is not None and matched_eval is not None:
                reason_counts[hit_level] += 1
                by_subsource[sub_src]["hard_rejected"] += 1
                hit_rec = {
                    "doc_id": cand.get("doc_id"),
                    "sub_source": sub_src,
                    "hit_level": hit_level,
                    "cos_sim": round(cos_val, 4),
                    "matched_benchmark": matched_eval.benchmark,
                    "matched_eval_id": matched_eval.item_id,
                    "candidate_prompt_preview": str(cand.get("prompt") or "")[:300],
                    "eval_prompt_preview": matched_eval.prompt[:300],
                }
                hard_rejected.append(hit_rec)
                # Quarantine the touched eval item so it is NEVER silently used as a scoring target!
                q_entry = quarantined_eval_map[matched_eval.benchmark].get(matched_eval.item_id)
                if q_entry is None or cos_val > q_entry["max_cos_sim"]:
                    quarantined_eval_map[matched_eval.benchmark][matched_eval.item_id] = {
                        "eval_id": matched_eval.item_id,
                        "benchmark": matched_eval.benchmark,
                        "quarantine_severity": "HARD_OVERLAP",
                        "hit_level": hit_level,
                        "max_cos_sim": round(cos_val, 4),
                        "triggered_by_doc_id": cand.get("doc_id"),
                        "triggered_by_sub_source": sub_src,
                        "eval_prompt_preview": matched_eval.prompt[:240],
                    }
            elif cos_val >= self.borderline_cos_threshold:
                reason_counts["L5_tfidf_cosine_borderline"] += 1
                by_subsource[sub_src]["borderline_flagged"] += 1
                b_rec = {
                    "doc_id": cand.get("doc_id"),
                    "sub_source": sub_src,
                    "hit_level": "L5_tfidf_cosine_borderline",
                    "cos_sim": round(cos_val, 4),
                    "matched_benchmark": best_eval.benchmark,
                    "matched_eval_id": best_eval.item_id,
                    "candidate_prompt_preview": str(cand.get("prompt") or "")[:300],
                    "eval_prompt_preview": best_eval.prompt[:300],
                }
                borderline_flagged.append(b_rec)
                if quarantine_borderline:
                    # Also quarantine borderline eval items from scoring AND exclude borderline candidates from train!
                    if best_eval.item_id not in quarantined_eval_map[best_eval.benchmark]:
                        quarantined_eval_map[best_eval.benchmark][best_eval.item_id] = {
                            "eval_id": best_eval.item_id,
                            "benchmark": best_eval.benchmark,
                            "quarantine_severity": "BORDERLINE_REVIEW",
                            "hit_level": "L5_tfidf_cosine_borderline",
                            "max_cos_sim": round(cos_val, 4),
                            "triggered_by_doc_id": cand.get("doc_id"),
                            "triggered_by_sub_source": sub_src,
                            "eval_prompt_preview": best_eval.prompt[:240],
                        }
                else:
                    clean_candidates.append(cand)
            else:
                by_subsource[sub_src]["clean_kept"] += 1
                clean_candidates.append(cand)

        # Summarize per-benchmark quarantine counts & untouched clean scoring set IDs
        benchmark_quarantine_summary: Dict[str, Any] = {}
        for bm_name, bm_items in self.by_benchmark.items():
            q_dict = quarantined_eval_map.get(bm_name, {})
            hard_q = [v for v in q_dict.values() if v["quarantine_severity"] == "HARD_OVERLAP"]
            bord_q = [v for v in q_dict.values() if v["quarantine_severity"] == "BORDERLINE_REVIEW"]
            q_ids = set(q_dict.keys())
            untouched_ids = [it.item_id for it in bm_items if it.item_id not in q_ids]
            benchmark_quarantine_summary[bm_name] = {
                "total_eval_items": len(bm_items),
                "hard_quarantined_count": len(hard_q),
                "borderline_quarantined_count": len(bord_q),
                "total_excluded_from_scoring": len(q_ids),
                "clean_scoring_remaining_count": len(untouched_ids),
                "clean_scoring_retention_rate": round(len(untouched_ids) / float(max(1, len(bm_items))), 4),
                "quarantined_items": sorted(q_dict.values(), key=lambda x: -x["max_cos_sim"]),
                "clean_scoring_eval_ids": untouched_ids,
            }

        cos_hist_edges = [0.0, 0.2, 0.3, 0.4, 0.5, 0.55, 0.65, 0.72, 0.85, 1.01]
        cos_hist_counts, _ = np.histogram(max_cos_scores, bins=cos_hist_edges)

        report = {
            "total_candidates_audited": n,
            "clean_kept_count": len(clean_candidates),
            "hard_rejected_count": len(hard_rejected),
            "borderline_flagged_count": len(borderline_flagged),
            "quarantine_borderline_enabled": quarantine_borderline,
            "hit_level_counts": dict(reason_counts),
            "per_subsource_contamination": {
                k: {
                    **dict(v),
                    "contamination_rate": round(
                        (v["hard_rejected"] + (v["borderline_flagged"] if quarantine_borderline else 0))
                        / float(max(1, v["input"])),
                        4,
                    ),
                }
                for k, v in sorted(by_subsource.items())
            },
            "cos_sim_distribution": {
                "mean": round(float(np.mean(max_cos_scores)), 4) if n else 0.0,
                "p50": round(float(np.percentile(max_cos_scores, 50)), 4) if n else 0.0,
                "p90": round(float(np.percentile(max_cos_scores, 90)), 4) if n else 0.0,
                "p99": round(float(np.percentile(max_cos_scores, 99)), 4) if n else 0.0,
                "max": round(float(np.max(max_cos_scores)), 4) if n else 0.0,
                "hist_edges": cos_hist_edges,
                "hist_counts": [int(x) for x in cos_hist_counts],
            },
            "benchmark_quarantine_summary": benchmark_quarantine_summary,
            "sample_hard_rejected": sorted(hard_rejected, key=lambda x: -x["cos_sim"])[:30],
            "sample_borderline_flagged": sorted(borderline_flagged, key=lambda x: -x["cos_sim"])[:30],
        }
        return clean_candidates, report
