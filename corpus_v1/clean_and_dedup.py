"""Stage 2: Stability Hygiene Filtering and Two-Level Deduplication (SHA-256 + MinHash 0.80)."""

from __future__ import annotations

import hashlib
import re
import struct
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .schema import CorpusRecord, compute_normalized_sha256

WORD_TOKEN_RE = re.compile(r"\\[a-zA-Z]+|[a-zA-Z0-9_]+|[^\s]")

# Allow standard ASCII printable, newlines/tabs, common CJK, math & Greek symbols
ALLOWED_CHAR_RE = re.compile(
    r"[\x20-\x7E\n\r\t\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u0370-\u03ff\u2190-\u22ff]"
)

ENV_OBS_BLOCK_RE = re.compile(
    r"(```output\s*\n)(.*?)(\n```)|(\[OBS\]\s*)(.*?)(\s*\[/OBS\])|(Observation:\s*\n?)(.*?)(?=\n(?:Thought|Action|Step|Correction|Final|$))",
    re.DOTALL,
)


def normalize_math_latex(text: str) -> str:
    """Basic math LaTeX and whitespace hygiene normalization."""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00a0", " ").replace("−", "-")
    # Collapse 3+ consecutive newlines to 2
    s = re.sub(r"\n{3,}", "\n\n", s)
    # Trim trailing spaces on each line
    s = "\n".join(ln.rstrip() for ln in s.splitlines())
    return s.strip()


def truncate_env_observations(
    text: str,
    max_obs_chars: int = 800,
    max_traceback_lines: int = 6,
) -> Tuple[str, List[List[int]], bool]:
    """Truncate overly long stdout/traceback blocks in `branch_env` and compute `env_obs_spans`."""
    was_truncated = False

    def _shrink_obs(body: str) -> str:
        nonlocal was_truncated
        lines = body.splitlines()
        # Check for traceback
        tb_idx = next(
            (i for i, ln in enumerate(lines) if "Traceback (most recent call last):" in ln),
            None,
        )
        if tb_idx is not None and len(lines) - tb_idx > max_traceback_lines:
            was_truncated = True
            head = lines[: tb_idx + 2]
            tail = lines[-2:]
            lines = head + ["  ... [traceback truncated] ..."] + tail
            body = "\n".join(lines)

        if len(body) > max_obs_chars:
            was_truncated = True
            half = max_obs_chars // 2
            body = body[:half] + "\n... [stdout truncated] ...\n" + body[-half:]
        return body

    # Process ```output ... ``` or [OBS]...[/OBS] blocks
    out_parts: List[str] = []
    spans: List[List[int]] = []
    cursor = 0
    current_len = 0

    for m in ENV_OBS_BLOCK_RE.finditer(text):
        prefix_chunk = text[cursor : m.start()]
        out_parts.append(prefix_chunk)
        current_len += len(prefix_chunk)

        if m.group(1) is not None:
            open_tag, body, close_tag = m.group(1), m.group(2), m.group(3)
        elif m.group(4) is not None:
            open_tag, body, close_tag = m.group(4), m.group(5), m.group(6)
        else:
            open_tag, body, close_tag = m.group(7), m.group(8), ""

        shrunk_body = _shrink_obs(body)
        full_obs = f"{open_tag}{shrunk_body}{close_tag}"
        span_start = current_len
        out_parts.append(full_obs)
        current_len += len(full_obs)
        spans.append([span_start, current_len])
        cursor = m.end()

    tail_chunk = text[cursor:]
    out_parts.append(tail_chunk)
    new_text = "".join(out_parts)
    return new_text, spans, was_truncated


def detect_ngram_infinite_loop(
    text: str,
    ngram_sizes: Sequence[int] = (2, 3, 4, 5, 8),
    max_consecutive_repeats: int = 4,
    window_size: int = 80,
    min_unique_ratio: float = 0.35,
) -> Optional[str]:
    """Detect degenerate consecutive N-gram or line repetition loops."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4:
        consec = 1
        for i in range(1, len(lines)):
            if lines[i] == lines[i - 1] and len(lines[i]) >= 6:
                consec += 1
                if consec >= 3:
                    return f"consecutive_duplicate_lines(count={consec})"
            else:
                consec = 1

    tokens = WORD_TOKEN_RE.findall(text.lower())
    if len(tokens) < 12:
        return None

    # 1. Single-token consecutive stutter (e.g. "the the the the ...")
    consec_tok = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            consec_tok += 1
            if consec_tok >= 10:
                return f"single_token_loop(token={tokens[i]!r}, count={consec_tok})"
        else:
            consec_tok = 1

    # 2. Consecutive back-to-back N-gram loop: T[i : i+n] == T[i+n : i+2n] ...
    for n in ngram_sizes:
        if len(tokens) < n * max_consecutive_repeats:
            continue
        i = 0
        limit = len(tokens) - n
        while i <= limit:
            base = tokens[i : i + n]
            reps = 1
            next_pos = i + n
            while next_pos + n <= len(tokens) and tokens[next_pos : next_pos + n] == base:
                reps += 1
                next_pos += n
                if reps >= max_consecutive_repeats:
                    sample = " ".join(base[:6])
                    return f"consecutive_{n}gram_loop(repeats={reps}, sample={sample!r})"
            i += 1

    # 3. Sliding-window low diversity loop (periodic phrase repetition)
    if len(tokens) >= window_size:
        n_shingle = 4
        for start in range(0, len(tokens) - window_size + 1, window_size // 2):
            win = tokens[start : start + window_size]
            shingles = [tuple(win[j : j + n_shingle]) for j in range(len(win) - n_shingle + 1)]
            unique_ratio = len(set(shingles)) / len(shingles)
            if unique_ratio < min_unique_ratio:
                return f"low_window_diversity_loop(unique_4gram_ratio={unique_ratio:.3f})"

    return None


def check_hygiene(
    record: CorpusRecord,
    min_char_len: int = 16,
    max_abnormal_symbol_ratio: float = 0.20,
    max_consecutive_repeats: int = 4,
    env_max_obs_chars: int = 800,
) -> Tuple[bool, Optional[str]]:
    """Run rule-based hygiene filters and mutate `record` with normalized text & spans."""
    raw = record.text
    if not raw or len(raw.strip()) < min_char_len:
        return False, "empty_or_too_short"

    # Replacement char or null byte check
    if "\ufffd" in raw or "\x00" in raw:
        return False, "contains_corrupt_replacement_or_null_char"

    # Abnormal symbol ratio
    non_ws = [ch for ch in raw if not ch.isspace()]
    if not non_ws:
        return False, "whitespace_only"
    abnormal_cnt = sum(1 for ch in non_ws if not ALLOWED_CHAR_RE.match(ch))
    if (abnormal_cnt / len(non_ws)) > max_abnormal_symbol_ratio:
        return False, f"abnormal_symbol_ratio({abnormal_cnt}/{len(non_ws)})"

    # Infinite loop detection
    loop_reason = detect_ngram_infinite_loop(
        raw,
        max_consecutive_repeats=max_consecutive_repeats,
    )
    if loop_reason is not None:
        return False, f"infinite_loop:{loop_reason}"

    cleaned = normalize_math_latex(raw)
    if record.branch == "branch_env":
        cleaned, spans, was_trunc = truncate_env_observations(
            cleaned, max_obs_chars=env_max_obs_chars
        )
        if spans:
            record.env_obs_spans = spans
        if was_trunc:
            record.meta["env_obs_truncated"] = True

    record.text = cleaned
    record.refresh_sha256()
    return True, None


# ---------------------------------------------------------------------------
# MinHash + Shingle Jaccard Near-Deduplication (Threshold = 0.80)
# ---------------------------------------------------------------------------

_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def _generate_minhash_coeffs(num_perm: int = 64, seed: int = 2026) -> List[Tuple[int, int]]:
    coeffs: List[Tuple[int, int]] = []
    for i in range(num_perm):
        h = hashlib.sha256(f"minhash_coeff_{seed}_{i}".encode("utf-8")).digest()
        a, b = struct.unpack("<QQ", h[:16])
        a = (a % (_MERSENNE_PRIME - 1)) + 1
        b = b % _MERSENNE_PRIME
        coeffs.append((a, b))
    return coeffs


_DEFAULT_COEFFS = _generate_minhash_coeffs(64)


def extract_word_shingles(text: str, k: int = 5) -> Set[int]:
    """Extract 32-bit hashed k-word shingles from normalized text."""
    tokens = WORD_TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < k:
        shingle_strs = [" ".join(tokens)]
    else:
        shingle_strs = [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
    out: Set[int] = set()
    for s in shingle_strs:
        digest = hashlib.md5(s.encode("utf-8")).digest()
        out.add(struct.unpack("<I", digest[:4])[0])
    return out


def compute_minhash_signature(
    shingles: Set[int],
    coeffs: Sequence[Tuple[int, int]] = _DEFAULT_COEFFS,
) -> Tuple[int, ...]:
    if not shingles:
        return tuple(_MAX_HASH for _ in coeffs)
    sig: List[int] = []
    for a, b in coeffs:
        min_h = min(((a * x + b) % _MERSENNE_PRIME) & _MAX_HASH for x in shingles)
        sig.append(min_h)
    return tuple(sig)


def exact_jaccard(s1: Set[int], s2: Set[int]) -> float:
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    inter = len(s1 & s2)
    union = len(s1 | s2)
    return inter / union if union > 0 else 0.0


def minhash_jaccard(sig1: Tuple[int, ...], sig2: Tuple[int, ...]) -> float:
    if not sig1 or len(sig1) != len(sig2):
        return 0.0
    matches = sum(1 for a, b in zip(sig1, sig2) if a == b)
    return matches / len(sig1)


def clean_and_deduplicate(
    records: Sequence[CorpusRecord],
    *,
    jaccard_threshold: float = 0.80,
    shingle_size: int = 5,
    num_perm: int = 64,
    env_max_obs_chars: int = 800,
) -> Tuple[List[CorpusRecord], Dict[str, Any]]:
    """Run Stage 2: Rule-based hygiene + SHA-256 exact dedup + MinHash (0.80) near-dedup."""
    coeffs = _DEFAULT_COEFFS if num_perm == 64 else _generate_minhash_coeffs(num_perm)
    num_bands = 16 if num_perm % 16 == 0 else 8
    rows_per_band = num_perm // num_bands

    hygiene_passed: List[CorpusRecord] = []
    rejected_log: List[Dict[str, Any]] = []
    per_branch_stats: Dict[str, Counter[str]] = defaultdict(Counter)

    for rec in records:
        per_branch_stats[rec.branch]["input"] += 1
        ok, reason = check_hygiene(rec, env_max_obs_chars=env_max_obs_chars)
        if not ok:
            per_branch_stats[rec.branch]["hygiene_rejected"] += 1
            rejected_log.append(
                {
                    "doc_id": rec.doc_id,
                    "branch": rec.branch,
                    "stage": "hygiene",
                    "reason": reason,
                }
            )
        else:
            hygiene_passed.append(rec)

    # Level 1 & Level 2 Deduplication
    seen_sha256: Dict[str, str] = {}
    lsh_buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)
    kept_records: List[CorpusRecord] = []
    kept_shingles: List[Set[int]] = []
    kept_sigs: List[Tuple[int, ...]] = []

    for rec in hygiene_passed:
        # Level 1: Exact SHA-256
        if rec.sha256 in seen_sha256:
            per_branch_stats[rec.branch]["exact_dup_rejected"] += 1
            rejected_log.append(
                {
                    "doc_id": rec.doc_id,
                    "branch": rec.branch,
                    "stage": "exact_sha256_dedup",
                    "duplicate_of": seen_sha256[rec.sha256],
                }
            )
            continue

        # Level 2: MinHash LSH + Jaccard >= threshold
        shingles = extract_word_shingles(rec.text, k=shingle_size)
        sig = compute_minhash_signature(shingles, coeffs=coeffs)

        candidate_indices: Set[int] = set()
        for b_idx in range(num_bands):
            band_slice = sig[b_idx * rows_per_band : (b_idx + 1) * rows_per_band]
            bucket_key = (b_idx, band_slice)
            for cand_i in lsh_buckets.get(bucket_key, ()):
                candidate_indices.add(cand_i)

        near_dup_of: Optional[str] = None
        best_sim = 0.0
        for cand_i in candidate_indices:
            est_sim = minhash_jaccard(sig, kept_sigs[cand_i])
            real_sim = exact_jaccard(shingles, kept_shingles[cand_i])
            sim = max(est_sim, real_sim)
            if sim >= jaccard_threshold:
                near_dup_of = kept_records[cand_i].doc_id
                best_sim = sim
                break

        if near_dup_of is not None:
            per_branch_stats[rec.branch]["minhash_near_dup_rejected"] += 1
            rejected_log.append(
                {
                    "doc_id": rec.doc_id,
                    "branch": rec.branch,
                    "stage": "minhash_near_dedup",
                    "duplicate_of": near_dup_of,
                    "jaccard": round(best_sim, 4),
                }
            )
            continue

        # Accept record
        new_idx = len(kept_records)
        seen_sha256[rec.sha256] = rec.doc_id
        kept_records.append(rec)
        kept_shingles.append(shingles)
        kept_sigs.append(sig)
        per_branch_stats[rec.branch]["kept"] += 1
        for b_idx in range(num_bands):
            band_slice = sig[b_idx * rows_per_band : (b_idx + 1) * rows_per_band]
            lsh_buckets[(b_idx, band_slice)].append(new_idx)

    total_in = len(records)
    total_kept = len(kept_records)
    summary = {
        "input_count": total_in,
        "hygiene_passed_count": len(hygiene_passed),
        "hygiene_rejected_count": total_in - len(hygiene_passed),
        "exact_dup_rejected_count": sum(v["exact_dup_rejected"] for v in per_branch_stats.values()),
        "minhash_near_dup_rejected_count": sum(
            v["minhash_near_dup_rejected"] for v in per_branch_stats.values()
        ),
        "kept_count": total_kept,
        "retention_rate": round(total_kept / total_in, 4) if total_in > 0 else 0.0,
        "jaccard_threshold": jaccard_threshold,
        "per_branch": {k: dict(v) for k, v in per_branch_stats.items()},
        "rejected_log": rejected_log,
    }
    return kept_records, summary
