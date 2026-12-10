"""Corpus v1 (Step 3C): 5-Stage Decoupled Data Ingestion, Decontamination & Packing Engine."""

from .schema import (
    VALID_BRANCHES,
    VALID_STEP_ORIGINS,
    BRANCH_DEFAULT_RATIOS,
    CorpusRecord,
    compute_normalized_sha256,
    normalize_text_for_hash,
    resolve_branch_ratios,
    load_mix_config,
    write_corpus_jsonl,
    read_corpus_jsonl,
)

__all__ = [
    "VALID_BRANCHES",
    "VALID_STEP_ORIGINS",
    "BRANCH_DEFAULT_RATIOS",
    "CorpusRecord",
    "compute_normalized_sha256",
    "normalize_text_for_hash",
    "resolve_branch_ratios",
    "load_mix_config",
    "write_corpus_jsonl",
    "read_corpus_jsonl",
]
