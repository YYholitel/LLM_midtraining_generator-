"""Stage 4: Thorough De-shelling and Natural Reasoning Text Normalization (`corpus_v1/deshell.py`).

Strips:
  - 2-shot / few-shot demonstration prefixes
  - System prompts & chat template wrappers (<|im_start|>, [INST], <<SYS>>, System:)
  - Special control tokens (<|endoftext|>, <|im_end|>, <|eot_id|>)
  - Repair scaffold hints (`Check: Check your substitution...`)
  - Mechanical solver black-box logs (`[VERIFIER_LOG]`, `[SOLVER_DUMP]`, SymPy black-box dumps in non-env branches)

For `branch_env`, preserves concise `Reasoning -> Check/Execute -> Brief Observation -> Correction`
structure and refreshes `env_obs_spans` character offsets.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

from .clean_and_dedup import truncate_env_observations
from .schema import CorpusRecord

# 1. Special control tokens & chat wrappers
SPECIAL_TOKENS_RE = re.compile(
    r"<\|im_start\|>\s*(?:system|user|assistant)\s*\n?|"
    r"<\|im_end\|>|"
    r"<\|endoftext\|>|"
    r"<\|eot_id\|>|"
    r"<\|begin_of_text\|>|"
    r"<\|start_header_id\|>.*?<\|end_header_id\|>\s*\n?|"
    r"\[INST\]|\[/INST\]|"
    r"<<SYS>>.*?<</SYS>>\s*\n?",
    re.DOTALL | re.IGNORECASE,
)

# 2. System prompt blocks
SYSTEM_BLOCK_RE = re.compile(
    r"^(?:System\s*(?:Prompt)?\s*:\s*.*?\n(?:\n|$))+|"
    r"^You are a (?:rigorous|helpful) mathematics (?:solver|assistant).*?\n(?:\n|$)|"
    r"^Solve the following mathematics problem step by step\.\s*\n"
    r"First state any key domain or sign constraints.*?\n\n",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)

# 3. 2-shot / Few-shot prefix blocks
FEW_SHOT_PREFIX_RE = re.compile(
    r"^(?:Here are two examples.*?\n)?"
    r"(?:(?:###\s*)?\[?Example\s*1\]?.*?(?:###\s*)?\[?Example\s*2\]?.*?"
    r"(?:(?:###\s*)?\[?(?:Target\s+Problem|Now\s+solve|Problem\s*3|Actual\s+Problem)\]?\s*:?\s*\n))",
    re.DOTALL | re.IGNORECASE,
)

# 4. Repair scaffold check hints & mechanical solver black-box logs
REPAIR_HINT_RE = re.compile(
    r"^\s*Check:\s*(?:Check your substitution|Check the constant factor|Put the complete mathematical answer|State the domain|Verify each candidate root).*?\n",
    re.IGNORECASE | re.MULTILINE,
)

BLACKBOX_SOLVER_LOG_RE = re.compile(
    r"\[(?:VERIFIER_LOG|SOLVER_DUMP|SYMPY_BLACKBOX|PRUNER_TRACE|DEBUG_LOG)\].*?(?:\[/(?:VERIFIER_LOG|SOLVER_DUMP|SYMPY_BLACKBOX|PRUNER_TRACE|DEBUG_LOG)\]|\n|$)|"
    r"<(?:solver_log|verifier_trace|blackbox_dump)>.*?</(?:solver_log|verifier_trace|blackbox_dump)>\s*\n?",
    re.DOTALL | re.IGNORECASE,
)

# SymPy code dump blocks inside non-env branches
NON_ENV_SYMPY_BLOCK_RE = re.compile(
    r"(?:Let's confirm this using SymPy in Python\.?\s*)?"
    r"```python\s*\n.*?import sympy.*?\n```\s*\n"
    r"(?:```output\s*\n.*?\n```\s*\n?)?",
    re.DOTALL | re.IGNORECASE,
)

USING_SYMPY_PHRASE_RE = re.compile(
    r"\s+using Python and SymPy",
    re.IGNORECASE,
)

# Forbidden residual shell markers for post-deshell verification
FORBIDDEN_RESIDUAL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("chat_control_token", re.compile(r"<\|(?:im_start|im_end|endoftext|eot_id)\|>")),
    ("llama_inst_tag", re.compile(r"\[/?INST\]|<<SYS>>|<</SYS>>")),
    ("two_shot_example_header", re.compile(r"(?:^|\n)\s*(?:###\s*)?\[?Example\s*[12]\]?\s*:", re.IGNORECASE)),
    ("blackbox_solver_log", re.compile(r"\[(?:VERIFIER_LOG|SOLVER_DUMP|SYMPY_BLACKBOX|PRUNER_TRACE)\]")),
    ("repair_check_scaffold", re.compile(r"^\s*Check:\s*Put the complete mathematical answer", re.IGNORECASE | re.MULTILINE)),
)


def deshell_text(text: str, branch: str = "branch_solve") -> Tuple[str, List[str]]:
    """Strip all outer shells, 2-shot prefixes, control tokens, and black-box solver logs.

    Returns `(cleaned_text, list_of_stripped_kinds)`.
    """
    s = text
    stripped_kinds: List[str] = []

    # 1. Strip special chat/control tokens
    if SPECIAL_TOKENS_RE.search(s):
        s = SPECIAL_TOKENS_RE.sub("", s)
        stripped_kinds.append("special_control_tokens")

    # 2. Strip 2-shot / few-shot demonstration prefix
    if FEW_SHOT_PREFIX_RE.search(s):
        s = FEW_SHOT_PREFIX_RE.sub("", s)
        stripped_kinds.append("two_shot_prefix")

    # Also handle multi-turn "Example 1: ... Example 2: ... Target:" variants
    if re.search(r"(?:^|\n)\s*Example\s*1\s*:", s, re.IGNORECASE) and re.search(
        r"(?:^|\n)\s*Example\s*2\s*:", s, re.IGNORECASE
    ):
        parts = re.split(
            r"(?:^|\n)\s*(?:Target\s*Problem|Problem|Question|Task)\s*:\s*",
            s,
            flags=re.IGNORECASE,
        )
        if len(parts) >= 2:
            s = parts[-1]
            if "two_shot_prefix" not in stripped_kinds:
                stripped_kinds.append("two_shot_prefix")

    # 3. Strip system block headers
    if SYSTEM_BLOCK_RE.search(s):
        s = SYSTEM_BLOCK_RE.sub("", s)
        stripped_kinds.append("system_shell_header")

    # 4. Strip repair scaffold check instructions
    if REPAIR_HINT_RE.search(s):
        s = REPAIR_HINT_RE.sub("", s)
        stripped_kinds.append("repair_check_hint")

    # 5. Strip mechanical black-box solver logs
    if BLACKBOX_SOLVER_LOG_RE.search(s):
        s = BLACKBOX_SOLVER_LOG_RE.sub("", s)
        stripped_kinds.append("blackbox_solver_log")

    # 6. For non-env branches, strip inline SymPy execution dumps
    if branch != "branch_env":
        if NON_ENV_SYMPY_BLOCK_RE.search(s):
            s = NON_ENV_SYMPY_BLOCK_RE.sub("", s)
            stripped_kinds.append("non_env_sympy_code_dump")
        if USING_SYMPY_PHRASE_RE.search(s):
            s = USING_SYMPY_PHRASE_RE.sub("", s)
            stripped_kinds.append("using_sympy_phrase")

    # Normalize excessive blank lines
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s, stripped_kinds


def verify_deshelled_clean(text: str) -> Tuple[bool, List[str]]:
    """Verify that zero residual shell markers remain in `text`."""
    violations: List[str] = []
    for name, pat in FORBIDDEN_RESIDUAL_PATTERNS:
        if pat.search(text):
            violations.append(name)
    return (len(violations) == 0), violations


def deshell_corpus(
    records: Sequence[CorpusRecord],
    env_max_obs_chars: int = 800,
) -> Tuple[List[CorpusRecord], Dict[str, Any]]:
    """Run Stage 4 de-shelling across all records and verify zero shell residuals."""
    out_records: List[CorpusRecord] = []
    stripped_counter: Counter[str] = Counter()
    docs_modified = 0
    residual_failures: List[Dict[str, Any]] = []

    for rec in records:
        cleaned, kinds = deshell_text(rec.text, branch=rec.branch)
        if kinds:
            docs_modified += 1
            for k in kinds:
                stripped_counter[k] += 1

        if rec.branch == "branch_env":
            cleaned, spans, _ = truncate_env_observations(
                cleaned, max_obs_chars=env_max_obs_chars
            )
            rec.env_obs_spans = spans if spans else None

        rec.text = cleaned
        rec.refresh_sha256()

        is_clean, violations = verify_deshelled_clean(rec.text)
        if not is_clean:
            residual_failures.append({"doc_id": rec.doc_id, "violations": violations})
        out_records.append(rec)

    summary = {
        "total_records": len(records),
        "docs_deshelled_count": docs_modified,
        "stripped_pattern_counts": dict(stripped_counter),
        "residual_shell_violation_count": len(residual_failures),
        "all_clean_verified": len(residual_failures) == 0,
        "residual_failures": residual_failures,
    }
    return out_records, summary
