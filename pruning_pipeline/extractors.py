"""Extract canonical answer strings without invoking a solver."""

from __future__ import annotations

import re
from dataclasses import dataclass

GRAPH = "graph_pathfinding"
NFA = "finite_automaton_execution"

BOX = re.compile(r"\\boxed\s*\{([^{}]+)\}", re.S)
FINAL_LABEL = re.compile(
    r"(?im)^\s*(?:\*\*|__)?(?:final answer|answer|final result|final(?: space-separated)?(?: node)? path|答案)"
    r"(?:\*\*|__)?\s*[:：=]\s*(?:\*\*|__)?[ \t]*"
)
PATH_CLAIM = re.compile(
    r"(?i)(?:\b(?:minimum-cost directed path|shortest path|final(?: space-separated)?(?: node)? path|"
    r"path(?: from node \d+ to node \d+)?)\b[^:\n]{0,90}?(?:\bis\b|:)|"
    r"\bthe nodes in the path are\s*:?)\s*(.+)$"
)
INTEGER_CLAIM = re.compile(
    r"(?i)\b(?:the (?:final )?(?:answer|result|number of (?:distinct|accepting|active) states"
    r"(?: that are active(?: \(reachable\))?)?|largest accepting state(?: that is active)?))\b\s*(?:is|:|=)\s*(.+)$"
)
FENCE = re.compile(r"(?i)^(\x60{3,}|~{3,})(?:text|latex|math|plain)?\s*$")


COUNT = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)"
NUMBER_WORDS = "zero one two three four five six seven eight nine ten".split()
INTEGER_END = (
    rf"\s*(?:[:=]\s*)?(?P<value>{COUNT})"
    r"(?:\s*\((?:only\s+)?states?\s+\d+(?:(?:,\s*|\s+and\s+)\d+)*\))?\s*[.!]?$"
)
READ_END = r"(?:\s+(?:after\s+(?:reading|processing)\s+(?:the\s+)?(?:entire\s+)?(?:input(?:\s+word)?|word|sequence)(?:\s+['\x22][ab]+['\x22])?|at\s+the\s+end))?"
ACTIVE = r"(?:(?:\s+that\s+(?:is|are)\s+active|\s+active|\s+reachable)(?:\s*\(reachable\))?)"
COUNT_CLAIM = re.compile(
    rf"\b(?:the (?:total )?number of (?:distinct\s+|accepting\s+|active\s+)*states"
    rf"(?:{ACTIVE})?{READ_END})\s+(?:is|equals){INTEGER_END}", re.I
)
MAX_CLAIM = re.compile(
    rf"\b(?:the )?(?:largest|highest(?:[- ]numbered)?) accepting state(?:{ACTIVE})?{READ_END}"
    rf"\s+(?:is|equals)\s+(?:state\s+)?{INTEGER_END}", re.I
)
THERE_CLAIM = re.compile(
    rf"\bthere\s+(?:are|is)\s+(?P<value>{COUNT})\s+(?:distinct\s+|active\s+|accepting\s+)*states?"
    rf"(?:{ACTIVE})?{READ_END}\s*[.!]?$", re.I
)
ANSWER_CLAIM = re.compile(rf"\b(?:the )?(?:final )?(?:answer|result)\s+(?:is|equals){INTEGER_END}", re.I)


def normalize(value, domain):
    s = value.strip().rstrip(".;").strip()
    wrappers = [("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"),
                ("[", "]"), ("(", ")"), ("**", "**"), ("__", "__"), (chr(96), chr(96))]
    while s:
        for left, right in wrappers:
            if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
                s = s[len(left):-len(right)].strip()
                break
        else:
            break
    if domain == NFA:
        return str(int(s)) if re.fullmatch(r"\d+", s) else None
    s = re.sub(r"\\(?:longrightarrow|rightarrow|to)\b|[→⟶]", "->", s)
    s = re.sub(r"(?i)\bnode\s+(?=\d)", "", s)
    if not re.fullmatch(r"\d+(?:(?:\s*(?:,|->)\s*|\s+)\d+)*", s):
        return None
    return " ".join(str(int(x)) for x in re.findall(r"\d+", s))


def significant_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip() and not FENCE.fullmatch(line.strip())
            and line.strip() not in {"$$", r"\[", r"\]"}]


def explicit_candidates(text, domain):
    candidates = {v for m in BOX.finditer(text) if (v := normalize(m[1], domain)) is not None}
    for m in FINAL_LABEL.finditer(text):
        tail = significant_lines(text[m.end():])
        if tail:
            value = normalize(tail[0], domain)
            if value is not None:
                candidates.add(value)
    return candidates


def terminal_candidate(text, domain):
    lines = significant_lines(text)
    if not lines:
        return None
    value = normalize(lines[-1], domain)
    if value is None:
        claim = (PATH_CLAIM if domain == GRAPH else INTEGER_CLAIM).search(lines[-1])
        if claim:
            value = normalize(claim[1], domain)
    if domain == GRAPH and value is not None and len(value.split()) < 2:
        return None
    return value


def natural_automaton_end(text, prompt):
    lines = significant_lines(text)
    if not lines:
        return None
    line = lines[-1]
    query = next((part for part in prompt.splitlines() if part.startswith("Compute the ")), "")
    asks_maximum = "largest accepting state" in query
    asks_accepting_count = "number of accepting states" in query
    asks_active_count = "number of distinct states" in query
    for pattern in (ANSWER_CLAIM, MAX_CLAIM, COUNT_CLAIM, THERE_CLAIM):
        match = pattern.search(line)
        if not match:
            continue
        if pattern is MAX_CLAIM and not asks_maximum:
            continue
        if pattern in (COUNT_CLAIM, THERE_CLAIM):
            claim = match[0].lower()
            if not (asks_accepting_count or asks_active_count) or not re.search(r"\b(?:active|reachable)\b", claim):
                continue
            if (re.search(r"\baccepting\b", claim) is not None) != asks_accepting_count:
                continue
        value = match["value"].lower()
        return str(int(value) if value.isdigit() else NUMBER_WORDS.index(value))
    return None


@dataclass(frozen=True)
class Extraction:
    answer: str | None
    parse_mode: str
    error_tag: str


def extract_final_answer(text: str, domain: str, *, prompt: str = "") -> Extraction:
    """Return answer syntax only. Pass the prompt for typed automaton conclusions."""
    if domain not in {GRAPH, NFA}:
        return Extraction(None, "none", "UNSUPPORTED_DOMAIN")
    if not isinstance(text, str):
        return Extraction(None, "none", "UNPARSEABLE_FINAL")
    explicit = explicit_candidates(text, domain)
    if len(explicit) > 1:
        return Extraction(None, "normalized_explicit", "AMBIGUOUS_FINAL")
    if explicit:
        return Extraction(next(iter(explicit)), "normalized_explicit", "OK")
    bare_or_claim = terminal_candidate(text, domain)
    if bare_or_claim is not None:
        return Extraction(bare_or_claim, "terminal_plaintext", "OK")
    if domain == NFA:
        natural = natural_automaton_end(text, prompt)
        if natural is not None:
            return Extraction(natural, "automaton_natural_end", "OK")
    return Extraction(None, "none", "UNPARSEABLE_FINAL")
