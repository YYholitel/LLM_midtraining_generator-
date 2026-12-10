"""Pure-Python Reasoning Core finite-automaton source.

The native task generates and renders each NFA problem. Verification reconstructs
the machine from the public prompt, runs the upstream NFA solver, and applies
the upstream task scorer without storing its answer or trace in the sample.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / ".deps"
if VENDOR.is_dir():
    sys.path.insert(0, str(VENDOR))
os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / ".cache/tiktoken")

import reasoning_core
from reasoning_core.tasks.generated.wave0.n04_finite_automaton_execution.n04_finite_automaton_execution import (
    FiniteAutomatonConfig,
    FiniteAutomatonExecution,
    _run_nfa_active,
)
from reasoning_core.template import Entry

try:
    from .base import BaseTaskSource
except ImportError:
    from base import BaseTaskSource

DOMAIN = "finite_automaton_execution"
STATE_LINE = re.compile(
    r"states 0\.\.(\d+), start state (\d+), accepting states \{([0-9, ]+)\}"
)
TRANSITION_LINE = re.compile(r"state (\d+): (.+)")
EDGE = re.compile(r"on ([a-z]) -> \{([0-9, ]+)\}")
WORD_LINE = re.compile(r"the input word is '([a-z]+)' \(length (\d+)\)")
QUERY_LINE = re.compile(r"Compute (.+) after reading the entire input word '([a-z]+)'\.")
BOX = re.compile(r"\\boxed\{\s*(\d+)\s*\}")
FINAL = re.compile(r"(?im)^\s*(?:final answer|answer|答案)\s*[:：]\s*(\d+)\s*$")
BARE = re.compile(r"\s*\d+\s*")
QUERIES = {
    "the number of distinct states that are active (reachable)": "final_active_size",
    "the number of accepting states that are active (reachable)": "accepting_active_count",
    "the largest accepting state that is active": "final_accepting_state",
}


def _numbers(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",")]
    if len(values) != len(set(values)):
        raise ValueError("duplicate state number")
    return values


def parse_automaton(prompt: str) -> dict:
    blocks = prompt.strip().split("\n\n")
    if len(blocks) != 6:
        raise ValueError("unexpected finite-automaton prompt layout")
    state_lines = blocks[0].splitlines()
    alphabet_lines = blocks[1].splitlines()
    transition_lines = blocks[2].splitlines()
    word_lines = blocks[3].splitlines()
    if (len(state_lines) != 2 or state_lines[0] != "States:"
            or len(alphabet_lines) != 2 or alphabet_lines[0] != "Alphabet:"
            or transition_lines[0] != "Transitions:"
            or len(word_lines) != 2 or word_lines[0] != "Word:"):
        raise ValueError("unexpected finite-automaton prompt headers")
    state_match = STATE_LINE.fullmatch(state_lines[1])
    if state_match is None:
        raise ValueError("invalid state declaration")
    maximum, start = map(int, state_match.group(1, 2))
    n_states = maximum + 1
    accepting = set(_numbers(state_match.group(3)))
    if start >= n_states or not accepting or any(s >= n_states for s in accepting):
        raise ValueError("invalid start or accepting set")
    alphabet = re.fullmatch(r"\{([a-z](?:, [a-z])*)\}", alphabet_lines[1])
    if alphabet is None:
        raise ValueError("invalid alphabet")
    letters = alphabet.group(1).split(", ")
    if letters != [chr(ord("a") + i) for i in range(len(letters))]:
        raise ValueError("noncanonical alphabet")
    if len(transition_lines) != n_states + 1:
        raise ValueError("missing transition row")
    table: dict[int, dict[int, list[int]]] = {}
    for expected_state, line in enumerate(transition_lines[1:]):
        row = TRANSITION_LINE.fullmatch(line)
        if row is None or int(row.group(1)) != expected_state:
            raise ValueError("invalid transition row")
        items = row.group(2).split("; ")
        if len(items) != len(letters):
            raise ValueError("missing letter transition")
        table[expected_state] = {}
        for expected_letter, token in enumerate(items):
            match = EDGE.fullmatch(token)
            if match is None or match.group(1) != letters[expected_letter]:
                raise ValueError("invalid letter transition")
            destinations = _numbers(match.group(2))
            if not destinations or any(s >= n_states for s in destinations):
                raise ValueError("invalid destination")
            table[expected_state][expected_letter] = destinations
    word_match = WORD_LINE.fullmatch(word_lines[1])
    if word_match is None:
        raise ValueError("invalid input word")
    word_text, length = word_match.groups()
    if len(word_text) != int(length) or any(ch not in letters for ch in word_text):
        raise ValueError("word outside alphabet")
    query_match = QUERY_LINE.fullmatch(blocks[4])
    if query_match is None or query_match.group(2) != word_text:
        raise ValueError("invalid query")
    query = QUERIES.get(query_match.group(1))
    if query is None:
        raise ValueError("unknown query")
    answer_format = ("The answer is a single state number (integer)."
                     if query == "final_accepting_state"
                     else "The answer is a nonnegative integer.")
    if blocks[5] != answer_format:
        raise ValueError("unexpected answer format")
    return {
        "n_states": n_states,
        "letters": letters,
        "table": table,
        "start": start,
        "accepting": accepting,
        "word": [letters.index(ch) for ch in word_text],
        "query": query,
    }


def template_hash(machine: dict) -> str:
    skeleton = [
        DOMAIN,
        machine["n_states"],
        len(machine["letters"]),
        machine["query"],
        [[sorted(machine["table"][s][ch])
          for ch in range(len(machine["letters"]))]
         for s in range(machine["n_states"])],
    ]
    payload = json.dumps(skeleton, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def gold_answer(task: dict) -> int:
    machine = parse_automaton(task["prompt"])
    active = _run_nfa_active(
        machine["table"], machine["start"], machine["word"]
    )
    accepting_active = active & machine["accepting"]
    if machine["query"] == "final_active_size":
        return len(active)
    if machine["query"] == "accepting_active_count":
        return len(accepting_active)
    if not accepting_active:
        raise ValueError("largest accepting state is undefined")
    return max(accepting_active)


def _extract_final(full_text: str) -> tuple[str | None, str, str | None]:
    boxed = BOX.findall(full_text)
    marked = FINAL.findall(full_text)
    if boxed:
        values, mode = boxed, "boxed_integer"
    elif marked:
        values, mode = marked, "marked_integer"
    elif BARE.fullmatch(full_text):
        values, mode = [full_text.strip()], "bare_integer"
    else:
        return None, "none", "UNPARSEABLE_FINAL"
    if len(set(boxed + marked)) > 1:
        return None, mode, "AMBIGUOUS_FINAL"
    return values[-1], mode, None


class OpeningCoreAutomatonSource(BaseTaskSource):
    """Native finite-automaton generation with prompt-derived offline oracle."""

    def generate(self, n: int, difficulty: float, seed: int) -> list[dict]:
        if n < 0 or not 0 <= difficulty <= 1:
            raise ValueError("n must be nonnegative and difficulty must be in [0, 1]")
        config = FiniteAutomatonConfig(seed=seed)
        config.set_level(round(2 * difficulty))
        native = FiniteAutomatonExecution(config=config)
        old_state = random.getstate()
        random.seed(seed)
        tasks: list[dict] = []
        seen: set[str] = set()
        try:
            attempts = 0
            while len(tasks) < n:
                attempts += 1
                if attempts > max(1000, n * 100):
                    raise RuntimeError("too many duplicate automaton structures")
                entry = native.generate_entry()
                prompt = native.render_prompt(entry.metadata)
                task = {"domain": DOMAIN, "difficulty": difficulty, "prompt": prompt}
                machine = parse_automaton(prompt)
                structural_hash = template_hash(machine)
                if structural_hash in seen:
                    continue
                task["template_hash"] = structural_hash
                if int(entry.answer) != gold_answer(task):
                    raise AssertionError("upstream NFA answer disagrees with prompt")
                if FiniteAutomatonExecution.score_answer(None, entry.answer, entry) != 1:
                    raise AssertionError("upstream NFA answer failed native scorer")
                seen.add(structural_hash)
                task["verifier_meta"] = {
                    "upstream_package": "reasoning_core",
                    "upstream_version": reasoning_core.__version__,
                    "upstream_task": DOMAIN,
                    "generation_mode": "native_generate_entry_render_prompt",
                    "solver": "reasoning_core._run_nfa_active",
                    "scorer": "FiniteAutomatonExecution.score_answer",
                }
                tasks.append(task)
        finally:
            random.setstate(old_state)
        return tasks

    def verify_ground_truth(self, task: dict, full_text: str) -> dict:
        result = {"accept": False, "error_tag": "", "parse_mode": "none"}
        try:
            if task.get("domain") != DOMAIN:
                raise ValueError("wrong domain")
            machine = parse_automaton(task["prompt"])
            if task.get("template_hash") != template_hash(machine):
                raise ValueError("template hash mismatch")
            expected = gold_answer(task)
        except (KeyError, TypeError, ValueError):
            result["error_tag"] = "INVALID_TASK"
            return result
        if not isinstance(full_text, str):
            result["error_tag"] = "UNPARSEABLE_FINAL"
            return result
        answer, mode, error = _extract_final(full_text)
        result["parse_mode"] = mode
        if error:
            result["error_tag"] = error
            return result
        entry = Entry(metadata={}, answer=str(expected))
        result["accept"] = FiniteAutomatonExecution.score_answer(None, answer, entry) == 1
        result["error_tag"] = "OK" if result["accept"] else "WRONG_ANSWER"
        return result
