"""RL Trajectory Backflow & Dual-Track Verified Rewriting Engine (`corpus_v1/rl_backflow.py`).

Replaces synthetic template-stuffed `branch_env` with two clean, verifiable,
contamination-proof branches fed from real DAPO/RL rollouts:

  - Track A (`branch_backflow_clean`):
      High-signal RL rollouts from sweet-spot difficulty groups (pass_rate in [2/8, 6/8]),
      filtered by health/consistency/diversity (<=3 per problem, Jaccard < 0.70), polished
      with immutable prompts, de-shelled, and re-verified by deterministic verifiers.
  - Track B (`branch_rewrite_verified`):
      Hard RL seeds (pass_rate in [0/8, 4/8]) mutated into novel math problems + clean
      solutions + executable Python/SymPy verification code. Only mutations whose isolated
      SymPy verification script executes cleanly and confirms the boxed answer are accepted.

Four-Layer Anti-Contamination Defense:
  1. Pre-Rewrite Gate: template_hash + 13-gram + SymPy canonical math fingerprint against
     all holdouts (241 math, 500 cross-domain, dev_states, external MATH-500/AIME/GSM8K).
  2. Generation-Split Gate: rejects prompts already consumed or reserved for `Pool_RL_Fresh`,
     and writes `consumed_by_midtrain_hashes.json` to permanently exclude backflowed problems
     from future RL probes and evaluation sets.
  3. Post-Rewrite Gate: re-runs `Decontaminator` + 5-gram MinHash/Jaccard (>=0.65 block,
     >=0.50 audit flag) + canonical math fingerprint on every rewritten problem & trajectory.
  4. Style & Collapse Guard: strips chat openers / `<think>` / fake code fences, enforces
     per-problem cap (<=3), and leaves >=30% general Replay for downstream packing.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import sympy as sp

from menv_v2.schemas import ProblemSpec
from menv_v2.verifier import MathVerifier

from .clean_and_dedup import (
    compute_minhash_signature,
    detect_ngram_infinite_loop,
    exact_jaccard,
    extract_word_shingles,
    minhash_jaccard,
    normalize_math_latex,
)
from .decontaminate import (
    MATH_HOLDOUT_241_PATH,
    RC_HOLDOUT_500_PATH,
    Decontaminator,
    extract_core_problem_body,
)
from .deshell import deshell_text, verify_deshelled_clean
from .pack_shards import DEFAULT_TOKENIZER_PATH, Qwen3CpuTokenizer
from .schema import CorpusRecord, compute_normalized_sha256, write_corpus_jsonl

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Disallowed fake-tool / chat / shell markers inside clean reasoning trajectories
FORBIDDEN_TOOL_OR_SHELL_RE = re.compile(
    r"```(?:python|output|bash|sh)\b|"
    r"(?:^|\n)\s*Action\s*:\s*(?:verify|run_sympy)|"
    r"\[OBS\]|\[/OBS\]|"
    r"<think>|</think>|"
    r"sympy_verifier_v1_outcome",
    re.IGNORECASE,
)

CHAT_OPENER_RE = re.compile(
    r"^(?:(?:(?:Sure|Certainly|Of course)[!,.]?\s*)?"
    r"(?:Here(?:'s| is) (?:the |a )?(?:cleaned|polished|revised|step-by-step|detailed)?\s*(?:solution|derivation|answer|response)[^\n]*|"
    r"(?:Sure|Certainly|Of course)[!,.]?)\s*\n+)+",
    re.IGNORECASE,
)

BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}")
MATH_SEGMENT_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|(?<!\$)\$([^$\n]+)\$(?!\$)|\\\((.+?)\\\)",
    re.DOTALL,
)

# AST safety allowlist for Track B SymPy verification scripts
ALLOWED_VERIFY_IMPORTS: Set[str] = {"sympy", "math", "fractions", "decimal"}
FORBIDDEN_AST_CALL_NAMES: Set[str] = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
}


# ---------------------------------------------------------------------------
# Helpers: Boxed extraction, canonical math fingerprinting, SymPy sandbox
# ---------------------------------------------------------------------------


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the last `\\boxed{...}` content from a math solution."""
    matches = list(BOXED_RE.finditer(text or ""))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def normalize_answer_str(ans: str) -> str:
    s = (ans or "").strip()
    s = re.sub(r"\s+", "", s)
    s = s.replace(r"\left", "").replace(r"\right", "")
    return s


def answers_equivalent(a: Optional[str], b: Optional[str]) -> bool:
    """Check whether two boxed math answers match exactly or symbolically via SymPy."""
    if not a or not b:
        return False
    na, nb = normalize_answer_str(a), normalize_answer_str(b)
    if na == nb:
        return True
    try:
        ea = sp.sympify(na.replace("^", "**"))
        eb = sp.sympify(nb.replace("^", "**"))
        diff = sp.simplify(ea - eb)
        if diff == 0:
            return True
    except Exception:
        pass
    return False


def extract_canonical_math_fingerprints(text: str) -> Set[str]:
    """Extract normalized mathematical expression fingerprints from LaTeX/math segments.

    Catches mathematically identical problems even if surrounding English/Chinese wording
    is paraphrased during rewriting.
    """
    fps: Set[str] = set()
    if not text:
        return fps
    for m in MATH_SEGMENT_RE.finditer(text):
        seg = next((g for g in m.groups() if g is not None), "")
        cleaned = seg.strip()
        if len(cleaned) < 6:
            continue
        # Normalize whitespace, styling commands, and variable spacing
        norm = re.sub(r"\\(?:left|right|displaystyle|text\{[^}]*\}|,|;|!|quad|qquad)", "", cleaned)
        norm = re.sub(r"\s+", "", norm).lower()
        if len(norm) >= 6:
            fps.add(hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16])
    return fps


def _check_verify_script_ast_safe(code: str) -> Tuple[bool, Optional[str]]:
    """Static AST check restricting Track B verification code to pure math/SymPy."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_VERIFY_IMPORTS:
                    return False, f"forbidden_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in ALLOWED_VERIFY_IMPORTS:
                return False, f"forbidden_import_from:{node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_AST_CALL_NAMES:
                return False, f"forbidden_call:{node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                return False, f"forbidden_dunder_attr:{node.func.attr}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_dunder_access:{node.attr}"
    return True, None


def execute_sympy_verification_script(
    verify_code: str,
    expected_boxed: str,
    *,
    timeout_sec: float = 5.0,
) -> Tuple[bool, str, Optional[str]]:
    """Execute Track B SymPy verification script in an isolated Python subprocess.

    The script must exit 0 and print a line starting with `VERIFIED:` whose value
    matches `expected_boxed` (exact or SymPy-equivalent).
    """
    if not verify_code or not verify_code.strip():
        return False, "empty_verify_code", None

    safe, err = _check_verify_script_ast_safe(verify_code)
    if not safe:
        return False, f"unsafe_verify_code:{err}", None

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", verify_code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "verify_script_timeout", None
    except Exception as exc:
        return False, f"verify_subprocess_error:{exc}", None

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:]
        return False, f"verify_nonzero_exit({proc.returncode}):{err_tail}", None

    verified_val: Optional[str] = None
    for line in proc.stdout.splitlines():
        if line.strip().startswith("VERIFIED:"):
            verified_val = line.split("VERIFIED:", 1)[1].strip()
    if not verified_val:
        return False, "missing_VERIFIED_output_line", None

    if not answers_equivalent(verified_val, expected_boxed):
        return (
            False,
            f"sympy_answer_mismatch(script={verified_val!r}, boxed={expected_boxed!r})",
            verified_val,
        )
    return True, "OK", verified_val


def clean_polished_text(text: str) -> str:
    """Strip chat openers, `<think>` blocks, and outer shells from rewritten text."""
    s = re.sub(r"<think>.*?</think>\s*", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    s = CHAT_OPENER_RE.sub("", s.strip())
    s, _ = deshell_text(s, branch="branch_solve")
    return normalize_math_latex(s)


# ---------------------------------------------------------------------------
# Post-Rewrite Blacklist Index (13-gram + 5-gram MinHash + Canonical Math FP)
# ---------------------------------------------------------------------------


class MultiLayerContaminationGuard:
    """Combines Decontaminator (template_hash + 13-gram/anchor), 5-gram MinHash/Jaccard,
    canonical math expression fingerprints, and RL generation-split blacklists.
    """

    def __init__(
        self,
        *,
        blacklist_paths: Optional[Sequence[Tuple[str, Path]]] = None,
        consumed_hashes: Optional[Set[str]] = None,
        fresh_rl_hashes: Optional[Set[str]] = None,
        minhash_block_threshold: float = 0.65,
        minhash_warn_threshold: float = 0.50,
    ) -> None:
        self.decon = Decontaminator(ngram_size=13)
        self.minhash_block_threshold = float(minhash_block_threshold)
        self.minhash_warn_threshold = float(minhash_warn_threshold)
        self.consumed_hashes: Set[str] = set(consumed_hashes or set())
        self.fresh_rl_hashes: Set[str] = set(fresh_rl_hashes or set())

        self._bl_prompt_meta: List[Tuple[str, str]] = []
        self._bl_shingles: List[Set[int]] = []
        self._bl_sigs: List[Tuple[int, ...]] = []
        self._bl_math_fps: Dict[str, Tuple[str, str]] = {}

        paths = list(blacklist_paths) if blacklist_paths is not None else [
            ("math_holdout_241", MATH_HOLDOUT_241_PATH),
            ("rc_holdout_500", RC_HOLDOUT_500_PATH),
        ]
        for src_name, path in paths:
            p = Path(path)
            if not p.exists():
                continue
            self.register_blacklist_file(p, source_name=src_name)

    def register_blacklist_file(self, path: Path, source_name: Optional[str] = None) -> int:
        src = source_name or path.stem
        # Support both JSONL and JSON list (e.g. baseline_pilot/dev_states.json)
        rows: List[Dict[str, Any]] = []
        if path.suffix.lower() == ".json":
            raw_obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw_obj, list):
                rows = [r for r in raw_obj if isinstance(r, dict)]
            elif isinstance(raw_obj, dict):
                for key in ("problems", "states", "items", "records"):
                    if isinstance(raw_obj.get(key), list):
                        rows.extend(r for r in raw_obj[key] if isinstance(r, dict))
        else:
            self.decon.register_blacklist_jsonl(path, source_name=src)
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))

        for idx, row in enumerate(rows):
            item_id = str(
                row.get("problem_id")
                or row.get("task_id")
                or row.get("state_id")
                or row.get("id")
                or f"{src}_{idx}"
            )
            th = str(row.get("template_hash") or "").strip()
            if th:
                self.decon.blacklist_hashes[th] = (src, item_id)
            prompt = str(
                row.get("prompt")
                or row.get("problem")
                or row.get("problem_text")
                or row.get("question")
                or ""
            ).strip()
            if not prompt:
                continue
            core = extract_core_problem_body(prompt)
            sh = extract_word_shingles(core, k=5)
            if sh:
                self._bl_prompt_meta.append((src, item_id))
                self._bl_shingles.append(sh)
                self._bl_sigs.append(compute_minhash_signature(sh))
            for fp in extract_canonical_math_fingerprints(prompt):
                self._bl_math_fps.setdefault(fp, (src, item_id))
        return len(rows)

    def check_generation_split(
        self,
        *,
        template_hash: str,
        prompt_id: str,
    ) -> Tuple[bool, Optional[str]]:
        """Enforce Generation Split: block already-consumed or Pool_RL_Fresh prompts."""
        if template_hash and template_hash in self.consumed_hashes:
            return True, f"already_consumed_by_midtrain:{template_hash}"
        if prompt_id and prompt_id in self.consumed_hashes:
            return True, f"already_consumed_by_midtrain:{prompt_id}"
        if template_hash and template_hash in self.fresh_rl_hashes:
            return True, f"reserved_for_fresh_rl_pool:{template_hash}"
        if prompt_id and prompt_id in self.fresh_rl_hashes:
            return True, f"reserved_for_fresh_rl_pool:{prompt_id}"
        return False, None

    def inspect(
        self,
        *,
        doc_id: str,
        prompt: str,
        full_text: str,
        template_hash: str,
        branch: str,
        domain: str,
        check_minhash: bool = True,
        check_math_fp: bool = True,
    ) -> Tuple[bool, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Run full multi-layer contamination check.

        Returns `(is_blocked, block_detail, near_miss_warning)`.
        """
        rec = CorpusRecord(
            doc_id=doc_id,
            source="backflow_check",
            domain=domain,
            branch=branch,
            difficulty=0.5,
            template_hash=template_hash,
            sha256=compute_normalized_sha256(full_text),
            token_len=0,
            text=full_text,
            meta={"prompt": prompt},
        )
        is_hit, detail = self.decon.inspect_record(rec)
        if is_hit:
            return True, detail, None

        if check_math_fp:
            for fp in extract_canonical_math_fingerprints(prompt):
                if fp in self._bl_math_fps:
                    src, item_id = self._bl_math_fps[fp]
                    return True, {
                        "doc_id": doc_id,
                        "reason": "canonical_math_expression_overlap",
                        "matched_blacklist": src,
                        "matched_eval_id": item_id,
                        "math_fingerprint": fp,
                    }, None

        warn: Optional[Dict[str, Any]] = None
        if check_minhash and self._bl_shingles:
            core = extract_core_problem_body(prompt)
            cand_sh = extract_word_shingles(core, k=5)
            if cand_sh:
                cand_sig = compute_minhash_signature(cand_sh)
                best_sim = 0.0
                best_meta: Optional[Tuple[str, str]] = None
                for bl_sh, bl_sig, meta in zip(self._bl_shingles, self._bl_sigs, self._bl_prompt_meta):
                    est = minhash_jaccard(cand_sig, bl_sig)
                    if est < (self.minhash_warn_threshold - 0.15):
                        # Fast reject unless exact check needed for very short prompts
                        if len(cand_sh) >= 8 and len(bl_sh) >= 8:
                            continue
                    sim = exact_jaccard(cand_sh, bl_sh)
                    if sim > best_sim:
                        best_sim = sim
                        best_meta = meta
                if best_meta is not None and best_sim >= self.minhash_block_threshold:
                    return True, {
                        "doc_id": doc_id,
                        "reason": "post_rewrite_minhash_jaccard_overlap",
                        "matched_blacklist": best_meta[0],
                        "matched_eval_id": best_meta[1],
                        "jaccard": round(best_sim, 4),
                    }, None
                if best_meta is not None and best_sim >= self.minhash_warn_threshold:
                    warn = {
                        "doc_id": doc_id,
                        "reason": "near_miss_minhash_review",
                        "matched_blacklist": best_meta[0],
                        "matched_eval_id": best_meta[1],
                        "jaccard": round(best_sim, 4),
                    }

        return False, None, warn


# ---------------------------------------------------------------------------
# Rewriter Backends (Strong-Model OpenAI-Compatible API + Deterministic Mock)
# ---------------------------------------------------------------------------


@dataclass
class RewriteMutationResult:
    new_prompt: str
    new_solution: str
    verify_code: str
    expected_boxed: str
    mutation_type: str = "constraint_shift"


class BaseRewriter:
    def polish_trajectory(self, prompt: str, raw_response: str, domain: str) -> str:
        raise NotImplementedError

    def mutate_problem(self, seed_prompt: str, domain: str, seed_idx: int) -> Optional[RewriteMutationResult]:
        raise NotImplementedError


class OpenAICompatibleRewriter(BaseRewriter):
    """Calls a strong teacher model via OpenAI-compatible `/v1/chat/completions`."""

    def __init__(
        self,
        api_base: str,
        model_name: str,
        api_key: str = "EMPTY",
        timeout_sec: float = 90.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    def _chat(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 1536) -> str:
        url = f"{self.api_base}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    def polish_trajectory(self, prompt: str, raw_response: str, domain: str) -> str:
        system = (
            "You are a rigorous mathematics editor preparing clean mid-training derivations. "
            "Rewrite the draft solution into concise, natural mathematical prose. "
            "Rules: (1) Do NOT alter the problem or final answer; (2) Remove dead-ends, repetition, "
            "chat filler, and any code/output fences; (3) Keep key domain checks and place the final "
            "answer inside \\boxed{...}."
        )
        user = f"Problem:\n{prompt}\n\nDraft Solution:\n{raw_response}\n\nClean Solution:"
        return self._chat(system, user, temperature=0.1, max_tokens=1400)

    def mutate_problem(self, seed_prompt: str, domain: str, seed_idx: int) -> Optional[RewriteMutationResult]:
        system = (
            "You are a math problem author. Given a seed problem, create a genuinely new, "
            "self-contained math problem by changing constraints, structure, or reversing the "
            "direction (do NOT merely swap a single constant). Return strict JSON with keys: "
            "`new_prompt`, `new_solution` (natural prose ending in \\boxed{...}, NO code fences), "
            "`verify_code` (pure Python/SymPy script printing `VERIFIED: <answer>`), and `mutation_type`."
        )
        user = f"Domain: {domain}\nSeed Problem:\n{seed_prompt}\n\nReturn strict JSON only."
        raw = self._chat(system, user, temperature=0.6, max_tokens=1600)
        # Extract JSON block
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        new_prompt = str(obj.get("new_prompt") or "").strip()
        new_sol = str(obj.get("new_solution") or "").strip()
        verify_code = str(obj.get("verify_code") or "").strip()
        boxed = extract_last_boxed(new_sol) or ""
        if not new_prompt or not new_sol or not verify_code or not boxed:
            return None
        return RewriteMutationResult(
            new_prompt=new_prompt,
            new_solution=new_sol,
            verify_code=verify_code,
            expected_boxed=boxed,
            mutation_type=str(obj.get("mutation_type") or "structural_mutation"),
        )


class MockRewriter(BaseRewriter):
    """Deterministic pure-CPU rewriter for unit tests and dry runs."""

    def polish_trajectory(self, prompt: str, raw_response: str, domain: str) -> str:
        # Clean filler and return deterministic natural derivation preserving boxed answer
        cleaned = clean_polished_text(raw_response)
        cleaned = re.sub(r"\bWait,\s+let me rethink[^\n]*\n?", "", cleaned, flags=re.IGNORECASE)
        return cleaned

    def mutate_problem(self, seed_prompt: str, domain: str, seed_idx: int) -> Optional[RewriteMutationResult]:
        # Construct deterministic novel quadratic/integral/radical mutations with real SymPy verification
        a = 2 + (seed_idx % 5)
        b = 3 + ((seed_idx * 3) % 7)
        r1 = a + 1
        r2 = -b
        # Problem: solve sqrt((a + b) * x + r1 * r2 + ...) -> build clean domain-constrained equation
        # Specifically: solve (x - r1)(x - r2) = 0 subject to x > 0 -> unique positive root r1
        b_coef = -(r1 + r2)
        c_coef = r1 * r2
        sign_b = "+" if b_coef >= 0 else "-"
        sign_c = "+" if c_coef >= 0 else "-"
        new_prompt = (
            f"Find the unique real number $x > 0$ satisfying the constrained polynomial equation "
            f"$x^2 {sign_b} {abs(b_coef)}x {sign_c} {abs(c_coef)} = 0$ (variant #{seed_idx}). "
            f"Check the positivity constraint explicitly and place the final answer in \\boxed{{...}}."
        )
        new_solution = (
            f"We factor the quadratic expression $x^2 {sign_b} {abs(b_coef)}x {sign_c} {abs(c_coef)} = 0$.\n"
            f"Notice that $(x - {r1})(x + {b}) = 0$, which yields two algebraic candidates: "
            f"$x_1 = {r1}$ and $x_2 = {r2}$.\n"
            f"Applying the explicit domain constraint $x > 0$, we eliminate $x_2 = {r2} \\le 0$ "
            f"and retain $x_1 = {r1} > 0$.\n"
            f"Substituting $x = {r1}$ back confirms ${r1}^2 {sign_b} {abs(b_coef)}({r1}) {sign_c} {abs(c_coef)} = 0$.\n"
            f"Therefore, the unique valid solution is $\\boxed{{{r1}}}$."
        )
        verify_code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x', real=True)\n"
            f"sols = [s for s in sp.solve(x**2 + ({b_coef})*x + ({c_coef}), x) if s > 0]\n"
            "assert len(sols) == 1\n"
            "print(f'VERIFIED: {sols[0]}')\n"
        )
        return RewriteMutationResult(
            new_prompt=new_prompt,
            new_solution=new_solution,
            verify_code=verify_code,
            expected_boxed=str(r1),
            mutation_type="domain_constrained_quadratic_variant",
        )


# ---------------------------------------------------------------------------
# Rollout Filtering & Dual-Track Pipeline
# ---------------------------------------------------------------------------


@dataclass
class BackflowConfig:
    track_a_min_pass_rate: float = 0.25       # 2/8
    track_a_max_pass_rate: float = 0.75       # 6/8
    include_low_pass_in_track_a: bool = False # 1/8 high-risk kept out of auto Track A by default
    track_b_max_pass_rate: float = 0.50       # 0/8 .. 4/8 hard seeds for Track B
    min_tokens: int = 150
    max_tokens: int = 1400
    max_per_problem: int = 3
    intra_problem_max_jaccard: float = 0.70
    minhash_block_threshold: float = 0.65
    minhash_warn_threshold: float = 0.50
    sympy_timeout_sec: float = 5.0
    max_track_b_mutations_per_seed: int = 1


def _default_process_consistency_check(prompt: str, response: str) -> Tuple[bool, str]:
    """Lightweight deterministic process sanity check before polishing."""
    boxed = extract_last_boxed(response)
    if not boxed:
        return False, "missing_boxed_answer"
    # Ensure meaningful derivation precedes the boxed conclusion (not bare guess)
    first_box_idx = response.find(r"\boxed")
    if first_box_idx < 40:
        return False, "too_little_reasoning_before_boxed"
    return True, "OK"


def _verify_math_answer_if_possible(
    row: Dict[str, Any],
    response_text: str,
    math_verifier: MathVerifier,
    original_boxed: Optional[str] = None,
) -> Tuple[bool, str]:
    """Verify answer via frozen MathVerifier when `gold_answer` is available,
    falling back to symbolic equivalence against `original_boxed` / `expected_answer`.
    """
    gold = row.get("gold_answer")
    if isinstance(gold, dict) and "type" in gold:
        dom = str(row.get("domain") or "math_transcendental_sub_integral")
        fam = dom.replace("math_", "", 1) if dom.startswith("math_") else str(row.get("family") or "transcendental_sub_integral")
        pspec = ProblemSpec(
            problem_id=str(row.get("prompt_id") or row.get("rl_prompt_id") or "bf_math"),
            family=fam,
            template_hash=str(row.get("template_hash") or "bf_th"),
            prompt=str(row.get("prompt") or ""),
            gold_answer=dict(gold),
            node_gates=[],
            certificate={},
            provenance={},
        )
        vrec = math_verifier.verify(pspec, response_text, model_ckpt="rl_backflow", stop_reason="stop")
        return bool(vrec.is_outcome_correct), str(vrec.decision)

    boxed = extract_last_boxed(response_text)
    target = str(row.get("expected_answer") or original_boxed or "").strip()
    if boxed and target and answers_equivalent(boxed, target):
        return True, "EQUIV_BOXED"
    return False, "BOXED_MISMATCH_OR_MISSING"


def run_rl_backflow_pipeline(
    rollout_rows: Sequence[Dict[str, Any]],
    *,
    output_dir: Union[str, Path],
    rewriter: BaseRewriter,
    config: Optional[BackflowConfig] = None,
    blacklist_paths: Optional[Sequence[Tuple[str, Path]]] = None,
    consumed_hashes: Optional[Set[str]] = None,
    fresh_rl_hashes: Optional[Set[str]] = None,
    process_judge_fn: Optional[Callable[[str, str], Tuple[bool, str]]] = None,
    tokenizer_path: Union[str, Path] = DEFAULT_TOKENIZER_PATH,
    generation_tag: str = "gen1_to_gen2",
) -> Dict[str, Any]:
    """Execute the full RL Backflow + Dual-Track Rewriting + 4-Layer Anti-Contamination pipeline."""
    t0 = time.perf_counter()
    cfg = config or BackflowConfig()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tokenizer = Qwen3CpuTokenizer(tokenizer_path=tokenizer_path)
    math_verifier = MathVerifier(timeout_sec=2.0)
    judge_fn = process_judge_fn or _default_process_consistency_check

    guard = MultiLayerContaminationGuard(
        blacklist_paths=blacklist_paths,
        consumed_hashes=consumed_hashes,
        fresh_rl_hashes=fresh_rl_hashes,
        minhash_block_threshold=cfg.minhash_block_threshold,
        minhash_warn_threshold=cfg.minhash_warn_threshold,
    )

    stats: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    contamination_blocks: List[Dict[str, Any]] = []
    near_miss_warnings: List[Dict[str, Any]] = []

    # 1. Group rollouts by problem (`prompt_id` or `template_hash`)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(rollout_rows):
        pid = str(row.get("prompt_id") or row.get("rl_prompt_id") or row.get("problem_id") or f"p_{idx}")
        grouped[pid].append(row)

    stats["input_rollouts"] = len(rollout_rows)
    stats["input_unique_problems"] = len(grouped)

    track_a_records: List[CorpusRecord] = []
    track_b_records: List[CorpusRecord] = []
    newly_consumed_hashes: Set[str] = set()
    newly_consumed_prompt_ids: Set[str] = set()

    # 2. Process each problem group through Pre-Rewrite Gate -> 4-Stage Funnel -> Track A / B
    for seed_idx, (pid, group) in enumerate(sorted(grouped.items())):
        sample0 = group[0]
        prompt = str(sample0.get("prompt") or "").strip()
        th = str(sample0.get("template_hash") or "").strip()
        domain = str(sample0.get("domain") or "math_general")
        if not prompt:
            rejection_reasons["empty_prompt"] += len(group)
            continue

        # Layer 2: Generation-Split Gate (prevent circular RL leakage)
        gen_blocked, gen_reason = guard.check_generation_split(template_hash=th, prompt_id=pid)
        if gen_blocked:
            stats["generation_split_blocked_problems"] += 1
            rejection_reasons[f"gen_split:{gen_reason.split(':')[0]}"] += len(group)
            contamination_blocks.append({"prompt_id": pid, "template_hash": th, "reason": gen_reason})
            continue

        # Layer 1: Pre-Rewrite Contamination Gate (NEVER rewrite a holdout problem!)
        pre_blocked, pre_detail, _ = guard.inspect(
            doc_id=f"pre_{pid}",
            prompt=prompt,
            full_text=prompt,
            template_hash=th,
            branch="branch_backflow_clean",
            domain=domain,
            check_minhash=False,
            check_math_fp=True,
        )
        if pre_blocked:
            stats["pre_rewrite_contamination_blocked_problems"] += 1
            rejection_reasons[f"pre_decon:{(pre_detail or {}).get('reason', 'hit')}"] += len(group)
            contamination_blocks.append({"stage": "pre_rewrite", "prompt_id": pid, **(pre_detail or {})})
            continue

        # Compute group pass rate
        group_n = len(group)
        correct_rows = [r for r in group if bool(r.get("outcome_correct"))]
        pass_rate = float(sample0.get("group_pass_rate")) if sample0.get("group_pass_rate") is not None else (
            len(correct_rows) / float(max(group_n, 1))
        )

        # ---- Track A: High-signal RL trajectory polishing ----
        is_low_pass_risk = (0.0 < pass_rate < cfg.track_a_min_pass_rate)
        is_sweet_spot = (cfg.track_a_min_pass_rate <= pass_rate <= cfg.track_a_max_pass_rate)

        if pass_rate >= 1.0 - 1e-9:
            rejection_reasons["trivial_all_correct_group"] += len(group)
        elif is_sweet_spot or (is_low_pass_risk and cfg.include_low_pass_in_track_a):
            kept_shingles_for_pid: List[Set[int]] = []
            kept_for_pid = 0

            for r_i, row in enumerate(correct_rows):
                if kept_for_pid >= cfg.max_per_problem:
                    rejection_reasons["per_problem_cap_exceeded"] += 1
                    continue

                raw_resp = str(row.get("response_text") or row.get("response") or "").strip()
                stop_reason = str(row.get("stop_reason") or "stop").lower()
                if stop_reason != "stop":
                    rejection_reasons["non_stop_truncated"] += 1
                    continue
                if FORBIDDEN_TOOL_OR_SHELL_RE.search(raw_resp):
                    rejection_reasons["forbidden_tool_or_shell_fence"] += 1
                    continue
                if detect_ngram_infinite_loop(raw_resp) is not None:
                    rejection_reasons["ngram_infinite_loop"] += 1
                    continue

                resp_tok_len = len(tokenizer.tokenizer.encode(raw_resp, add_special_tokens=False).ids)
                if resp_tok_len < cfg.min_tokens or resp_tok_len > cfg.max_tokens:
                    rejection_reasons["response_length_out_of_bounds"] += 1
                    continue

                # Process consistency check
                p_ok, p_reason = judge_fn(prompt, raw_resp)
                if not p_ok:
                    rejection_reasons[f"process_judge:{p_reason}"] += 1
                    continue

                # Intra-problem diversity dedup (5-gram Jaccard < 0.70)
                resp_sh = extract_word_shingles(raw_resp, k=5)
                if any(exact_jaccard(resp_sh, prev_sh) >= cfg.intra_problem_max_jaccard for prev_sh in kept_shingles_for_pid):
                    rejection_reasons["intra_problem_near_duplicate"] += 1
                    continue

                orig_boxed = extract_last_boxed(raw_resp)

                # Polish trajectory (prompt strictly immutable)
                polished_resp = clean_polished_text(rewriter.polish_trajectory(prompt, raw_resp, domain))
                if not polished_resp or FORBIDDEN_TOOL_OR_SHELL_RE.search(polished_resp):
                    rejection_reasons["polish_shell_or_empty"] += 1
                    continue
                is_clean, res_viol = verify_deshelled_clean(polished_resp)
                if not is_clean:
                    rejection_reasons[f"polish_residual_shell:{res_viol[0]}"] += 1
                    continue

                # Re-verify polished trajectory!
                v_ok, v_tag = _verify_math_answer_if_possible(
                    row, polished_resp, math_verifier, original_boxed=orig_boxed
                )
                if not v_ok:
                    rejection_reasons[f"post_polish_verify_fail:{v_tag}"] += 1
                    continue

                full_text = f"Problem:\n{prompt}\n\nSolution:\n{polished_resp}"
                doc_id = f"bfA_{pid}_{r_i:02d}"

                # Layer 3: Post-Rewrite Contamination Gate
                post_blocked, post_detail, warn = guard.inspect(
                    doc_id=doc_id,
                    prompt=prompt,
                    full_text=full_text,
                    template_hash=th,
                    branch="branch_backflow_clean",
                    domain=domain,
                    check_minhash=True,
                    check_math_fp=True,
                )
                if post_blocked:
                    stats["post_rewrite_contamination_blocked"] += 1
                    rejection_reasons[f"post_decon:{(post_detail or {}).get('reason', 'hit')}"] += 1
                    contamination_blocks.append({"stage": "post_rewrite_track_a", **(post_detail or {})})
                    continue
                if warn:
                    near_miss_warnings.append(warn)

                tok_len = len(tokenizer.tokenizer.encode(full_text, add_special_tokens=False).ids) + 1
                rec = CorpusRecord(
                    doc_id=doc_id,
                    source=f"rl_backflow_track_a_{generation_tag}",
                    domain=domain,
                    branch="branch_backflow_clean",
                    difficulty=round(1.0 - pass_rate, 4),
                    template_hash=th or compute_normalized_sha256(prompt)[:16],
                    sha256=compute_normalized_sha256(full_text),
                    token_len=tok_len,
                    text=full_text,
                    step_origin="model_initiated",
                    meta={
                        "prompt": prompt,
                        "parent_prompt_id": pid,
                        "group_pass_rate": round(pass_rate, 4),
                        "group_size": group_n,
                        "risk_tier": "low_pass_high_risk" if is_low_pass_risk else "sweet_spot",
                        "track": "track_a_polish",
                        "generation_tag": generation_tag,
                        "near_miss_warning": warn is not None,
                    },
                )
                track_a_records.append(rec)
                kept_shingles_for_pid.append(resp_sh)
                kept_for_pid += 1
                stats["track_a_accepted"] += 1
                if th:
                    newly_consumed_hashes.add(th)
                newly_consumed_prompt_ids.add(pid)
        elif is_low_pass_risk:
            rejection_reasons["low_pass_high_risk_held_out_of_track_a"] += len(correct_rows)

        # ---- Track B: Hard RL seed problem mutation + executable SymPy verification ----
        if pass_rate <= cfg.track_b_max_pass_rate:
            for m_idx in range(cfg.max_track_b_mutations_per_seed):
                mut = rewriter.mutate_problem(prompt, domain, seed_idx * 10 + m_idx)
                if mut is None:
                    rejection_reasons["track_b_mutation_parse_fail"] += 1
                    continue

                clean_sol = clean_polished_text(mut.new_solution)
                if not clean_sol or FORBIDDEN_TOOL_OR_SHELL_RE.search(clean_sol):
                    rejection_reasons["track_b_shell_or_empty"] += 1
                    continue
                boxed = extract_last_boxed(clean_sol)
                if not boxed:
                    rejection_reasons["track_b_missing_boxed"] += 1
                    continue

                # Hard executable SymPy verification gate!
                exec_ok, exec_reason, verified_ans = execute_sympy_verification_script(
                    mut.verify_code,
                    boxed,
                    timeout_sec=cfg.sympy_timeout_sec,
                )
                if not exec_ok:
                    stats["track_b_sympy_rejected"] += 1
                    rejection_reasons[f"track_b_sympy:{exec_reason.split('(')[0]}"] += 1
                    continue

                # Reject trivial copy of seed prompt (must not be near-identical to seed)
                seed_sh = extract_word_shingles(extract_core_problem_body(prompt), k=5)
                mut_sh = extract_word_shingles(extract_core_problem_body(mut.new_prompt), k=5)
                seed_sim = exact_jaccard(seed_sh, mut_sh)
                if seed_sim >= 0.75:
                    rejection_reasons["track_b_too_close_to_seed"] += 1
                    continue

                new_th = hashlib.sha256(mut.new_prompt.strip().encode("utf-8")).hexdigest()[:16]
                full_text = f"Problem:\n{mut.new_prompt.strip()}\n\nSolution:\n{clean_sol}"
                doc_id = f"bfB_{pid}_m{m_idx:02d}_{new_th[:8]}"

                # Layer 3: Post-Rewrite Contamination Gate (13-gram + MinHash>=0.65 + Math FP)
                post_blocked, post_detail, warn = guard.inspect(
                    doc_id=doc_id,
                    prompt=mut.new_prompt,
                    full_text=full_text,
                    template_hash=new_th,
                    branch="branch_rewrite_verified",
                    domain=domain,
                    check_minhash=True,
                    check_math_fp=True,
                )
                if post_blocked:
                    stats["post_rewrite_contamination_blocked"] += 1
                    rejection_reasons[f"post_decon:{(post_detail or {}).get('reason', 'hit')}"] += 1
                    contamination_blocks.append({"stage": "post_rewrite_track_b", **(post_detail or {})})
                    continue
                if warn:
                    near_miss_warnings.append(warn)

                tok_len = len(tokenizer.tokenizer.encode(full_text, add_special_tokens=False).ids) + 1
                rec = CorpusRecord(
                    doc_id=doc_id,
                    source=f"rl_backflow_track_b_{generation_tag}",
                    domain=domain,
                    branch="branch_rewrite_verified",
                    difficulty=round(min(0.95, 1.0 - pass_rate + 0.05), 4),
                    template_hash=new_th,
                    sha256=compute_normalized_sha256(full_text),
                    token_len=tok_len,
                    text=full_text,
                    step_origin="model_initiated",
                    meta={
                        "prompt": mut.new_prompt.strip(),
                        "parent_prompt_id": pid,
                        "parent_template_hash": th,
                        "parent_pass_rate": round(pass_rate, 4),
                        "mutation_type": mut.mutation_type,
                        "seed_jaccard": round(seed_sim, 4),
                        "sympy_verified_answer": verified_ans,
                        "track": "track_b_rewrite",
                        "generation_tag": generation_tag,
                        "near_miss_warning": warn is not None,
                    },
                )
                track_b_records.append(rec)
                stats["track_b_accepted"] += 1
                if th:
                    newly_consumed_hashes.add(th)
                newly_consumed_hashes.add(new_th)
                newly_consumed_prompt_ids.add(pid)

    # 3. Write branch JSONLs, updated consumed_by_midtrain_hashes.json, and manifest
    track_a_path = write_corpus_jsonl(
        track_a_records, out_root / "branch_backflow_clean" / "clean_pool.jsonl"
    )
    track_b_path = write_corpus_jsonl(
        track_b_records, out_root / "branch_rewrite_verified" / "clean_pool.jsonl"
    )

    all_consumed_hashes = sorted(set(consumed_hashes or set()) | newly_consumed_hashes | newly_consumed_prompt_ids)
    consumed_path = out_root / "consumed_by_midtrain_hashes.json"
    consumed_payload = {
        "generation_tag": generation_tag,
        "total_consumed_entries": len(all_consumed_hashes),
        "newly_consumed_template_hashes": sorted(newly_consumed_hashes),
        "newly_consumed_prompt_ids": sorted(newly_consumed_prompt_ids),
        "all_consumed_blacklist": all_consumed_hashes,
    }
    consumed_path.write_text(json.dumps(consumed_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "pipeline": "rl_backflow_v1",
        "generation_tag": generation_tag,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "config": {
            "track_a_pass_rate_range": [cfg.track_a_min_pass_rate, cfg.track_a_max_pass_rate],
            "include_low_pass_in_track_a": cfg.include_low_pass_in_track_a,
            "track_b_max_pass_rate": cfg.track_b_max_pass_rate,
            "token_range": [cfg.min_tokens, cfg.max_tokens],
            "max_per_problem": cfg.max_per_problem,
            "intra_problem_max_jaccard": cfg.intra_problem_max_jaccard,
            "minhash_block_threshold": cfg.minhash_block_threshold,
            "minhash_warn_threshold": cfg.minhash_warn_threshold,
        },
        "stats": dict(stats),
        "track_a_tokens": sum(r.token_len for r in track_a_records),
        "track_b_tokens": sum(r.token_len for r in track_b_records),
        "rejection_reasons": dict(rejection_reasons),
        "contamination_blocked_count": len(contamination_blocks),
        "near_miss_warning_count": len(near_miss_warnings),
        "contamination_blocks": contamination_blocks[:50],
        "near_miss_warnings": near_miss_warnings[:50],
        "outputs": {
            "branch_backflow_clean": str(track_a_path),
            "branch_rewrite_verified": str(track_b_path),
            "consumed_by_midtrain_hashes": str(consumed_path),
        },
    }
    manifest_path = out_root / "backflow_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RL Trajectory Backflow & Dual-Track Verified Rewriter.")
    parser.add_argument("--rollouts", type=Path, required=True, help="Input RL rollouts JSONL.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory for clean backflow pools.")
    parser.add_argument("--mock", action="store_true", help="Use deterministic pure-CPU MockRewriter.")
    parser.add_argument("--api_base", type=str, default="", help="OpenAI-compatible teacher API base URL.")
    parser.add_argument("--model_name", type=str, default="Qwen3-32B", help="Teacher model name for rewriting.")
    parser.add_argument("--api_key", type=str, default="EMPTY")
    parser.add_argument("--consumed_hashes", type=Path, default=None, help="Existing consumed_by_midtrain_hashes.json.")
    parser.add_argument("--fresh_rl_pool", type=Path, default=None, help="Pool_RL_Fresh JSONL to keep strictly disjoint.")
    parser.add_argument("--extra_blacklist", type=Path, action="append", default=[], help="Extra benchmark JSONL/JSON blacklists.")
    parser.add_argument("--generation_tag", type=str, default="gen1_to_gen2")
    args = parser.parse_args(argv)

    rollout_rows = _load_jsonl(args.rollouts)
    consumed: Set[str] = set()
    if args.consumed_hashes and args.consumed_hashes.exists():
        obj = json.loads(args.consumed_hashes.read_text(encoding="utf-8"))
        consumed.update(obj.get("all_consumed_blacklist", []))

    fresh_hashes: Set[str] = set()
    if args.fresh_rl_pool and args.fresh_rl_pool.exists():
        for row in _load_jsonl(args.fresh_rl_pool):
            for k in ("template_hash", "prompt_id", "rl_prompt_id", "problem_id"):
                if row.get(k):
                    fresh_hashes.add(str(row[k]))

    blacklists: List[Tuple[str, Path]] = [
        ("math_holdout_241", MATH_HOLDOUT_241_PATH),
        ("rc_holdout_500", RC_HOLDOUT_500_PATH),
    ]
    for p in args.extra_blacklist:
        blacklists.append((p.stem, p))

    if args.mock:
        rewriter: BaseRewriter = MockRewriter()
    else:
        if not args.api_base:
            raise ValueError("Provide --api_base for live rewriting or pass --mock for CPU dry-run.")
        rewriter = OpenAICompatibleRewriter(
            api_base=args.api_base, model_name=args.model_name, api_key=args.api_key
        )

    manifest = run_rl_backflow_pipeline(
        rollout_rows,
        output_dir=args.output_dir,
        rewriter=rewriter,
        blacklist_paths=blacklists,
        consumed_hashes=consumed,
        fresh_rl_hashes=fresh_hashes,
        generation_tag=args.generation_tag,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
