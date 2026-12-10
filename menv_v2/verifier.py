"""4-Layer Deterministic MathVerifier (verifier_v1.0) for MENV-v2.

Layers:
  1. Two-level fault-tolerant answer extraction (strict -> fallback_warn -> fail; truncated first).
  2. Symbolic outcome equivalence with 2s cross-platform timeout + 5-point numerical fallback (<1e-6),
     and 6-level grading (EQUIV / PARTIAL / EXTRA / EMPTY / WRONG / FORMAT_FAIL / TRUNCATED).
  3. Node Gates process verification with anti-false-rejection (NOT_FOUND instead of FAIL for
     valid alternative solution paths).
  4. Anti-all-reject audit (`audit_anti_all_reject`) with FP/FN JSONL export.
"""

from __future__ import annotations

import concurrent.futures
import math
import random
import re
import signal
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from .schemas import (
    VERIFIER_VERSION,
    Decision,
    GateStatus,
    OutcomeGrade,
    ParseMode,
    ProblemSpec,
    VerificationRecord,
    write_jsonl,
)

try:
    from latex2sympy2 import latex2sympy as _latex2sympy_fn  # type: ignore
except Exception:
    _latex2sympy_fn = None


TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

DEFAULT_TIMEOUT_SEC = 2.0
NUMERIC_TOL = 1e-6
NUMERIC_POINTS = 5


class SymPyTimeoutError(TimeoutError):
    """Raised when a SymPy symbolic operation exceeds its timeout budget."""


def run_with_timeout(
    fn: Callable[[], Any],
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> Any:
    """Execute `fn` with a wall-clock timeout.

    Uses `SIGALRM` (`setitimer`) on Linux main thread; uses a non-blocking
    daemon worker thread with `future.result(timeout=...)` on Windows or non-main threads.
    """
    use_sigalrm = (
        hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )

    if use_sigalrm:
        def _handler(signum: int, frame: Any) -> None:
            raise SymPyTimeoutError(f"SymPy operation exceeded {timeout_sec}s timeout (SIGALRM)")

        prev_handler = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, timeout_sec)
        try:
            return fn()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_sec)
    except concurrent.futures.TimeoutError as exc:
        raise SymPyTimeoutError(
            f"SymPy operation exceeded {timeout_sec}s timeout (thread guard)"
        ) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------
# Lightweight LaTeX -> SymPy Parser
# ---------------------------------------------------------------------------

def _read_brace_group(text: str, pos: int) -> Tuple[str, int]:
    """Read a balanced `{...}` group starting at `pos` (where `text[pos] == '{'`)."""
    if pos >= len(text) or text[pos] != "{":
        raise ValueError(f"Expected '{{' at position {pos} in {text!r}")
    depth = 0
    start = pos + 1
    i = pos
    while i < len(text):
        ch = text[i]
        if ch == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or text[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    raise ValueError(f"Unbalanced braces in {text!r}")


def _replace_frac(text: str) -> str:
    """Replace `\\frac{a}{b}`, `\\dfrac{a}{b}`, `\\tfrac{a}{b}` with `((a)/(b))`."""
    pattern = re.compile(r"\\(?:d|t)?frac\s*")
    while True:
        m = pattern.search(text)
        if not m:
            break
        idx = m.end()
        if idx < len(text) and text[idx] == "{":
            num, idx = _read_brace_group(text, idx)
        elif idx < len(text):
            num, idx = text[idx], idx + 1
        else:
            break
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx < len(text) and text[idx] == "{":
            den, idx = _read_brace_group(text, idx)
        elif idx < len(text):
            den, idx = text[idx], idx + 1
        else:
            break
        replacement = f"(({num})/({den}))"
        text = text[: m.start()] + replacement + text[idx:]
    return text


def _replace_sqrt(text: str) -> str:
    """Replace `\\sqrt[n]{a}` and `\\sqrt{a}` with SymPy syntax."""
    pattern = re.compile(r"\\sqrt\s*")
    while True:
        m = pattern.search(text)
        if not m:
            break
        idx = m.end()
        root_deg: Optional[str] = None
        if idx < len(text) and text[idx] == "[":
            end_b = text.find("]", idx + 1)
            if end_b != -1:
                root_deg = text[idx + 1 : end_b].strip()
                idx = end_b + 1
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx < len(text) and text[idx] == "{":
            arg, idx = _read_brace_group(text, idx)
        elif idx < len(text):
            arg, idx = text[idx], idx + 1
        else:
            break
        if root_deg:
            replacement = f"(({arg})**(1/({root_deg})))"
        else:
            replacement = f"sqrt({arg})"
        text = text[: m.start()] + replacement + text[idx:]
    return text


def _replace_trig_powers(text: str) -> str:
    """Convert `\\sin^{5}(arg)` or `\\sin^5(arg)` to `(sin(arg))**(5)`."""
    func_pat = re.compile(
        r"\\(sin|cos|tan|cot|sec|csc|ln|log)\s*\^\s*(\{[^}]+\}|\d+)"
    )
    while True:
        m = func_pat.search(text)
        if not m:
            break
        fn = m.group(1)
        exp_raw = m.group(2).strip("{}")
        idx = m.end()
        while idx < len(text) and text[idx].isspace():
            idx += 1
        # Read argument: either `(...)` or `{...}` or single token
        if idx < len(text) and text[idx] == "(":
            depth = 0
            start = idx + 1
            j = idx
            while j < len(text):
                if text[j] == "(":
                    depth += 1
                elif text[j] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            arg = text[start:j]
            end_idx = j + 1
        elif idx < len(text) and text[idx] == "{":
            arg, end_idx = _read_brace_group(text, idx)
        else:
            tok_m = re.match(r"([a-zA-Z0-9_]+)", text[idx:])
            if not tok_m:
                break
            arg = tok_m.group(1)
            end_idx = idx + tok_m.end()
        replacement = f"({fn}({arg}))**({exp_raw})"
        text = text[: m.start()] + replacement + text[end_idx:]
    return text


def _replace_exp_e(text: str) -> str:
    """Convert `e^{...}` and `e^x` to `exp(...)`."""
    # e^{...}
    pat = re.compile(r"(?<![A-Za-z0-9_])e\s*\^\s*")
    while True:
        m = pat.search(text)
        if not m:
            break
        idx = m.end()
        if idx < len(text) and text[idx] == "{":
            arg, end_idx = _read_brace_group(text, idx)
        elif idx < len(text) and text[idx] == "(":
            depth = 0
            start = idx + 1
            j = idx
            while j < len(text):
                if text[j] == "(":
                    depth += 1
                elif text[j] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            arg = text[start:j]
            end_idx = j + 1
        else:
            tok_m = re.match(r"(-?[a-zA-Z0-9_]+)", text[idx:])
            if not tok_m:
                break
            arg = tok_m.group(1)
            end_idx = idx + tok_m.end()
        text = text[: m.start()] + f"exp({arg})" + text[end_idx:]
    return text


def _replace_abs_bars(text: str) -> str:
    """Convert simple `|expr|` pairs into `Abs(expr)`."""
    while "|" in text:
        new_text = re.sub(r"\|([^|]+)\|", r"Abs(\1)", text)
        if new_text == text:
            break
        text = new_text
    return text


def latex_to_sympy_str(raw: str) -> str:
    """Clean lightweight LaTeX math into a SymPy-parseable expression string."""
    s = raw.strip()
    # Strip outer math delimiters
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"^\$|\$$", "", s).strip()
    s = re.sub(r"^\\\[|\\\]$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    s = s.rstrip(".,;")

    # Remove formatting commands
    s = re.sub(r"\\(?:displaystyle|textstyle|left|right|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\\(?:,|;|:|!|quad|qquad|\s)", " ", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^}]*)\}", r"\1", s)

    # Replace \frac and \sqrt (brace-aware, may be nested)
    s = _replace_frac(s)
    s = _replace_sqrt(s)

    # Replace trig/log powers before stripping backslashes
    s = _replace_trig_powers(s)

    # Replace e^{...}
    s = _replace_exp_e(s)

    # Standard LaTeX operators and functions
    replacements = [
        (r"\\cdot", "*"),
        (r"\\times", "*"),
        (r"\\div", "/"),
        (r"\\pi\b", "pi"),
        (r"\\sin\b", "sin"),
        (r"\\cos\b", "cos"),
        (r"\\tan\b", "tan"),
        (r"\\cot\b", "cot"),
        (r"\\sec\b", "sec"),
        (r"\\csc\b", "csc"),
        (r"\\arcsin\b", "asin"),
        (r"\\arccos\b", "acos"),
        (r"\\arctan\b", "atan"),
        (r"\\exp\b", "exp"),
        (r"\\ln\b", "log"),
        (r"\\log\b", "log"),
        (r"\\abs\b", "Abs"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)

    # Handle |...|
    s = _replace_abs_bars(s)

    # Convert remaining LaTeX grouping braces to parentheses
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")

    # Normalize unicode minus
    s = s.replace("−", "-").replace("–", "-")

    # Ensure function application has explicit parens for common patterns like `sin x`
    s = re.sub(r"\b(sin|cos|tan|exp|log|sqrt)\s+([a-zA-Z0-9_]+)", r"\1(\2)", s)

    return s.strip()


def _build_local_dict(var_names: Sequence[str] = ("x", "u", "t", "w")) -> Dict[str, Any]:
    local_dict: Dict[str, Any] = {
        "pi": sp.pi,
        "E": sp.E,
        "e": sp.E,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "cot": sp.cot,
        "sec": sp.sec,
        "csc": sp.csc,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "exp": sp.exp,
        "ln": sp.log,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "Abs": sp.Abs,
        "C": sp.Symbol("C", real=True),
        "c": sp.Symbol("c", real=True),
    }
    for v in var_names:
        local_dict[v] = sp.Symbol(v, real=True)
    return local_dict


def parse_math_expr(
    raw: str,
    var_names: Sequence[str] = ("x", "u", "t", "w"),
) -> Tuple[Optional[sp.Expr], Optional[str]]:
    """Parse a raw LaTeX or plain math string into a SymPy expression.

    Returns `(expr, error_message)`. Tries `latex2sympy2` if available, with
    fallback to our deterministic cleaner + `sympy.parse_expr`.
    """
    if not raw or not raw.strip():
        return None, "empty_expression"

    local_dict = _build_local_dict(var_names)

    # First try our deterministic cleaner + parse_expr (fast & consistent symbols)
    cleaned = ""
    try:
        cleaned = latex_to_sympy_str(raw)
        if not cleaned:
            return None, "empty_after_cleaning"
        expr = parse_expr(cleaned, local_dict=local_dict, transformations=TRANSFORMS)
        if isinstance(expr, sp.Expr):
            return expr, None
    except Exception as primary_exc:
        primary_err = f"{type(primary_exc).__name__}: {primary_exc}"
    else:
        primary_err = f"parsed_non_expr: {type(expr).__name__}"

    # Optional latex2sympy2 fallback if installed
    if _latex2sympy_fn is not None:
        try:
            expr2 = _latex2sympy_fn(raw)
            if isinstance(expr2, sp.Expr):
                # Re-bind symbols to real symbols matching local_dict
                subs_map = {
                    s: local_dict[s.name]
                    for s in expr2.free_symbols
                    if s.name in local_dict
                }
                return expr2.subs(subs_map), None
        except Exception as exc2:
            return None, f"primary={primary_err}; latex2sympy2={type(exc2).__name__}: {exc2}"

    return None, f"parse_failed(cleaned={cleaned!r}): {primary_err}"


# ---------------------------------------------------------------------------
# Symbolic + 5-Point Numerical Equivalence Engine
# ---------------------------------------------------------------------------

def _numeric_is_zero_5pt(
    expr: sp.Expr,
    var_name: str = "x",
    domain: Optional[Sequence[float]] = None,
    tol: float = NUMERIC_TOL,
    seed: int = 1337,
) -> Tuple[bool, Dict[str, Any]]:
    """5-point deterministic random numerical substitution check (`|val| < tol`)."""
    rng = random.Random(seed)
    low, high = (-4.5, 4.5) if not domain or len(domain) != 2 else (float(domain[0]), float(domain[1]))
    free_syms = sorted(expr.free_symbols, key=lambda s: s.name)

    if not free_syms:
        try:
            val = complex(expr.evalf())
            ok = math.isfinite(val.real) and math.isfinite(val.imag) and abs(val) < tol
            return ok, {"method": "numerical_constant", "abs_err": abs(val), "tol": tol}
        except Exception as exc:
            return False, {"method": "numerical_constant", "error": str(exc)}

    tested: List[Dict[str, Any]] = []
    max_err = 0.0
    attempts = 0
    while len(tested) < NUMERIC_POINTS and attempts < 60:
        attempts += 1
        subs_map: Dict[sp.Symbol, float] = {}
        for sym in free_syms:
            if sym.name == var_name:
                val_x = rng.uniform(low, high)
            else:
                val_x = rng.uniform(0.5, 3.5)
            subs_map[sym] = val_x
        try:
            eval_val = expr.subs(subs_map).evalf()
            cval = complex(eval_val)
            if not (math.isfinite(cval.real) and math.isfinite(cval.imag)):
                continue
            err = abs(cval)
            max_err = max(max_err, err)
            tested.append({"subs": {k.name: round(v, 5) for k, v in subs_map.items()}, "abs_err": err})
        except Exception:
            continue

    if len(tested) < NUMERIC_POINTS:
        return False, {
            "method": "numerical_5pt",
            "error": f"only_{len(tested)}_valid_points",
            "tested": tested,
        }
    return (max_err < tol), {
        "method": "numerical_5pt",
        "points": len(tested),
        "max_abs_err": max_err,
        "tol": tol,
    }


def is_expr_zero(
    expr: sp.Expr,
    var_name: str = "x",
    domain: Optional[Sequence[float]] = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> Tuple[bool, Dict[str, Any]]:
    """Check whether `expr == 0` symbolically with 2s timeout + 5-pt numerical fallback."""
    def _symbolic_check() -> bool:
        if expr == 0:
            return True
        # Fast expand check first
        diff_exp = sp.expand(expr)
        if diff_exp == 0:
            return True
        simp = sp.simplify(diff_exp)
        if simp == 0:
            return True
        if simp.has(sp.sin, sp.cos, sp.tan):
            if sp.trigsimp(simp) == 0:
                return True
        return False

    try:
        is_zero = run_with_timeout(_symbolic_check, timeout_sec=timeout_sec)
        if is_zero:
            return True, {"method": "sympy_symbolic"}
        # If domain is given and expression contains Abs/sqrt/trig, also check if
        # symbolically equal under the domain assumption via 5-pt numerical check?
        # No: only fall back on timeout or symbolic error (avoid false positive on unsimplified Abs).
        return False, {"method": "sympy_symbolic", "simplified_nonzero": True}
    except SymPyTimeoutError as exc:
        ok, num_info = _numeric_is_zero_5pt(expr, var_name=var_name, domain=domain)
        num_info["fallback_reason"] = str(exc)
        return ok, num_info
    except Exception as exc:
        ok, num_info = _numeric_is_zero_5pt(expr, var_name=var_name, domain=domain)
        num_info["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        return ok, num_info


# ---------------------------------------------------------------------------
# Layer 1: Two-Level Fault-Tolerant Extraction
# ---------------------------------------------------------------------------

def extract_all_boxed(text: str) -> List[str]:
    """Extract all `\\boxed{...}` contents supporting arbitrary nested braces."""
    results: List[str] = []
    marker = r"\boxed{"
    idx = 0
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        brace_start = pos + len(r"\boxed")
        try:
            content, end_pos = _read_brace_group(text, brace_start)
            results.append(content.strip())
            idx = end_pos
        except ValueError:
            idx = pos + len(marker)
    return results


def _is_placeholder_answer(answer: str) -> bool:
    """Recognize a final-answer slot that contains no mathematical answer."""
    cleaned = answer.strip().strip("$ ()[]{}.,;:!?").strip().lower()
    return cleaned in {"", "...", "\\dots", "\\cdots", "answer"}


def extract_answer_layer1(
    raw_output: str,
    stop_reason: str = "stop",
) -> Tuple[str, Optional[str], Optional[Dict[str, Any]]]:
    """Layer 1: Extract final answer with truncation guard and 2-level fallback.

    Returns `(parse_mode, extracted_ans, detail)`.
    """
    if stop_reason == "length":
        return (
            ParseMode.TRUNCATED.value,
            None,
            {"reason": "stop_reason_is_length", "stop_reason": stop_reason},
        )

    if not raw_output or not raw_output.strip():
        return (
            ParseMode.FAIL.value,
            None,
            {"reason": "empty_model_output"},
        )

    # Strict level 1a: nested-brace \boxed{...}
    boxed = extract_all_boxed(raw_output)
    if boxed:
        ans = boxed[-1].strip()
        if _is_placeholder_answer(ans):
            return ParseMode.FAIL.value, None, {"reason": "placeholder_final_answer", "extracted_ans": ans}
        if ans:
            return ParseMode.STRICT.value, ans, None

    # Strict level 1b: explicit `Final Answer:` / `最终答案:`
    final_pat = re.compile(
        r"(?:Final\s+Answer|最终答案)\s*[:：]\s*(.+)",
        re.IGNORECASE,
    )
    matches = list(final_pat.finditer(raw_output))
    if matches:
        ans = matches[-1].group(1).strip()
        ans = re.sub(r"^\$\$|\$\$$", "", ans).strip()
        ans = re.sub(r"^\$|\$$", "", ans).strip()
        ans = ans.rstrip(".,;")
        if _is_placeholder_answer(ans):
            return ParseMode.FAIL.value, None, {"reason": "placeholder_final_answer", "extracted_ans": ans}
        if ans:
            return ParseMode.STRICT.value, ans, None

    # Fallback level 2: last non-empty math-like line -> `fallback_warn`
    lines = [ln.strip() for ln in raw_output.splitlines() if ln.strip()]
    math_like_re = re.compile(
        r"(?:[0-9]|\\frac|\\sqrt|\\sin|\\cos|\\exp|\\emptyset|\\varnothing|\b[xXuU]\b|\{.*\})"
    )
    prefix_strip_re = re.compile(
        r"^(?:The\s+(?:final\s+)?(?:answer|result|solution(?:\s+set)?)\s+is|Solution(?:\s+set)?(?:\s+is)?|Therefore|Thus|Hence|Answer|So|所以|因此|答案(?:为|是)?)\b\s*[:,：]?\s*",
        re.IGNORECASE,
    )
    for line in reversed(lines):
        cand = prefix_strip_re.sub("", line).strip()
        # If line contains prose wrapped around inline `$...$` or `\( ... \)`, extract the last math span
        inline_spans = re.findall(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", cand)
        if inline_spans:
            last_span = next((g for g in reversed(inline_spans[-1]) if g), "").strip()
            if last_span and math_like_re.search(last_span):
                cand = last_span
        cand = re.sub(r"^\$\$|\$\$$", "", cand).strip()
        cand = re.sub(r"^\$|\$$", "", cand).strip()
        cand = cand.rstrip(".,;")
        if _is_placeholder_answer(cand):
            continue
        if cand and math_like_re.search(cand):
            return (
                ParseMode.FALLBACK_WARN.value,
                cand,
                {"warning": "missing_boxed_or_final_answer_used_last_math_line"},
            )

    return (
        ParseMode.FAIL.value,
        None,
        {"reason": "no_math_expression_found_in_output"},
    )


# ---------------------------------------------------------------------------
# Layer 2: Outcome Equivalence & 6-Level Grading
# ---------------------------------------------------------------------------

def _parse_solution_set(
    raw: str,
    var_name: str = "x",
) -> Tuple[Optional[List[sp.Expr]], Optional[str]]:
    """Parse a predicted solution set string into a list of SymPy expressions."""
    s = raw.strip()
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"^\$|\$$", "", s).strip()
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b", "", s).strip()
    s = s.rstrip(".,;")

    # Empty set markers
    empty_re = re.compile(
        r"^(?:\\emptyset|\\varnothing|∅|\{\s*\}|\\\{\s*\\\}|empty(?:\s+set)?|no\s+(?:real\s+)?solutions?|none|无解)$",
        re.IGNORECASE,
    )
    if empty_re.match(s):
        return [], None

    # Strip outer set braces `{...}` or `\{...\}`
    if s.startswith(r"\{") and s.endswith(r"\}"):
        s = s[2:-2].strip()
    elif s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()
    if not s:
        return [], None

    # Remove `x \in` prefix if present
    s = re.sub(rf"^{re.escape(var_name)}\s*(?:\\in|∈)\s*", "", s).strip()
    if s.startswith(r"\{") and s.endswith(r"\}"):
        s = s[2:-2].strip()
    elif s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()

    # Split multiple roots
    s_norm = re.sub(r"\\text\{\s*(?:or|and|,)\s*\}", ",", s, flags=re.IGNORECASE)
    s_norm = re.sub(r"\s+(?:or|and|或|和)\s+", ",", s_norm, flags=re.IGNORECASE)
    s_norm = s_norm.replace(";", ",").replace("、", ",").replace(r"\cup", ",").replace("∪", ",")

    parts = [p.strip() for p in s_norm.split(",") if p.strip()]
    if not parts:
        return None, "empty_parts_in_solution_set"

    roots: List[sp.Expr] = []
    errors: List[str] = []
    assign_re = re.compile(rf"^{re.escape(var_name)}(?:_\d+|\d+)?\s*=\s*")
    for part in parts:
        cleaned_part = assign_re.sub("", part).strip()
        expr, err = parse_math_expr(cleaned_part, var_names=(var_name,))
        if expr is None:
            errors.append(f"root={part!r}: {err}")
        else:
            roots.append(expr)

    if errors:
        return None, "; ".join(errors)
    return roots, None


def _dedup_exprs(
    exprs: List[sp.Expr],
    var_name: str,
    timeout_sec: float,
) -> List[sp.Expr]:
    unique: List[sp.Expr] = []
    for e in exprs:
        found = False
        for u in unique:
            eq, _ = is_expr_zero(e - u, var_name=var_name, timeout_sec=timeout_sec)
            if eq:
                found = True
                break
        if not found:
            unique.append(e)
    return unique


def grade_outcome_layer2(
    extracted_ans: str,
    gold_answer: Dict[str, Any],
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> Tuple[str, bool, Dict[str, Any]]:
    """Layer 2: Grade extracted answer against gold_answer using SymPy."""
    ans_type = gold_answer["type"]
    var_name = gold_answer.get("var", "x")
    var_sym = sp.Symbol(var_name, real=True)
    domain = (gold_answer.get("assumptions") or {}).get("domain")

    if ans_type == "integral":
        # Strip trailing/leading `= ` if model wrote `\int ... = F(x) + C`
        cand = extracted_ans
        if "=" in cand:
            cand = cand.split("=")[-1].strip()
        pred_expr, err = parse_math_expr(cand, var_names=(var_name,))
        if pred_expr is None:
            return (
                OutcomeGrade.FORMAT_FAIL.value,
                False,
                {"stage": "layer2_integral_parse", "error": err},
            )
        integrand_expr, ierr = parse_math_expr(gold_answer["integrand"], var_names=(var_name,))
        if integrand_expr is None:
            raise ValueError(f"Invalid gold integrand: {ierr}")

        diff_expr = sp.diff(pred_expr, var_sym) - integrand_expr
        ok, check_info = is_expr_zero(
            diff_expr, var_name=var_name, domain=domain, timeout_sec=timeout_sec
        )
        if ok:
            return OutcomeGrade.EQUIV.value, True, check_info
        return (
            OutcomeGrade.WRONG.value,
            False,
            {**check_info, "pred_parsed": str(pred_expr), "diff": str(diff_expr)},
        )

    if ans_type == "set":
        pred_roots, err = _parse_solution_set(extracted_ans, var_name=var_name)
        if pred_roots is None:
            return (
                OutcomeGrade.FORMAT_FAIL.value,
                False,
                {"stage": "layer2_set_parse", "error": err},
            )
        gold_roots: List[sp.Expr] = []
        for g_str in gold_answer["exprs"]:
            g_expr, gerr = parse_math_expr(g_str, var_names=(var_name,))
            if g_expr is None:
                raise ValueError(f"Invalid gold root {g_str!r}: {gerr}")
            gold_roots.append(g_expr)

        pred_unique = _dedup_exprs(pred_roots, var_name=var_name, timeout_sec=timeout_sec)
        gold_unique = _dedup_exprs(gold_roots, var_name=var_name, timeout_sec=timeout_sec)

        if len(pred_unique) == 0 and len(gold_unique) > 0:
            return (
                OutcomeGrade.EMPTY.value,
                False,
                {"pred_set": [], "gold_set": [str(g) for g in gold_unique]},
            )

        matched_gold_indices: set[int] = set()
        extra_preds: List[str] = []
        for p in pred_unique:
            matched = False
            for gi, g in enumerate(gold_unique):
                eq, _ = is_expr_zero(p - g, var_name=var_name, timeout_sec=timeout_sec)
                if eq:
                    matched_gold_indices.add(gi)
                    matched = True
                    break
            if not matched:
                extra_preds.append(str(p))

        detail = {
            "pred_set": [str(p) for p in pred_unique],
            "gold_set": [str(g) for g in gold_unique],
            "matched_count": len(matched_gold_indices),
            "extra_preds": extra_preds,
        }

        all_gold_matched = len(matched_gold_indices) == len(gold_unique)
        no_extra = len(extra_preds) == 0

        if all_gold_matched and no_extra:
            return OutcomeGrade.EQUIV.value, True, detail
        if not all_gold_matched and no_extra and len(matched_gold_indices) > 0:
            return OutcomeGrade.PARTIAL.value, False, detail
        if all_gold_matched and not no_extra:
            return OutcomeGrade.EXTRA.value, False, detail
        return OutcomeGrade.WRONG.value, False, detail

    if ans_type == "expr":
        cand = extracted_ans
        if "=" in cand:
            cand = cand.split("=")[-1].strip()
        pred_expr, err = parse_math_expr(cand, var_names=(var_name,))
        if pred_expr is None:
            return (
                OutcomeGrade.FORMAT_FAIL.value,
                False,
                {"stage": "layer2_expr_parse", "error": err},
            )
        gold_expr, gerr = parse_math_expr(gold_answer["exprs"][0], var_names=(var_name,))
        if gold_expr is None:
            raise ValueError(f"Invalid gold expr: {gerr}")

        ok, check_info = is_expr_zero(
            pred_expr - gold_expr, var_name=var_name, domain=domain, timeout_sec=timeout_sec
        )
        if ok:
            return OutcomeGrade.EQUIV.value, True, check_info
        return (
            OutcomeGrade.WRONG.value,
            False,
            {**check_info, "pred_parsed": str(pred_expr), "gold": str(gold_expr)},
        )

    raise ValueError(f"Unsupported gold_answer.type={ans_type!r}")


# ---------------------------------------------------------------------------
# Layer 3: Node Gates Process Verification (Anti-False-Rejection)
# ---------------------------------------------------------------------------

def _extract_math_spans(text: str) -> List[str]:
    """Extract inline/display math spans (`$$...$$`, `$...$`, `\\[...\\]`, `\\(...\\)`)."""
    spans: List[str] = []
    patterns = [
        re.compile(r"\$\$(.+?)\$\$", re.DOTALL),
        re.compile(r"\\\[(.+?)\\\]", re.DOTALL),
        re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)"),
        re.compile(r"\\\((.+?)\\\)"),
    ]
    for pat in patterns:
        for m in pat.finditer(text):
            s = m.group(1).strip()
            if s:
                spans.append(s)
    return spans


def _strip_final_box(text: str) -> str:
    """Return reasoning text with `\boxed{...}` removed so gates inspect derivation steps."""
    out = text
    while r"\boxed{" in out:
        pos = out.find(r"\boxed{")
        try:
            _, end_pos = _read_brace_group(out, pos + len(r"\boxed"))
            out = out[:pos] + out[end_pos:]
        except ValueError:
            break
    return out


def _check_substitution_gate(
    reasoning: str,
    spec: Dict[str, Any],
    timeout_sec: float,
) -> str:
    var_name = spec.get("var", "x")
    var_sym = sp.Symbol(var_name, real=True)
    target_expr, err = parse_math_expr(spec["sub_expr"], var_names=(var_name,))
    if target_expr is None:
        raise ValueError(f"Invalid gate sub_expr: {err}")
    allow_affine = bool(spec.get("allow_affine", True))

    # Look for `u = ...`, `t = ...`, `w = ...` inside math spans or after Let/Set
    sub_pat = re.compile(
        r"(?:Let|Set|Substitute|令|设)?\s*\$?\s*\b([utw])\s*=\s*([^$,;\n\.]+)",
        re.IGNORECASE,
    )
    candidates: List[Tuple[str, sp.Expr, int]] = []
    for m in sub_pat.finditer(reasoning):
        rhs_raw = m.group(2).strip()
        # Exclude `u = ...` that clearly contains `du` or `dx`
        if re.search(r"\bd[xutw]\b", rhs_raw):
            continue
        expr, _ = parse_math_expr(rhs_raw, var_names=(var_name,))
        if expr is not None and var_sym in expr.free_symbols:
            candidates.append((m.group(1).lower(), expr, m.end()))

    if not candidates:
        return GateStatus.NOT_FOUND.value

    target_deriv = sp.diff(target_expr, var_sym)
    for sub_var, cand, end_pos in candidates:
        # Only an explicit, nearby differential can establish a contradiction.
        # An alternative or staged substitution is otherwise unverified, not wrong.
        nearby = reasoning[end_pos : end_pos + 240]
        next_sub = sub_pat.search(nearby)
        if next_sub:
            nearby = nearby[: next_sub.start()]
        differential = re.search(
            rf"(?:\\frac\{{d{sub_var}\}}\{{d{var_name}\}}|d{sub_var}\s*/\s*d{var_name})\s*=\s*([^$\n]+)",
            nearby,
        )
        if differential:
            deriv_raw = differential.group(1).strip().rstrip("\\)]} .;,:")
        else:
            differential = re.search(
                rf"d{sub_var}\s*=\s*(.+?)\s*(?:\\,|\\;|\s)*d{var_name}\b",
                nearby,
                re.DOTALL,
            )
            deriv_raw = differential.group(1).strip() if differential else ""
        if deriv_raw:
            stated_deriv, _ = parse_math_expr(deriv_raw, var_names=(var_name,))
            if stated_deriv is not None:
                consistent, _ = is_expr_zero(
                    sp.diff(cand, var_sym) - stated_deriv,
                    var_name=var_name,
                    timeout_sec=timeout_sec,
                )
                if not consistent:
                    return GateStatus.FAIL.value
        eq, _ = is_expr_zero(cand - target_expr, var_name=var_name, timeout_sec=timeout_sec)
        if eq:
            return GateStatus.PASS.value
        if allow_affine and target_deriv != 0:
            ratio = sp.diff(cand, var_sym) / target_deriv
            # If ratio is a nonzero constant, then cand = c * target_expr + d
            try:
                simp_ratio = run_with_timeout(lambda: sp.simplify(ratio), timeout_sec=timeout_sec)
                if simp_ratio != 0 and var_sym not in simp_ratio.free_symbols:
                    return GateStatus.PASS.value
            except Exception:
                pass

    return GateStatus.NOT_FOUND.value


def _check_integrand_u_gate(
    reasoning: str,
    spec: Dict[str, Any],
    timeout_sec: float,
) -> str:
    target_exprs: List[sp.Expr] = []
    for ce in spec.get("canonical_exprs", []):
        e, err = parse_math_expr(ce, var_names=("u",))
        if e is None:
            raise ValueError(f"Invalid canonical_expr {ce!r}: {err}")
        target_exprs.append(e)

    # Extract `\int <expr> d[utw]`
    int_pat = re.compile(r"\\int\s*(.+?)\s*(?:\\,|\\;|\s)*d([utw])\b", re.DOTALL)
    matches = list(int_pat.finditer(reasoning))
    if not matches:
        return GateStatus.NOT_FOUND.value

    u_sym = sp.Symbol("u", real=True)
    for m in matches:
        body = m.group(1).strip()
        sub_var = m.group(2)
        expr, _ = parse_math_expr(body, var_names=("u", "t", "w"))
        if expr is None:
            continue
        if sub_var != "u":
            expr = expr.subs(sp.Symbol(sub_var, real=True), u_sym)
        for tgt in target_exprs:
            eq, _ = is_expr_zero(expr - tgt, var_name="u", timeout_sec=timeout_sec)
            if eq:
                return GateStatus.PASS.value

    return GateStatus.NOT_FOUND.value


def _check_inequality_gate(
    reasoning: str,
    spec: Dict[str, Any],
    timeout_sec: float,
) -> str:
    var_name = spec.get("var", "x")
    var_sym = sp.Symbol(var_name, real=True)
    req_dir = spec["direction"]  # "ge", "gt", "le", "lt"
    bound_expr, berr = parse_math_expr(spec["bound"], var_names=(var_name,))
    if bound_expr is None:
        raise ValueError(f"Invalid inequality bound: {berr}")

    op_map = {
        r"\ge": "ge",
        r"\geq": "ge",
        ">=": "ge",
        "≥": "ge",
        r"\le": "le",
        r"\leq": "le",
        "<=": "le",
        "≤": "le",
        ">": "gt",
        "<": "lt",
    }
    flip_map = {"ge": "le", "le": "ge", "gt": "lt", "lt": "gt"}

    ineq_pat = re.compile(
        r"([A-Za-z0-9_\s\+\-\*\/\(\)\\\{\}\^]+?)\s*(\\geq|\\ge|\\leq|\\le|>=|<=|≥|≤|>|<)\s*([A-Za-z0-9_\s\+\-\*\/\(\)\\\{\}\^]+)"
    )

    found_any = False
    found_contradiction = False

    # Inspect math spans and lines
    chunks = _extract_math_spans(reasoning) + reasoning.splitlines()
    for chunk in chunks:
        # Handle chained inequality `a < x < b` by splitting into pairs
        tokens = re.split(r"(\\geq|\\ge|\\leq|\\le|>=|<=|≥|≤|>|<)", chunk)
        if len(tokens) < 3:
            continue
        for i in range(0, len(tokens) - 2, 2):
            lhs_raw = tokens[i].strip()
            op_raw = tokens[i + 1].strip()
            rhs_raw = tokens[i + 2].strip()
            if not lhs_raw or not rhs_raw or op_raw not in op_map:
                continue
            lhs, _ = parse_math_expr(lhs_raw, var_names=(var_name,))
            rhs, _ = parse_math_expr(rhs_raw, var_names=(var_name,))
            if lhs is None or rhs is None:
                continue
            diff = sp.expand(lhs - rhs)
            if var_sym not in diff.free_symbols:
                continue
            # Check linear inequality in var_sym: a*x + b op 0
            poly = sp.Poly(diff, var_sym) if diff.is_polynomial(var_sym) else None
            if poly is None or poly.degree() != 1:
                continue
            a_coeff = poly.nth(1)
            b_coeff = poly.nth(0)
            if not a_coeff.is_number or a_coeff == 0:
                continue
            cand_bound = sp.simplify(-b_coeff / a_coeff)
            cand_dir = op_map[op_raw]
            if float(a_coeff.evalf()) < 0:
                cand_dir = flip_map[cand_dir]

            found_any = True
            same_bound, _ = is_expr_zero(
                cand_bound - bound_expr, var_name=var_name, timeout_sec=timeout_sec
            )
            if same_bound:
                # Compatible direction: ge matches ge/gt; gt matches gt/ge; etc.
                if (req_dir in {"ge", "gt"} and cand_dir in {"ge", "gt"}) or (
                    req_dir in {"le", "lt"} and cand_dir in {"le", "lt"}
                ):
                    return GateStatus.PASS.value
                # Exact same boundary but opposite direction -> explicit contradiction!
                found_contradiction = True

    if found_contradiction:
        return GateStatus.FAIL.value
    if found_any:
        return GateStatus.NOT_FOUND.value
    return GateStatus.NOT_FOUND.value


def _check_not_equal_gate(
    reasoning: str,
    spec: Dict[str, Any],
    timeout_sec: float,
) -> str:
    var_name = spec.get("var", "x")
    var_sym = sp.Symbol(var_name, real=True)
    req_excluded: List[sp.Expr] = []
    for v in spec.get("required_excluded", []):
        e, err = parse_math_expr(v, var_names=(var_name,))
        if e is None:
            raise ValueError(f"Invalid required_excluded {v!r}: {err}")
        req_excluded.append(e)

    neq_pat = re.compile(
        r"([A-Za-z0-9_\s\+\-\*\/\(\)\\\{\}\^]+?)\s*(?:\\neq|\\ne|!=|≠)\s*([A-Za-z0-9_\s\+\-\*\/\(\)\\\{\}\^]+)"
    )
    found_vals: List[sp.Expr] = []
    chunks = _extract_math_spans(reasoning) + reasoning.splitlines()
    for chunk in chunks:
        for m in neq_pat.finditer(chunk):
            lhs, _ = parse_math_expr(m.group(1).strip(), var_names=(var_name,))
            rhs, _ = parse_math_expr(m.group(2).strip(), var_names=(var_name,))
            if lhs is None or rhs is None:
                continue
            diff = sp.expand(lhs - rhs)
            if var_sym not in diff.free_symbols or not diff.is_polynomial(var_sym):
                continue
            poly = sp.Poly(diff, var_sym)
            if poly.degree() == 1:
                a_c, b_c = poly.nth(1), poly.nth(0)
                if a_c.is_number and a_c != 0:
                    found_vals.append(sp.simplify(-b_c / a_c))

    if not found_vals:
        return GateStatus.NOT_FOUND.value

    all_covered = True
    for req in req_excluded:
        if not any(
            is_expr_zero(fv - req, var_name=var_name, timeout_sec=timeout_sec)[0]
            for fv in found_vals
        ):
            all_covered = False
            break
    return GateStatus.PASS.value if all_covered else GateStatus.NOT_FOUND.value


def _check_trig_sign_gate(
    reasoning: str,
    spec: Dict[str, Any],
) -> str:
    target = spec["expr"]  # e.g. "cos(x)" or "sin(x)"
    req_dir = spec["direction"]  # "lt" or "gt"
    fn_name = "cos" if "cos" in target else "sin"
    pat = re.compile(
        rf"\\?{fn_name}\s*(?:\(\s*x\s*\)|x)\s*(\\geq|\\ge|\\leq|\\le|>=|<=|≥|≤|>|<)\s*0"
    )
    found_opp = False
    for m in pat.finditer(reasoning):
        op = m.group(1)
        is_lt = op in {"<", "<=", r"\le", r"\leq", "≤"}
        is_gt = op in {">", ">=", r"\ge", r"\geq", "≥"}
        if (req_dir == "lt" and is_lt) or (req_dir == "gt" and is_gt):
            return GateStatus.PASS.value
        found_opp = True
    if found_opp:
        return GateStatus.FAIL.value
    return GateStatus.NOT_FOUND.value


def _check_equation_gate(
    reasoning: str,
    spec: Dict[str, Any],
    timeout_sec: float,
) -> str:
    var_name = spec.get("var", "x")
    var_sym = sp.Symbol(var_name, real=True)
    target_poly, err = parse_math_expr(spec["canonical_poly"], var_names=(var_name,))
    if target_poly is None:
        raise ValueError(f"Invalid canonical_poly: {err}")

    # Inspect equations `LHS = RHS` inside math spans
    spans = _extract_math_spans(reasoning)
    for span in spans:
        if "=" not in span:
            continue
        # Skip inequalities that happen to contain `=`
        if any(tok in span for tok in (">=", "<=", "!=", r"\ge", r"\le", r"\neq")):
            continue
        sides = [p.strip() for p in span.split("=") if p.strip()]
        if len(sides) < 2:
            continue
        for i in range(len(sides) - 1):
            lhs, _ = parse_math_expr(sides[i], var_names=(var_name,))
            rhs, _ = parse_math_expr(sides[i + 1], var_names=(var_name,))
            if lhs is None or rhs is None:
                continue
            diff = sp.expand(lhs - rhs)
            if diff == 0 or var_sym not in diff.free_symbols:
                continue
            # Check if diff is a nonzero constant multiple of target_poly
            try:
                ratio = run_with_timeout(
                    lambda: sp.simplify(diff / target_poly), timeout_sec=timeout_sec
                )
                if ratio != 0 and var_sym not in ratio.free_symbols:
                    return GateStatus.PASS.value
            except Exception:
                pass
    return GateStatus.NOT_FOUND.value


def _check_expr_gate(
    reasoning: str,
    spec: Dict[str, Any],
    timeout_sec: float,
) -> str:
    var_name = spec.get("var", "x")
    domain = spec.get("domain")
    targets: List[sp.Expr] = []
    for ce in spec.get("canonical_exprs", []):
        e, err = parse_math_expr(ce, var_names=(var_name,))
        if e is None:
            raise ValueError(f"Invalid canonical_expr {ce!r}: {err}")
        targets.append(e)

    spans = _extract_math_spans(reasoning)
    for span in spans:
        # Split chained equalities `A = B = C` and test each segment
        parts = [p.strip() for p in span.split("=") if p.strip()]
        for part in parts:
            cand, _ = parse_math_expr(part, var_names=(var_name,))
            if cand is None:
                continue
            for tgt in targets:
                ok, _ = is_expr_zero(
                    cand - tgt, var_name=var_name, domain=domain, timeout_sec=timeout_sec
                )
                if ok:
                    return GateStatus.PASS.value
    return GateStatus.NOT_FOUND.value


def evaluate_node_gates_layer3(
    raw_output: str,
    node_gates: List[Dict[str, Any]],
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> Dict[str, str]:
    """Layer 3: Evaluate all Node Gates with anti-false-rejection (`NOT_FOUND`)."""
    reasoning = _strip_final_box(raw_output)
    results: Dict[str, str] = {}

    for gate in node_gates:
        gid = gate["gate_id"]
        spec = gate["spec"]
        kind = spec.get("kind")

        if kind == "substitution":
            results[gid] = _check_substitution_gate(reasoning, spec, timeout_sec)
        elif kind == "integrand_u":
            results[gid] = _check_integrand_u_gate(reasoning, spec, timeout_sec)
        elif kind == "inequality":
            results[gid] = _check_inequality_gate(reasoning, spec, timeout_sec)
        elif kind == "not_equal":
            results[gid] = _check_not_equal_gate(reasoning, spec, timeout_sec)
        elif kind == "trig_sign":
            results[gid] = _check_trig_sign_gate(reasoning, spec)
        elif kind == "equation":
            results[gid] = _check_equation_gate(reasoning, spec, timeout_sec)
        elif kind == "expr":
            results[gid] = _check_expr_gate(reasoning, spec, timeout_sec)
        else:
            raise ValueError(f"Unsupported node gate kind={kind!r} for gate_id={gid!r}")

    return results


# ---------------------------------------------------------------------------
# Main MathVerifier Class
# ---------------------------------------------------------------------------

class MathVerifier:
    """Decoupled 4-layer deterministic math verifier (version locked to verifier_v1.0)."""

    version: str = VERIFIER_VERSION

    def __init__(self, timeout_sec: float = DEFAULT_TIMEOUT_SEC) -> None:
        self.timeout_sec = float(timeout_sec)

    def verify(
        self,
        problem: ProblemSpec,
        raw_output: str,
        *,
        model_ckpt: str = "reference",
        seed: int = 0,
        max_tokens: int = 2048,
        gen_tokens: int = 0,
        stop_reason: str = "stop",
    ) -> VerificationRecord:
        # Layer 1: extraction & truncation guard
        parse_mode, extracted_ans, l1_detail = extract_answer_layer1(
            raw_output=raw_output,
            stop_reason=stop_reason,
        )

        if parse_mode == ParseMode.TRUNCATED.value:
            gate_results = {g["gate_id"]: GateStatus.NOT_FOUND.value for g in problem.node_gates}
            return VerificationRecord(
                problem_id=problem.problem_id,
                model_ckpt=model_ckpt,
                seed=seed,
                max_tokens=max_tokens,
                gen_tokens=gen_tokens,
                stop_reason=stop_reason,
                parse_mode=parse_mode,
                extracted_ans=None,
                outcome_grade=OutcomeGrade.TRUNCATED.value,
                gate_results=gate_results,
                is_outcome_correct=False,
                is_process_faithful=False,
                error_detail=l1_detail,
                verifier_version=self.version,
            )

        # Layer 3: evaluate node gates regardless of parse_mode (for full diagnostics)
        gate_results = evaluate_node_gates_layer3(
            raw_output=raw_output,
            node_gates=problem.node_gates,
            timeout_sec=self.timeout_sec,
        )

        if parse_mode == ParseMode.FAIL.value or extracted_ans is None:
            return VerificationRecord(
                problem_id=problem.problem_id,
                model_ckpt=model_ckpt,
                seed=seed,
                max_tokens=max_tokens,
                gen_tokens=gen_tokens,
                stop_reason=stop_reason,
                parse_mode=ParseMode.FAIL.value,
                extracted_ans=None,
                outcome_grade=OutcomeGrade.FORMAT_FAIL.value,
                gate_results=gate_results,
                is_outcome_correct=False,
                is_process_faithful=False,
                error_detail=l1_detail,
                verifier_version=self.version,
            )

        # Layer 2: outcome equivalence & 6-level grading
        outcome_grade, is_outcome_correct, l2_detail = grade_outcome_layer2(
            extracted_ans=extracted_ans,
            gold_answer=problem.gold_answer,
            timeout_sec=self.timeout_sec,
        )

        # Strict faithfulness is a diagnostic. Binary admission is based on grade and FAIL gates.
        has_gate_fail = any(v == GateStatus.FAIL.value for v in gate_results.values())
        all_gates_pass = all(v == GateStatus.PASS.value for v in gate_results.values())
        is_process_faithful = outcome_grade == OutcomeGrade.EQUIV.value and all_gates_pass

        error_detail: Optional[Dict[str, Any]] = None
        if l1_detail or not is_outcome_correct or has_gate_fail or l2_detail.get("fallback_reason"):
            error_detail = {}
            if l1_detail:
                error_detail["layer1"] = l1_detail
            if not is_outcome_correct or l2_detail.get("fallback_reason"):
                error_detail["layer2"] = l2_detail
            if has_gate_fail:
                error_detail["layer3_failed_gates"] = [
                    gid for gid, st in gate_results.items() if st == GateStatus.FAIL.value
                ]

        return VerificationRecord(
            problem_id=problem.problem_id,
            model_ckpt=model_ckpt,
            seed=seed,
            max_tokens=max_tokens,
            gen_tokens=gen_tokens,
            stop_reason=stop_reason,
            parse_mode=parse_mode,
            extracted_ans=extracted_ans,
            outcome_grade=outcome_grade,
            gate_results=gate_results,
            is_outcome_correct=is_outcome_correct,
            is_process_faithful=is_process_faithful,
            error_detail=error_detail,
            verifier_version=self.version,
        )


# ---------------------------------------------------------------------------
# Layer 4: Anti-All-Reject Audit
# ---------------------------------------------------------------------------

def audit_anti_all_reject(
    records: Sequence[Union[VerificationRecord, Dict[str, Any]]],
    human_labels: Union[Dict[str, bool], Sequence[bool]],
    bad_case_path: Union[str, Path],
) -> Dict[str, Any]:
    """Layer 4: Compute TP/FP/FN/TN, Precision, FNR, freeze gate, and export FP/FN JSONL."""
    tp = fp = fn = tn = 0
    bad_cases: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        rec_dict = rec.to_dict() if isinstance(rec, VerificationRecord) else dict(rec)
        pid = rec_dict["problem_id"]
        if isinstance(human_labels, dict):
            if pid not in human_labels:
                raise KeyError(f"Missing human label for problem_id={pid!r}")
            human_ok = bool(human_labels[pid])
        else:
            human_ok = bool(human_labels[idx])

        pred_ok = bool(rec_dict["is_outcome_correct"])

        if pred_ok and human_ok:
            tp += 1
        elif pred_ok and not human_ok:
            fp += 1
            bad_cases.append({"error_type": "FP", "human_label": human_ok, "record": rec_dict})
        elif not pred_ok and human_ok:
            fn += 1
            bad_cases.append({"error_type": "FN", "human_label": human_ok, "record": rec_dict})
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    pass_freeze_gate = bool(precision >= 0.95 and fnr <= 0.05)

    out_path = write_jsonl(bad_cases, bad_case_path)

    return {
        "verifier_version": VERIFIER_VERSION,
        "total": len(records),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": round(precision, 6),
        "fnr": round(fnr, 6),
        "pass_freeze_gate": pass_freeze_gate,
        "bad_case_count": len(bad_cases),
        "bad_case_path": str(out_path),
    }
