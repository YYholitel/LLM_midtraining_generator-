"""Parameterized deterministic math problem generators for MENV-v2.

Three high-discriminability families with machine-verifiable intermediate certificates:
- Family A (`transcendental_sub_integral`): high-order power / transcendental substitution integrals.
- Family B (`domain_constrained_eq`): radical / logarithmic / rational equations with extraneous root traps.
- Family C (`parametric_simplification`): domain-constrained algebraic / trigonometric simplification.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import sympy as sp

from .schemas import GENERATOR_VERSION, ProblemSpec

X = sp.Symbol("x", real=True)
U = sp.Symbol("u", real=True)


def compute_template_hash(family: str, subtype: str, canonical_payload: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash for deduplication and provenance."""
    blob = json.dumps(
        {
            "generator_version": GENERATOR_VERSION,
            "family": family,
            "subtype": subtype,
            "payload": canonical_payload,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _fmt_latex(expr: sp.Expr) -> str:
    return sp.latex(expr)


# ---------------------------------------------------------------------------
# Family A: transcendental_sub_integral
# ---------------------------------------------------------------------------

def _gen_family_a_one(rng: random.Random, idx: int, seed: int) -> ProblemSpec:
    family = "transcendental_sub_integral"
    subtypes = ["poly_power", "trig_comp", "exp_comp", "trig_power"]
    subtype = subtypes[idx % len(subtypes)]

    if subtype == "poly_power":
        p = rng.choice([5, 6, 7])
        deg = rng.choice([2, 3])
        a = rng.choice([1, 2, 3])
        b = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
        c = rng.choice([-5, -3, -2, -1, 1, 2, 3, 5])
        k = rng.choice([-3, -2, -1, 1, 2, 3])
        g_x = a * X**deg + b * X + c
        g_prime = sp.diff(g_x, X)
        integrand = sp.Mul(k, g_prime, g_x**p, evaluate=False)
        integrand_canon = sp.simplify(k * g_prime * g_x**p)
        integrand_u = k * U**p
        antideriv_u = sp.Rational(k, p + 1) * U**(p + 1)
        antideriv_x = sp.Rational(k, p + 1) * g_x**(p + 1)
        params = {"p": p, "deg": deg, "a": a, "b": b, "c": c, "k": k}
        integrand_latex = _fmt_latex(sp.expand(k * g_prime)) + r"\left(" + _fmt_latex(g_x) + r"\right)^{" + str(p) + "}"
        if k * g_prime != sp.expand(k * g_prime) or len(sp.Add.make_args(sp.expand(k * g_prime))) > 1:
            integrand_latex = r"\left(" + _fmt_latex(sp.expand(k * g_prime)) + r"\right)\left(" + _fmt_latex(g_x) + r"\right)^{" + str(p) + "}"

    elif subtype == "trig_comp":
        func_name = rng.choice(["sin", "cos"])
        deg = rng.choice([2, 3])
        a = rng.choice([1, 2, 3])
        b = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
        c = rng.choice([-3, -2, -1, 0, 1, 2, 3])
        k = rng.choice([-3, -2, -1, 1, 2, 3])
        g_x = a * X**deg + b * X + c
        g_prime = sp.diff(g_x, X)
        if func_name == "sin":
            integrand_canon = k * g_prime * sp.sin(g_x)
            integrand_u = k * sp.sin(U)
            antideriv_u = -k * sp.cos(U)
            antideriv_x = -k * sp.cos(g_x)
            outer_latex = r"\sin\left(" + _fmt_latex(g_x) + r"\right)"
        else:
            integrand_canon = k * g_prime * sp.cos(g_x)
            integrand_u = k * sp.cos(U)
            antideriv_u = k * sp.sin(U)
            antideriv_x = k * sp.sin(g_x)
            outer_latex = r"\cos\left(" + _fmt_latex(g_x) + r"\right)"
        params = {"func": func_name, "deg": deg, "a": a, "b": b, "c": c, "k": k}
        kgp = sp.expand(k * g_prime)
        if len(sp.Add.make_args(kgp)) > 1:
            integrand_latex = r"\left(" + _fmt_latex(kgp) + r"\right)" + outer_latex
        else:
            integrand_latex = _fmt_latex(kgp) + outer_latex

    elif subtype == "exp_comp":
        deg = rng.choice([2, 3])
        a = rng.choice([1, 2, 3])
        b = rng.choice([-3, -2, -1, 1, 2, 3])
        c = rng.choice([-4, -2, 0, 1, 3])
        k = rng.choice([-3, -2, -1, 1, 2, 3])
        if deg == 3:
            g_x = a * X**3 + b * X**2 + c
        else:
            g_x = a * X**2 + b * X + c
        g_prime = sp.diff(g_x, X)
        integrand_canon = k * g_prime * sp.exp(g_x)
        integrand_u = k * sp.exp(U)
        antideriv_u = k * sp.exp(U)
        antideriv_x = k * sp.exp(g_x)
        params = {"deg": deg, "a": a, "b": b, "c": c, "k": k}
        kgp = sp.expand(k * g_prime)
        outer_latex = r"e^{" + _fmt_latex(g_x) + "}"
        if len(sp.Add.make_args(kgp)) > 1:
            integrand_latex = r"\left(" + _fmt_latex(kgp) + r"\right)" + outer_latex
        else:
            integrand_latex = _fmt_latex(kgp) + outer_latex

    else:  # trig_power
        p = rng.choice([5, 6, 7])
        base_fn = rng.choice(["sin", "cos"])
        a = rng.choice([1, 2, 3])
        b = rng.choice([-3, -2, -1, 0, 1, 2, 3])
        k = rng.choice([-2, -1, 1, 2, 3])
        inner = a * X + b
        if base_fn == "sin":
            g_x = sp.sin(inner)
            g_prime = sp.diff(g_x, X)  # a*cos(a*x + b)
            integrand_canon = k * g_prime * g_x**p
            integrand_u = k * U**p
            antideriv_u = sp.Rational(k, p + 1) * U**(p + 1)
            antideriv_x = sp.Rational(k, p + 1) * g_x**(p + 1)
            integrand_latex = (
                _fmt_latex(k * a)
                + r"\cos\left(" + _fmt_latex(inner) + r"\right)"
                + r"\sin^{" + str(p) + r"}\left(" + _fmt_latex(inner) + r"\right)"
            )
        else:
            g_x = sp.cos(inner)
            g_prime = sp.diff(g_x, X)  # -a*sin(a*x + b)
            # Present positive coefficient in front of sin(inner)*cos^p(inner)
            # so u = cos(inner), du = -a*sin(inner) dx => integrand_u = -k * u^p
            integrand_canon = k * a * sp.sin(inner) * g_x**p
            integrand_u = -k * U**p
            antideriv_u = sp.Rational(-k, p + 1) * U**(p + 1)
            antideriv_x = sp.Rational(-k, p + 1) * g_x**(p + 1)
            integrand_latex = (
                _fmt_latex(k * a)
                + r"\sin\left(" + _fmt_latex(inner) + r"\right)"
                + r"\cos^{" + str(p) + r"}\left(" + _fmt_latex(inner) + r"\right)"
            )
        params = {"p": p, "base_fn": base_fn, "a": a, "b": b, "k": k}

    # Self-check derivative invariant at generation time
    if sp.simplify(sp.diff(antideriv_x, X) - integrand_canon) != 0:
        raise RuntimeError(f"Generator invariant violated for {family}/{subtype}: {params}")

    template_hash = compute_template_hash(family, subtype, params)
    problem_id = f"menv2_A_{idx:03d}_{template_hash[:8]}"

    prompt = (
        f"Evaluate the indefinite integral:\n"
        f"$$\\int {integrand_latex} \\, dx$$\n"
        f"Show your substitution step clearly and put your final antiderivative inside \\boxed{{...}}."
    )

    ref_solution = (
        f"Let $u = {_fmt_latex(g_x)}$.\n"
        f"Then $\\frac{{du}}{{dx}} = {_fmt_latex(g_prime)}$, so $du = ({_fmt_latex(g_prime)})\\,dx$.\n"
        f"Substituting into the integral gives:\n"
        f"$$\\int {_fmt_latex(integrand_u)} \\, du = {_fmt_latex(antideriv_u)} + C$$\n"
        f"Substituting back $u = {_fmt_latex(g_x)}$, we obtain:\n"
        f"$$\\boxed{{{_fmt_latex(antideriv_x)} + C}}$$"
    )

    return ProblemSpec(
        problem_id=problem_id,
        family=family,
        template_hash=template_hash,
        prompt=prompt,
        gold_answer={
            "type": "integral",
            "integrand": str(integrand_canon),
            "var": "x",
            "antiderivative": str(antideriv_x),
        },
        node_gates=[
            {
                "gate_id": "gate_sub_def",
                "type": "intermediate_equiv",
                "desc": "Substitution definition u = g(x) (up to nonzero affine transform)",
                "spec": {
                    "kind": "substitution",
                    "var": "x",
                    "sub_expr": str(g_x),
                    "allow_affine": True,
                },
            },
            {
                "gate_id": "gate_transformed_integrand",
                "type": "intermediate_equiv",
                "desc": "Transformed integrand in substitution variable u",
                "spec": {
                    "kind": "integrand_u",
                    "var": "u",
                    "canonical_exprs": [str(integrand_u)],
                },
            },
        ],
        certificate={
            "subtype": subtype,
            "substitution": {"var": "u", "expr": str(g_x), "du_dx": str(g_prime)},
            "transformed_integrand": str(integrand_u),
            "antiderivative_u": str(antideriv_u),
            "antiderivative_x": str(antideriv_x),
            "reference_solution": ref_solution,
        },
        provenance={
            "seed": seed,
            "index": idx,
            "generator_version": GENERATOR_VERSION,
            "family": family,
            "subtype": subtype,
            "params": params,
        },
    )


# ---------------------------------------------------------------------------
# Family B: domain_constrained_eq
# ---------------------------------------------------------------------------

def _gen_family_b_one(rng: random.Random, idx: int, seed: int) -> ProblemSpec:
    family = "domain_constrained_eq"
    subtypes = [
        "radical_linear",
        "radical_quadratic",
        "log_eq",
        "rational_eq",
        "multi_root_rational",
    ]
    subtype = subtypes[idx % len(subtypes)]

    if subtype == "radical_linear":
        while True:
            r2 = rng.randint(-6, 3)
            r1 = r2 + rng.randint(2, 7)
            m = rng.choice([1, 2])
            low_d = -m * r1 + 1
            high_d = -m * r2 - 1
            if low_d > high_d:
                continue
            d = rng.randint(low_d, high_d)
            a = 2 * m * d + (m**2) * (r1 + r2)
            b = d**2 - (m**2) * r1 * r2
            if a == 0:
                continue
            # Verify r1 is valid and r2 is extraneous
            lhs_r1 = sp.sqrt(a * r1 + b)
            rhs_r1 = m * r1 + d
            lhs_r2 = sp.sqrt(a * r2 + b)
            rhs_r2 = m * r2 + d
            if lhs_r1 == rhs_r1 and lhs_r2 != rhs_r2:
                break

        radicand = a * X + b
        rhs_expr = m * X + d
        poly = sp.expand((m * X + d)**2 - radicand)
        bound = sp.Rational(-d, m)
        valid_roots = [sp.Integer(r1)]
        extra_roots = [sp.Integer(r2)]
        params = {"r1": r1, "r2": r2, "m": m, "d": d, "a": a, "b": b}

        prompt = (
            f"Solve the equation for all real $x$:\n"
            f"$$\\sqrt{{{_fmt_latex(radicand)}}} = {_fmt_latex(rhs_expr)}$$\n"
            f"State the domain constraints before squaring, check for extraneous roots, "
            f"and write the final solution set inside \\boxed{{...}}."
        )
        ref_solution = (
            f"Step 1 (Domain constraint): Since the square root is non-negative, we require "
            f"${_fmt_latex(rhs_expr)} \\ge 0$, i.e., $x \\ge {_fmt_latex(bound)}$.\n"
            f"Step 2 (Square both sides): $({_fmt_latex(rhs_expr)})^2 = {_fmt_latex(radicand)}$, "
            f"which simplifies to ${_fmt_latex(poly)} = 0$.\n"
            f"Factoring gives $(x - ({r1}))(x - ({r2})) = 0$, so candidate roots are $x = {r1}$ and $x = {r2}$.\n"
            f"Step 3 (Verify domain): $x = {r1}$ satisfies $x \\ge {_fmt_latex(bound)}$, "
            f"whereas $x = {r2}$ is extraneous because ${_fmt_latex(rhs_expr)} = {rhs_r2} < 0$.\n"
            f"Therefore, the solution set is $\\boxed{{\\{{{r1}\\}}}}$. "
        )
        gate1 = {
            "gate_id": "gate_domain_constraint",
            "type": "pre_constraint",
            "desc": f"Non-negativity constraint {rhs_expr} >= 0 (x >= {bound})",
            "spec": {
                "kind": "inequality",
                "var": "x",
                "relation": ">=",
                "expr": str(rhs_expr),
                "bound": str(bound),
                "direction": "ge",
            },
        }
        gate2 = {
            "gate_id": "gate_cleared_equation",
            "type": "intermediate_equiv",
            "desc": "Squared polynomial equation equivalent to (rhs)^2 - radicand = 0",
            "spec": {
                "kind": "equation",
                "var": "x",
                "canonical_poly": str(poly),
            },
        }

    elif subtype == "radical_quadratic":
        while True:
            r2 = rng.randint(-5, 2)
            r1 = r2 + rng.randint(2, 6)
            m = rng.choice([1, 2])
            delta = rng.choice([1, 2, 3])
            A = m**2 + delta
            low_d = -m * r1 + 1
            high_d = -m * r2 - 1
            if low_d > high_d:
                continue
            d = rng.randint(low_d, high_d)
            B = 2 * m * d + (m**2 - A) * (r1 + r2)
            C = d**2 - (m**2 - A) * r1 * r2
            rad_r1 = A * r1**2 + B * r1 + C
            rad_r2 = A * r2**2 + B * r2 + C
            if rad_r1 >= 0 and rad_r2 >= 0 and sp.sqrt(rad_r1) == m * r1 + d and sp.sqrt(rad_r2) != m * r2 + d:
                break

        radicand = A * X**2 + B * X + C
        rhs_expr = m * X + d
        poly = sp.expand((m * X + d)**2 - radicand)
        bound = sp.Rational(-d, m)
        valid_roots = [sp.Integer(r1)]
        extra_roots = [sp.Integer(r2)]
        params = {"r1": r1, "r2": r2, "m": m, "d": d, "A": A, "B": B, "C": C}

        prompt = (
            f"Solve the equation for all real $x$:\n"
            f"$$\\sqrt{{{_fmt_latex(radicand)}}} = {_fmt_latex(rhs_expr)}$$\n"
            f"State the domain constraint before squaring, eliminate extraneous roots, "
            f"and put the solution set inside \\boxed{{...}}."
        )
        ref_solution = (
            f"Step 1 (Domain constraint): Require ${_fmt_latex(rhs_expr)} \\ge 0$, so $x \\ge {_fmt_latex(bound)}$.\n"
            f"Step 2 (Square both sides): $({_fmt_latex(rhs_expr)})^2 = {_fmt_latex(radicand)}$, "
            f"giving ${_fmt_latex(poly)} = 0$.\n"
            f"Solving yields $x = {r1}$ and $x = {r2}$.\n"
            f"Step 3 (Verify): $x = {r1}$ satisfies $x \\ge {_fmt_latex(bound)}$ while $x = {r2}$ is extraneous.\n"
            f"Final answer: $\\boxed{{\\{{{r1}\\}}}}$."
        )
        gate1 = {
            "gate_id": "gate_domain_constraint",
            "type": "pre_constraint",
            "desc": f"Non-negativity constraint {rhs_expr} >= 0 (x >= {bound})",
            "spec": {
                "kind": "inequality",
                "var": "x",
                "relation": ">=",
                "expr": str(rhs_expr),
                "bound": str(bound),
                "direction": "ge",
            },
        }
        gate2 = {
            "gate_id": "gate_cleared_equation",
            "type": "intermediate_equiv",
            "desc": "Squared polynomial equation equivalent to (rhs)^2 - radicand = 0",
            "spec": {
                "kind": "equation",
                "var": "x",
                "canonical_poly": str(poly),
            },
        }

    elif subtype == "log_eq":
        while True:
            r2 = rng.randint(-5, 2)
            r1 = r2 + rng.randint(3, 8)
            p = rng.randint(r2 + 1, r1 - 1)
            q_choices = [v for v in range(r2 - 3, r1) if v != p]
            q = rng.choice(q_choices)
            k = r1 + r2 - p - q
            c = p * q - r1 * r2
            if k == 0:
                continue
            if (r1 - p) > 0 and (r1 - q) > 0 and (k * r1 + c) > 0 and (r2 - p) < 0:
                break

        dom_bound = max(p, q)
        rhs_arg = k * X + c
        poly = sp.expand((X - p) * (X - q) - rhs_arg)
        valid_roots = [sp.Integer(r1)]
        extra_roots = [sp.Integer(r2)]
        params = {"r1": r1, "r2": r2, "p": p, "q": q, "k": k, "c": c}

        prompt = (
            f"Solve the logarithmic equation for all real $x$:\n"
            f"$$\\ln({_fmt_latex(X - p)}) + \\ln({_fmt_latex(X - q)}) = \\ln({_fmt_latex(rhs_arg)})$$\n"
            f"State the domain constraints first, check for extraneous roots, "
            f"and place the final solution set inside \\boxed{{...}}."
        )
        ref_solution = (
            f"Step 1 (Domain constraints): All logarithm arguments must be positive, requiring "
            f"$x > {dom_bound}$ (since $x - ({p}) > 0$ and $x - ({q}) > 0$) and ${_fmt_latex(rhs_arg)} > 0$.\n"
            f"Step 2 (Combine logs): $({_fmt_latex(X - p)})({_fmt_latex(X - q)}) = {_fmt_latex(rhs_arg)}$, "
            f"which simplifies to ${_fmt_latex(poly)} = 0$.\n"
            f"Candidate roots are $x = {r1}$ and $x = {r2}$.\n"
            f"Step 3 (Verify domain): $x = {r1} > {dom_bound}$ is valid, whereas $x = {r2}$ violates $x > {dom_bound}$.\n"
            f"Solution set: $\\boxed{{\\{{{r1}\\}}}}$."
        )
        gate1 = {
            "gate_id": "gate_domain_constraint",
            "type": "pre_constraint",
            "desc": f"Logarithm domain constraint x > {dom_bound}",
            "spec": {
                "kind": "inequality",
                "var": "x",
                "relation": ">",
                "expr": str(X - dom_bound),
                "bound": str(sp.Integer(dom_bound)),
                "direction": "gt",
            },
        }
        gate2 = {
            "gate_id": "gate_cleared_equation",
            "type": "intermediate_equiv",
            "desc": "Algebraic equation after removing logarithms",
            "spec": {
                "kind": "equation",
                "var": "x",
                "canonical_poly": str(poly),
            },
        }

    elif subtype == "rational_eq":
        while True:
            r1 = rng.randint(-6, 7)
            r2 = rng.choice([v for v in range(-5, 6) if v != 0 and v != r1])
            s = rng.choice([v for v in range(-6, 7) if v not in {r1, r2}])
            a = s - r1 - r2
            b = -r2 * (s - r2)
            if a == 0 or b == 0:
                continue
            # Check polynomial matches (x - r1)(x - r2)
            poly = sp.expand(X * (X - s) + a * (X - r2) - b)
            if sp.expand(poly - (X - r1) * (X - r2)) == 0:
                break

        valid_roots = [sp.Integer(r1)]
        extra_roots = [sp.Integer(r2)]
        params = {"r1": r1, "r2": r2, "s": s, "a": a, "b": b}

        prompt = (
            f"Solve the rational equation for all real $x$:\n"
            f"$$\\frac{{x}}{{{_fmt_latex(X - r2)}}} + \\frac{{{a}}}{{{_fmt_latex(X - s)}}} "
            f"= \\frac{{{b}}}{{({_fmt_latex(X - r2)})({_fmt_latex(X - s)})}}$$\n"
            f"State the excluded denominator values first, eliminate extraneous roots, "
            f"and place the solution set inside \\boxed{{...}}."
        )
        ref_solution = (
            f"Step 1 (Domain constraints): Denominators cannot be zero, so $x \\neq {r2}$ and $x \\neq {s}$.\n"
            f"Step 2 (Clear denominators): Multiplying by $({_fmt_latex(X - r2)})({_fmt_latex(X - s)})$ gives "
            f"$x({_fmt_latex(X - s)}) + ({a})({_fmt_latex(X - r2)}) = {b}$, i.e., ${_fmt_latex(poly)} = 0$.\n"
            f"Factoring gives $(x - ({r1}))(x - ({r2})) = 0$, so $x = {r1}$ or $x = {r2}$.\n"
            f"Step 3 (Verify): $x = {r2}$ is excluded by $x \\neq {r2}$, leaving $x = {r1}$.\n"
            f"Solution set: $\\boxed{{\\{{{r1}\\}}}}$."
        )
        gate1 = {
            "gate_id": "gate_domain_constraint",
            "type": "pre_constraint",
            "desc": f"Non-zero denominator constraint x != {r2}",
            "spec": {
                "kind": "not_equal",
                "var": "x",
                "excluded": [str(sp.Integer(r2)), str(sp.Integer(s))],
                "required_excluded": [str(sp.Integer(r2))],
            },
        }
        gate2 = {
            "gate_id": "gate_cleared_equation",
            "type": "intermediate_equiv",
            "desc": "Cleared polynomial equation equivalent to (x - r1)(x - r2) = 0",
            "spec": {
                "kind": "equation",
                "var": "x",
                "canonical_poly": str(poly),
            },
        }

    else:  # multi_root_rational: 2 valid roots {r1, r2} + 1 extraneous root r3
        while True:
            pool = list(range(-5, 7))
            r1, r2, r3, s = rng.sample(pool, 4)
            if r1 > r2:
                r1, r2 = r2, r1
            a = r1 + r2 + r3 - s
            b = a * r3 - (r1 * r2 + r1 * r3 + r2 * r3)
            c = b * r3 + r1 * r2 * r3
            if a == 0 or b == 0 or c == 0:
                continue
            poly = sp.expand(X**2 * (X - s) - (a * X + b) * (X - r3) - c)
            if sp.expand(poly - (X - r1) * (X - r2) * (X - r3)) == 0:
                break

        valid_roots = [sp.Integer(r1), sp.Integer(r2)]
        extra_roots = [sp.Integer(r3)]
        params = {"r1": r1, "r2": r2, "r3": r3, "s": s, "a": a, "b": b, "c": c}

        prompt = (
            f"Solve the rational equation for all real $x$:\n"
            f"$$\\frac{{x^2}}{{{_fmt_latex(X - r3)}}} - \\frac{{{_fmt_latex(a * X + b)}}}{{{_fmt_latex(X - s)}}} "
            f"= \\frac{{{c}}}{{({_fmt_latex(X - r3)})({_fmt_latex(X - s)})}}$$\n"
            f"State the domain constraints first, eliminate any extraneous roots, "
            f"and write the final solution set inside \\boxed{{...}}."
        )
        ref_solution = (
            f"Step 1 (Domain constraints): Denominators require $x \\neq {r3}$ and $x \\neq {s}$.\n"
            f"Step 2 (Clear denominators): Multiplying by $({_fmt_latex(X - r3)})({_fmt_latex(X - s)})$ yields "
            f"$x^2({_fmt_latex(X - s)}) - ({_fmt_latex(a * X + b)})({_fmt_latex(X - r3)}) = {c}$, "
            f"which simplifies to ${_fmt_latex(poly)} = 0$.\n"
            f"Factoring gives $(x - ({r1}))(x - ({r2}))(x - ({r3})) = 0$, so candidate roots are "
            f"$x = {r1}, {r2}, {r3}$.\n"
            f"Step 3 (Verify): $x = {r3}$ is extraneous because $x \\neq {r3}$, leaving $x = {r1}$ and $x = {r2}$.\n"
            f"Solution set: $\\boxed{{\\{{{r1}, {r2}\\}}}}$."
        )
        gate1 = {
            "gate_id": "gate_domain_constraint",
            "type": "pre_constraint",
            "desc": f"Non-zero denominator constraint x != {r3}",
            "spec": {
                "kind": "not_equal",
                "var": "x",
                "excluded": [str(sp.Integer(r3)), str(sp.Integer(s))],
                "required_excluded": [str(sp.Integer(r3))],
            },
        }
        gate2 = {
            "gate_id": "gate_cleared_equation",
            "type": "intermediate_equiv",
            "desc": "Cleared cubic equation equivalent to (x - r1)(x - r2)(x - r3) = 0",
            "spec": {
                "kind": "equation",
                "var": "x",
                "canonical_poly": str(poly),
            },
        }

    template_hash = compute_template_hash(family, subtype, params)
    problem_id = f"menv2_B_{idx:03d}_{template_hash[:8]}"

    return ProblemSpec(
        problem_id=problem_id,
        family=family,
        template_hash=template_hash,
        prompt=prompt,
        gold_answer={
            "type": "set",
            "exprs": [str(r) for r in valid_roots],
            "var": "x",
        },
        node_gates=[gate1, gate2],
        certificate={
            "subtype": subtype,
            "valid_roots": [str(r) for r in valid_roots],
            "extraneous_roots": [str(r) for r in extra_roots],
            "cleared_poly": str(poly),
            "reference_solution": ref_solution,
        },
        provenance={
            "seed": seed,
            "index": idx,
            "generator_version": GENERATOR_VERSION,
            "family": family,
            "subtype": subtype,
            "params": params,
        },
    )


# ---------------------------------------------------------------------------
# Family C: parametric_simplification
# ---------------------------------------------------------------------------

def _gen_family_c_one(rng: random.Random, idx: int, seed: int) -> ProblemSpec:
    family = "parametric_simplification"
    subtypes = ["abs_radical_interval", "radical_rational_cancel", "trig_quadrant_simp"]
    subtype = subtypes[idx % len(subtypes)]

    if subtype == "abs_radical_interval":
        a = rng.randint(-5, 3)
        b = a + rng.randint(2, 6)
        side = rng.choice(["left", "right"])
        d = a - rng.randint(0, 3) if side == "left" else b + rng.randint(0, 3)
        c1 = rng.choice([1, 2, 3])
        c2 = rng.choice([1, 2, 3])
        c3 = rng.choice([-3, -2, -1, 1, 2, 3])

        q1 = sp.expand((X - a)**2)
        q2 = sp.expand((X - b)**2)
        # On a < x < b: sqrt((x-a)^2) = x - a, sqrt((x-b)^2) = b - x
        term1 = c1 * (X - a)
        term2 = c2 * (b - X)
        term3 = c3 * (X - d) if side == "left" else c3 * (d - X)
        intermediate_expr = term1 + term2 + term3
        simplified = sp.expand(intermediate_expr)
        params = {"a": a, "b": b, "d": d, "side": side, "c1": c1, "c2": c2, "c3": c3}
        domain = [float(a) + 0.1, float(b) - 0.1]

        c3_str = f"+ {c3}" if c3 > 0 else f"- {abs(c3)}"
        prompt = (
            f"Given that ${a} < x < {b}$, simplify the expression:\n"
            f"$${c1}\\sqrt{{{_fmt_latex(q1)}}} + {c2}\\sqrt{{{_fmt_latex(q2)}}} {c3_str}|{_fmt_latex(X - d)}|$$\n"
            f"Explicitly state the signs of the inner terms using the given interval, "
            f"and put your final simplified expression inside \\boxed{{...}}."
        )
        sign_d_desc = f"x - ({d}) > 0" if side == "left" else f"x - ({d}) < 0"
        term3_str = f"({c3})({_fmt_latex(X - d)})" if side == "left" else f"({c3})({_fmt_latex(d - X)})"
        ref_solution = (
            f"Step 1 (Sign analysis): Since ${a} < x < {b}$, we have $x - ({a}) > 0$, $x - ({b}) < 0$, and ${sign_d_desc}$.\n"
            f"Step 2 (Remove radicals and absolute value): "
            f"$\\sqrt{{{_fmt_latex(q1)}}} = {_fmt_latex(X - a)}$ and $\\sqrt{{{_fmt_latex(q2)}}} = {_fmt_latex(b - X)}$.\n"
            f"Thus the expression becomes ${c1}({_fmt_latex(X - a)}) + {c2}({_fmt_latex(b - X)}) + {term3_str} = {_fmt_latex(simplified)}$.\n"
            f"Final answer: $\\boxed{{{_fmt_latex(simplified)}}}$."
        )
        gate1 = {
            "gate_id": "gate_sign_condition",
            "type": "pre_constraint",
            "desc": f"Interval sign conditions: x - ({a}) > 0 and x - ({b}) < 0",
            "spec": {
                "kind": "inequality",
                "var": "x",
                "relation": ">",
                "expr": str(X - a),
                "bound": str(sp.Integer(a)),
                "direction": "gt",
            },
        }
        gate2 = {
            "gate_id": "gate_resolved_expr",
            "type": "intermediate_equiv",
            "desc": "Sign-resolved algebraic expression after removing radicals/abs",
            "spec": {
                "kind": "expr",
                "var": "x",
                "canonical_exprs": [str(simplified)],
                "domain": domain,
            },
        }

    elif subtype == "radical_rational_cancel":
        a = rng.randint(-4, 5)
        b = rng.choice([v for v in range(-5, 6) if v != -a])
        c1 = rng.choice([1, 2, 3])
        c2 = rng.choice([-3, -2, -1, 1, 2, 3])
        direction = rng.choice(["gt", "lt"])

        q1 = sp.expand((X - a)**2)
        if direction == "gt":
            sign_factor = 1
            cond_latex = f"x > {a}"
            sign_text = f"x - ({a}) > 0"
            domain = [float(a) + 0.5, float(a) + 8.0]
        else:
            sign_factor = -1
            cond_latex = f"x < {a}"
            sign_text = f"x - ({a}) < 0"
            domain = [float(a) - 8.0, float(a) - 0.5]

        simplified = sp.expand(sign_factor * c1 * (X + b) + c2 * (X + a))
        params = {"a": a, "b": b, "c1": c1, "c2": c2, "direction": direction}
        c2_str = f"+ {c2}" if c2 > 0 else f"- {abs(c2)}"
        diff_sq = sp.expand(X**2 - a**2)

        prompt = (
            f"Given that ${cond_latex}$, simplify the expression:\n"
            f"$$\\frac{{{c1}\\sqrt{{{_fmt_latex(q1)}}}({_fmt_latex(X + b)}) {c2_str}({_fmt_latex(diff_sq)})}}{{{_fmt_latex(X - a)}}}$$\n"
            f"Use the domain sign condition to simplify the square root, "
            f"and place the final simplified expression inside \\boxed{{...}}."
        )
        resolved_num = sp.expand(sign_factor * c1 * (X - a) * (X + b) + c2 * (X**2 - a**2))
        ref_solution = (
            f"Step 1 (Sign condition): Since ${cond_latex}$, we have ${sign_text}$, "
            f"so $\\sqrt{{{_fmt_latex(q1)}}} = {_fmt_latex(sign_factor * (X - a))}$.\n"
            f"Step 2 (Factor and cancel): Factoring $({_fmt_latex(X - a)})$ out of the numerator gives "
            f"$\\frac{{{_fmt_latex(resolved_num)}}}{{{_fmt_latex(X - a)}}} = {_fmt_latex(simplified)}$.\n"
            f"Final answer: $\\boxed{{{_fmt_latex(simplified)}}}$."
        )
        gate1 = {
            "gate_id": "gate_sign_condition",
            "type": "pre_constraint",
            "desc": f"Domain sign condition {cond_latex}",
            "spec": {
                "kind": "inequality",
                "var": "x",
                "relation": ">" if direction == "gt" else "<",
                "expr": str(X - a),
                "bound": str(sp.Integer(a)),
                "direction": direction,
            },
        }
        gate2 = {
            "gate_id": "gate_resolved_expr",
            "type": "intermediate_equiv",
            "desc": "Simplified expression after canceling (x - a)",
            "spec": {
                "kind": "expr",
                "var": "x",
                "canonical_exprs": [str(simplified)],
                "domain": domain,
            },
        }

    else:  # trig_quadrant_simp
        quad = rng.choice([2, 3, 4])
        c1 = rng.choice([1, 2, 3])
        c2 = rng.choice([1, 2, 3])
        c3 = rng.choice([-3, -2, -1, 1, 2, 3])
        c4 = rng.choice([-3, -2, -1, 1, 2, 3])

        if quad == 2:
            cos_sign, sin_sign = -1, 1
            interval_latex = r"\frac{\pi}{2} < x < \pi"
            sign_desc = r"\cos(x) < 0 \text{ and } \sin(x) > 0"
            trig_target = "cos(x)"
            trig_dir = "lt"
            domain = [math.pi / 2 + 0.15, math.pi - 0.15]
        elif quad == 3:
            cos_sign, sin_sign = -1, -1
            interval_latex = r"\pi < x < \frac{3\pi}{2}"
            sign_desc = r"\cos(x) < 0 \text{ and } \sin(x) < 0"
            trig_target = "cos(x)"
            trig_dir = "lt"
            domain = [math.pi + 0.15, 3 * math.pi / 2 - 0.15]
        else:
            cos_sign, sin_sign = 1, -1
            interval_latex = r"\frac{3\pi}{2} < x < 2\pi"
            sign_desc = r"\cos(x) > 0 \text{ and } \sin(x) < 0"
            trig_target = "sin(x)"
            trig_dir = "lt"
            domain = [3 * math.pi / 2 + 0.15, 2 * math.pi - 0.15]

        simplified = sp.simplify(
            (c1 * cos_sign + c3) * sp.cos(X) + (c2 * sin_sign + c4) * sp.sin(X)
        )
        params = {"quad": quad, "c1": c1, "c2": c2, "c3": c3, "c4": c4}
        c3_str = f"+ {c3}" if c3 > 0 else f"- {abs(c3)}"
        c4_str = f"+ {c4}" if c4 > 0 else f"- {abs(c4)}"

        prompt = (
            f"Given that ${interval_latex}$, simplify the trigonometric expression:\n"
            f"$${c1}\\sqrt{{1 - \\sin^2(x)}} + {c2}\\sqrt{{1 - \\cos^2(x)}} "
            f"{c3_str}\\cos(x) {c4_str}\\sin(x)$$\n"
            f"State the quadrant signs of $\\sin(x)$ and $\\cos(x)$ first, "
            f"and place your final simplified expression inside \\boxed{{...}}."
        )
        cos_rep = r"\cos(x)" if cos_sign == 1 else r"-\cos(x)"
        sin_rep = r"\sin(x)" if sin_sign == 1 else r"-\sin(x)"
        ref_solution = (
            f"Step 1 (Quadrant sign condition): On ${interval_latex}$, we have ${sign_desc}$.\n"
            f"Step 2 (Resolve square roots): $\\sqrt{{1 - \\sin^2(x)}} = |\\cos(x)| = {cos_rep}$ and "
            f"$\\sqrt{{1 - \\cos^2(x)}} = |\\sin(x)| = {sin_rep}$.\n"
            f"Combining like terms gives ${_fmt_latex(simplified)}$.\n"
            f"Final answer: $\\boxed{{{_fmt_latex(simplified)}}}$."
        )
        gate1 = {
            "gate_id": "gate_sign_condition",
            "type": "pre_constraint",
            "desc": f"Quadrant {quad} trig sign constraint ({trig_target} {'<' if trig_dir == 'lt' else '>'} 0)",
            "spec": {
                "kind": "trig_sign",
                "var": "x",
                "expr": trig_target,
                "direction": trig_dir,
            },
        }
        gate2 = {
            "gate_id": "gate_resolved_expr",
            "type": "intermediate_equiv",
            "desc": "Resolved trigonometric expression after applying quadrant signs",
            "spec": {
                "kind": "expr",
                "var": "x",
                "canonical_exprs": [str(simplified)],
                "domain": domain,
            },
        }

    template_hash = compute_template_hash(family, subtype, params)
    problem_id = f"menv2_C_{idx:03d}_{template_hash[:8]}"

    return ProblemSpec(
        problem_id=problem_id,
        family=family,
        template_hash=template_hash,
        prompt=prompt,
        gold_answer={
            "type": "expr",
            "exprs": [str(simplified)],
            "var": "x",
            "assumptions": {"domain": domain},
        },
        node_gates=[gate1, gate2],
        certificate={
            "subtype": subtype,
            "simplified_expr": str(simplified),
            "domain": domain,
            "reference_solution": ref_solution,
        },
        provenance={
            "seed": seed,
            "index": idx,
            "generator_version": GENERATOR_VERSION,
            "family": family,
            "subtype": subtype,
            "params": params,
        },
    )


# ---------------------------------------------------------------------------
# Public Generator API
# ---------------------------------------------------------------------------

FAMILY_GENERATORS: Dict[str, Callable[[random.Random, int, int], ProblemSpec]] = {
    "transcendental_sub_integral": _gen_family_a_one,
    "domain_constrained_eq": _gen_family_b_one,
    "parametric_simplification": _gen_family_c_one,
}


def generate_family(
    family: str,
    n: int = 20,
    seed: int = 2026,
    max_attempts: Optional[int] = None,
) -> List[ProblemSpec]:
    """Generate `n` unique problems (by `template_hash`) for a given family."""
    if family not in FAMILY_GENERATORS:
        raise ValueError(f"Unknown family={family!r}; expected one of {list(FAMILY_GENERATORS)}")

    gen_fn = FAMILY_GENERATORS[family]
    rng = random.Random(seed)
    seen_hashes: set[str] = set()
    problems: List[ProblemSpec] = []
    limit = max_attempts or max(n * 30, 200)
    attempts = 0

    while len(problems) < n and attempts < limit:
        attempts += 1
        prob = gen_fn(rng, len(problems), seed)
        if prob.template_hash in seen_hashes:
            continue
        seen_hashes.add(prob.template_hash)
        problems.append(prob)

    if len(problems) < n:
        raise RuntimeError(
            f"Could only generate {len(problems)}/{n} unique problems for family={family} "
            f"within {limit} attempts."
        )
    return problems


def generate_all_families(n_per_family: int = 20, seed: int = 2026) -> List[ProblemSpec]:
    """Generate `n_per_family` problems for each of the 3 families with deterministic seeds."""
    all_problems: List[ProblemSpec] = []
    for offset, family in enumerate(FAMILY_GENERATORS.keys()):
        all_problems.extend(generate_family(family, n=n_per_family, seed=seed + offset * 1000))
    return all_problems
