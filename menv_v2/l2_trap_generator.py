"""Generate the independent L2 trap suite and validate all certificates."""

import argparse
import random
from collections import Counter
from pathlib import Path

import sympy as sp

from menv_v2.generators import compute_template_hash
from menv_v2.schemas import ProblemSpec, write_jsonl
from menv_v2.verifier import MathVerifier

x, u = sp.symbols("x u", real=True)
latex = sp.latex
FAMILIES = ("transcendental_sub_integral", "domain_constrained_eq", "parametric_simplification")
TYPES = ("integral", "set", "expr")
ANSWER = " Put your final answer inside \\boxed{...}."


def gate(gid, kind, **spec):
    return {"gate_id": gid, "type": "pre_constraint" if kind == "inequality" else "intermediate_equiv",
            "desc": gid, "spec": {"kind": kind, "var": "x", **spec}}


def inequality(gid, bound, direction):
    return gate(gid, "inequality", bound=str(bound), direction=direction)


def box(answer):
    return r"\boxed{" + answer + "}"


def root_box(roots):
    return box(r"\{" + ", ".join(map(str, roots)) + r"\}")


def family_a(rng, index):
    degree = 2 + index % 2
    a, b, c, n = (rng.randint(lo, hi) for lo, hi in [(2, 8), (1, 7), (-6, 6), (2, 4)])
    inner = a*x**degree + b*x + c
    deriv = sp.diff(inner, x)
    scale = sp.Rational(rng.randint(1, 3), a*degree)
    if index % 4 < 2:
        outer = primitive = sp.exp(u)
    else:
        outer = (u**n + 1)**2 * u**(n-1)
        primitive = (u**n + 1)**3 / (3*n)
    transformed = scale*outer
    integrand = scale*deriv*outer.subs(u, inner)
    final = scale*primitive.subs(u, inner)
    prompt = (
        f"Evaluate $\\int {latex(scale)}\\left({latex(deriv)}\\right)"
        f"\\left({latex(outer.subs(u, inner))}\\right)\\,dx$. Show your substitution." + ANSWER
    )
    reference = (
        f"Let $u = {latex(inner)}$. Then $du = ({latex(deriv)})\\,dx$.\n"
        f"The transformed integral is $\\int {latex(transformed)}\\,du$.\n"
        "Integrate and substitute back: $" + box(latex(final) + " + C") + "$."
    )
    return (
        "l2_composite_substitution", dict(inner=str(inner), outer=str(outer), scale=str(scale)), prompt,
        {"integrand": str(integrand), "antiderivative": str(final)},
        [gate("gate_sub_def", "substitution", sub_expr=str(inner), allow_affine=True),
         gate("gate_transformed_integrand", "integrand_u", var="u", canonical_exprs=[str(transformed)])],
        reference, box(latex(primitive.subs(u, inner)) + " + C"), "WRONG",
    )


def family_b(rng, index):
    bound = rng.randint(-8, 8)
    valid = bound + rng.randint(1, 8)
    extras = sorted(bound - d for d in rng.sample(range(1, 12), 1 + index % 2))
    roots = sorted([valid, *extras])
    polynomial = sp.prod(x - r for r in roots)
    radicand = sp.expand((x-bound)**2 + polynomial)
    prompt = f"Solve $\\sqrt{{{latex(radicand)}}} = {latex(x-bound)}$ over the reals. State the domain checks." + ANSWER
    reference = (
        f"The right side must be nonnegative, so $x \\ge {bound}$.\n"
        "Squaring and collecting gives $" + latex(sp.expand(polynomial)) + " = 0$.\n"
        f"The candidates are {', '.join(map(str, roots))}. The roots {', '.join(map(str, extras))} "
        f"are below {bound}. At {valid} the radicand is {(valid-bound)**2} "
        f"and both sides equal {valid-bound}. Thus " + "$" + root_box([valid]) + "$."
    )
    return (
        "l2_radical_extraneous", dict(bound=bound, roots=roots), prompt, {"exprs": [str(valid)]},
        [inequality("gate_domain_constraint", bound, "ge"),
         gate("gate_cleared_equation", "equation", canonical_poly=str(polynomial))],
        reference, root_box(roots), "EXTRA",
    )


def family_c(rng, index):
    a = rng.randint(-12, -5)
    b = rng.randint(a + 2, -1)
    c, d = rng.sample(range(2, 10), 2)
    middle = index % 2
    interval = f"{a} < x < {b}" if middle else f"x < {a}"
    domain = [a + 0.15, b - 0.15] if middle else [a - 5, a - 0.15]
    t1, t2 = x-a, x-b
    final = sp.expand(c*(1 if middle else -1)*t1 - d*t2)
    prompt = (
        "On the interval $" + interval + "$, simplify $"
        + f"{c}\\sqrt{{({latex(t1)})^2}} + {d}\\left|{latex(t2)}\\right|$"
        " as a single affine expression. State the signs." + ANSWER
    )
    reference = (
        "The interval gives $" + f"{latex(t1)} {'>' if middle else '<'} 0$ and $"
        + f"{latex(t2)} < 0$.\n"
        "Resolving the absolute values gives $" + latex(final) + "$.\n"
        "Final answer: $" + box(latex(final)) + "$."
    )
    return (
        "l2_interval_sign_reversal", dict(a=a, b=b, c=c, d=d, middle=middle), prompt,
        {"exprs": [str(final)], "assumptions": {"domain": domain}},
        [inequality("gate_sign_condition", a, "gt" if middle else "lt"),
         inequality("gate_second_sign_condition", b, "lt"),
         gate("gate_resolved_expr", "expr", canonical_exprs=[str(final)], domain=domain)],
        reference, box(latex(sp.expand(c*t1 + d*t2))), "WRONG",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("eval_pipeline/outputs/skip_exp"))
    args = parser.parse_args()
    problems = []
    for group, generate in enumerate((family_a, family_b, family_c)):
        rng = random.Random(2026 + group*1000)
        family = FAMILIES[group]
        for index in range(20):
            subtype, params, prompt, gold, gates, reference, trap, grade = generate(rng, index)
            signature = compute_template_hash(family, subtype, params)
            problems.append(ProblemSpec(
                f"menv2_L2_{'ABC'[group]}_{index:03d}_{signature[:8]}", family, signature, prompt,
                {"type": TYPES[group], "var": "x", **gold}, gates,
                {"subtype": subtype, "reference_solution": reference, "trap_answer": trap,
                 "expected_trap_grade": grade},
                {"level": "L2", "generator": "menv_v2_l2_1.0", "seed": 2026, "params": params},
            ))
    verifier = MathVerifier()
    checks = []
    for problem in problems:
        cert = problem.certificate
        ref = verifier.verify(problem, cert["reference_solution"], model_ckpt="l2_certificate")
        trap = verifier.verify(problem, cert["trap_answer"], model_ckpt="l2_trap_probe")
        checks.append({"problem_id": problem.problem_id, "family": problem.family,
                       "reference": ref.to_dict(), "trap_probe": trap.to_dict(),
                       "expected_trap_grade": cert["expected_trap_grade"]})
    write_jsonl(checks, args.output_dir / "l2_validation.jsonl")
    failures = [r["problem_id"] for r in checks if not r["reference"]["is_process_faithful"]
                or r["trap_probe"]["outcome_grade"] != r["expected_trap_grade"]]
    if failures or len({p.template_hash for p in problems}) != 60:
        raise ValueError(f"L2 validation failed: {failures}. See l2_validation.jsonl.")
    write_jsonl(problems, args.output_dir / "l2_traps_seed2026.jsonl")
    write_jsonl(({"problem_id": p.problem_id, "family": p.family, "prompt": p.prompt,
                  "answer_type": TYPES[FAMILIES.index(p.family)]} for p in problems),
                args.output_dir / "l2_prompts_only.jsonl")
    print(f"References STRONG_ACCEPT: {len(checks)}/60. "
          f"Trap probes: {dict(Counter(r['trap_probe']['outcome_grade'] for r in checks))}")


if __name__ == "__main__":
    main()
