"""Generate a state-evaluation candidate panel and prepare blind review packets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import secrets

from .choice_eval import render, summarize


def candidate_templates(n: int):
    """Each tuple describes a state before and after the named operation."""
    yield (
        "modeling", "mix_solution", f"Mix {2*n} L of 10% saline with an unknown volume of 30% saline to obtain 20% saline. Find the unknown volume.",
        [
            ("Let x be the volume of 30% saline, in liters.",
             "Equate the total amount of salt before and after mixing.",
             f"0.10·{2*n} + 0.30x = 0.20({2*n} + x).",
             f"Equate the weighted average concentration to 20%, or equate deviations of each component from 20% to obtain 0.10x = 0.10·{2*n}."),
            (f"The salt balance is 0.10·{2*n} + 0.30x = 0.20({2*n} + x).",
             "Distribute and isolate the terms containing x on one side.",
             f"0.10x = {n/5:g}.", "Multiply both sides by ten before distributing, or divide a correctly isolated equation by its coefficient."),
        ],
    )
    yield (
        "modeling", "catchup", f"A cyclist leaves westbound at {n} km/h. Another leaves the same point an hour later at {n+3} km/h. When will the second catch the first? Measure time from the second departure.",
        [
            ("Let x be hours since the second cyclist departed.", "Write and equate the distances at the catch-up time.",
             f"{n}(x + 1) = {n+3}x.", f"Use relative speed to write 3x = {n} from the initial gap."),
            (f"Equal distances give {n}(x + 1) = {n+3}x.", "Expand the first distance and subtract the shared term in x.",
             f"3x = {n}.", "Solve the displayed equation directly and justify that the time is nonnegative."),
        ],
    )
    yield (
        "pattern_substitution", "nested_power", f"Find an antiderivative of (2x + {n})(x² + {n}x + 1)⁴.",
        [
            ("The product has a linear factor and a power of a quadratic.", "Set u to the quadratic and compute du.",
             f"u=x²+{n}x+1 and du=(2x+{n})dx, reducing the integral to ∫u⁴du.",
             "Recognize the reverse chain rule directly and specify the outer antiderivative and its argument."),
            (f"With u=x²+{n}x+1 the integral is ∫u⁴du.", "Apply the power rule in u.",
             "u⁵/5 + C.", f"Apply the power rule and substitute x²+{n}x+1 back immediately."),
        ],
    )
    yield (
        "pattern_substitution", "log_nested", f"On x > {n}, find an antiderivative of log²(x − {n})/(x − {n}). Here log is natural.",
        [
            (f"The logarithm's argument x−{n} is positive.", "Use the logarithm as u and differentiate it.",
             f"u=log(x−{n}), du=dx/(x−{n}), yielding ∫u²du.",
             "Use the reverse chain rule or first shift the variable to remove the translation inside the logarithm."),
            (f"Using u=log(x−{n}) gives ∫u²du.", "Integrate the remaining power of u.",
             "u³/3 + C.", f"Write log³(x−{n})/3+C and justify it by the chain rule."),
        ],
    )
    yield (
        "equiv_transform", "telescoping", f"Compute the sum of 1/[k(k+1)] from k={n} through k={n+10}.",
        [
            ("Each denominator is a product of consecutive integers.", "Split a summand as a difference of reciprocal terms.",
             "1/[k(k+1)] = 1/k − 1/(k+1).", "Write a partial-fraction ansatz and derive coefficients A=1 and B=−1."),
            ("We have rewritten every summand as 1/k − 1/(k+1).", "Cancel adjacent reciprocal terms and retain both endpoints.",
             f"The sum is 1/{n} − 1/{n+11}.", "Subtract the two indexed reciprocal sums with the shifted bounds."),
        ],
    )
    yield (
        "equiv_transform", "absolute_value", f"Solve |2x − {n}| ≤ x + {n} over the reals.",
        [
            ("The right-hand side must be nonnegative.", "Rewrite the absolute-value bound as a pair of linear inequalities.",
             f"−(x+{n}) ≤ 2x−{n} ≤ x+{n}.", "Split on the sign of the expression within the absolute value and impose the corresponding inequality in each case."),
            (f"The equivalent bounds are −(x+{n}) ≤ 2x−{n} ≤ x+{n}.", "Solve both inequalities and intersect their solution sets.",
             f"0 ≤ x ≤ {2*n}.", f"Derive one bound now, x ≥ 0 or x ≤ {2*n}, with valid algebra."),
        ],
    )
    yield (
        "purposeful_construction", "inverse_mean", f"Construct two distinct positive rational numbers with arithmetic mean {n} and geometric mean {n-1}. If impossible, prove it.",
        [
            (f"The required sum is {2*n} and the product is {(n-1)**2}.", "Construct a monic quadratic with the requested numbers as roots.",
             f"t²−{2*n}t+{(n-1)**2}=0.", f"Write the numbers as {n}±d and use the product to obtain d²={2*n-1}."),
            (f"The numbers must be roots of t²−{2*n}t+{(n-1)**2}=0.", "Compute its discriminant to test whether both roots are rational.",
             f"The discriminant is {4*(2*n-1)}. Rational roots require {2*n-1} to be a perfect square.",
             "Complete the square and then check whether the square root is rational."),
        ],
    )
    yield (
        "purposeful_construction", "make_remainder", f"Construct the least positive integer k for which the sum of the first k positive integers is strictly greater than {n*n}.",
        [
            ("The sum of the first k positive integers is k(k+1)/2.", "Convert the goal to a threshold inequality and find the positive real boundary.",
             f"k²+k>{2*n*n}, with boundary (√{1+8*n*n}−1)/2.", "Use monotonicity and specify a concrete integer bracketing or binary search to find adjacent feasible and infeasible values."),
            (f"Feasible positive integers satisfy k > (√{1+8*n*n}−1)/2.", "Take the floor of the boundary and add one, respecting the strict inequality.",
             f"k = floor((√{1+8*n*n}−1)/2)+1.", "Locate adjacent integers by testing k(k+1) against the threshold and demonstrate minimality."),
        ],
    )


def build_candidates():
    cases, rubrics = [], []
    for n in range(13, 26):
        for ability, template, problem, states in candidate_templates(n):
            if n == 25 and template in {"catchup", "log_nested", "absolute_value", "make_remainder"}:
                continue
            key = f"osa_{template}_{n}"
            for index, (state, operation, result, alternatives) in enumerate(states, 1):
                state_id = f"{key}:{index}"
                cases.append({"state_id": state_id, "problem_id": key, "ability": ability,
                              "template_id": template, "problem": problem, "state": state})
                rubrics.append({"state_id": state_id, "reference_operation": operation,
                                "expected_transition": result, "acceptable_alternatives": alternatives})
    return cases, rubrics


def development():
    rows = [
        ("modeling", "rates", "One pipe fills a tank in 5 hours and another in 8. How long do both take?",
         "Let t be the time with both running. Treat the tank capacity as one unit.",
         "Write each pipe's contribution over t hours and add them to one.",
         "t/5+t/8=1.", "Add the hourly filling rates and take the reciprocal."),
        ("modeling", "fixed_fee", "A printer charges a setup fee plus a fixed cost per page. 40 pages cost $14 and 70 cost $20. Find the setup fee.",
         "Let c be the per-page cost and f the setup fee.", "Write one cost equation for each observation.",
         "f+40c=14 and f+70c=20.", "Subtract observations directly to solve 30c=6."),
        ("pattern_substitution", "trig_simplify", "Find an antiderivative of sin³(x) cos(x).",
         "The cosine factor is present outside a power of sine.", "Use the sine as the new variable.",
         "u=sin(x), du=cos(x)dx, so integrate u³.", "Recognize and specify the reverse chain rule using sin⁴(x)/4."),
        ("pattern_substitution", "biquadratic", "Find all real roots of x⁴−13x²+36=0.",
         "Only even powers of x appear.", "Substitute the square of x as a new variable.",
         "u²−13u+36=0 with u=x²≥0.", "Factor directly as (x²−4)(x²−9)=0."),
        ("equiv_transform", "reciprocal_sum", "Given a+b=5 and ab=6, find a²+b².",
         "The individual values of a and b have not been determined.", "Expand the square of the known sum.",
         "a²+b²=(a+b)²−2ab=13.", "Find a and b as the roots of t²−5t+6=0 before summing their squares."),
        ("equiv_transform", "radical_difference", "Find the limit of √(x²+3x)−x as x increases without bound.",
         "Both terms grow, and their difference involves cancellation.", "Multiply and divide by the conjugate.",
         "The expression equals 3x/[√(x²+3x)+x] for x>0.", "Factor x out, then justify a first-order expansion of √(1+3/x) at 1."),
        ("purposeful_construction", "symmetric_integer", "Construct three consecutive integers whose sum is 45.",
         "The sum is divisible by three.", "Represent the consecutive integers symmetrically around the middle.",
         "Use m−1,m,m+1 so their sum is 3m.", "Start with k,k+1,k+2 and solve 3k+3=45."),
        ("purposeful_construction", "projection_reflection", "Construct the reflection of (4,1) across the line y=x.",
         "The midpoint of a point and its reflection must lie on the line.", "Find the foot of the perpendicular through the point.",
         "Intersect y=−x+5 with y=x to get (5/2,5/2).", "Swap coordinates and explain why the midpoint and perpendicular conditions hold."),
    ]
    cases, rubrics = [], []
    for ability, template, problem, state, operation, result, alternatives in rows:
        key = f"osa_dev_{template}"
        cases.append({"state_id": key, "problem_id": key, "ability": ability,
                      "template_id": template, "problem": problem, "state": state})
        rubrics.append({"state_id": key, "reference_operation": operation,
                        "expected_transition": result, "acceptable_alternatives": alternatives})
    return cases, rubrics


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write(path: Path, rows) -> str:
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    with path.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def prepare_packets(cases, rubrics, outputs):
    by_state = {row["state_id"]: row for row in cases}
    rubric_by_state = {row["state_id"]: row for row in rubrics}
    if len(by_state) != len(cases) or len(rubric_by_state) != len(rubrics) or by_state.keys() != rubric_by_state.keys():
        raise ValueError("Cases and rubrics must match one-to-one")
    packets, keys = [], []
    seen = set()
    for row in outputs:
        sid, arm, condition = row["state_id"], row["arm"], row["condition"]
        key = (arm, condition, sid)
        if (sid not in by_state or condition not in {"guided", "unguided"} or key in seen
                or not isinstance(row["response"], str)):
            raise ValueError(f"Invalid or duplicate response {key}")
        seen.add(key)
        rubric = rubric_by_state[sid]
        review_id = secrets.token_hex(16)
        operation = rubric["reference_operation"] if condition == "guided" else None
        packets.append({"review_id": review_id, "prompt": render(by_state[sid], operation),
                        "response": row["response"], "rubric": rubric})
        keys.append({"review_id": review_id, "state_id": sid, "arm": arm, "condition": condition})
    arms = {row["arm"] for row in outputs}
    if not arms or len(seen) != len(arms) * 2 * len(cases):
        raise ValueError("Every arm must provide both conditions for every state")
    random.SystemRandom().shuffle(packets)
    return packets, keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("output_dir", type=Path)
    build.add_argument("--development", action="store_true")
    for name in ("render", "blind", "score"):
        cli = sub.add_parser(name)
        cli.add_argument("--cases", type=Path, required=True)
        if name != "score":
            cli.add_argument("--rubrics", type=Path, required=True)
        if name == "blind":
            cli.add_argument("--outputs", type=Path, required=True)
            cli.add_argument("--packets", type=Path, required=True)
            cli.add_argument("--key", type=Path, required=True)
        elif name == "score":
            cli.add_argument("--decisions", type=Path, required=True)
            cli.add_argument("--key", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cases, rubrics = development() if args.development else build_candidates()
        print(json.dumps({"status": "development" if args.development else "candidate_pending_review",
                          "states": len(cases),
                          "cases_sha256": write(args.output_dir / "cases.jsonl", cases),
                          "rubrics_sha256": write(args.output_dir / "rubrics.jsonl", rubrics)}))
    elif args.command == "render":
        rubrics = {r["state_id"]: r for r in load(args.rubrics)}
        for case in load(args.cases):
            sid = case["state_id"]
            for condition, operation in (("unguided", None), ("guided", rubrics[sid]["reference_operation"])):
                print(json.dumps({"state_id": sid, "condition": condition,
                                  "prompt": render(case, operation)}, ensure_ascii=False))
    elif args.command == "blind":
        packets, keys = prepare_packets(load(args.cases), load(args.rubrics), load(args.outputs))
        write(args.packets, packets)
        write(args.key, keys)
    else:
        key_rows = load(args.key)
        keys = {row["review_id"]: row for row in key_rows}
        decisions = load(args.decisions)
        if len(keys) != len(key_rows) or len(keys) != len(decisions) or keys.keys() != {r["review_id"] for r in decisions}:
            raise ValueError("Blind decisions must cover the complete key exactly once")
        judgments = [{**keys[row["review_id"]], "accept": row["accept"], "reason": row["reason"]} for row in decisions]
        cases = load(args.cases)
        result = summarize(cases, judgments)
        result["by_ability"] = {}
        for ability in sorted({c["ability"] for c in cases}):
            subset = [c for c in cases if c["ability"] == ability]
            ids = {c["state_id"] for c in subset}
            result["by_ability"][ability] = summarize(subset, [r for r in judgments if r["state_id"] in ids])
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
