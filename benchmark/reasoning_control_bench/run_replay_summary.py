"""CPU-only verifier & summary printer for bundled L4 Equal-Budget Allocation & LOFO Retry Replay.

Reads data/replay/summary.json (7,584 scored candidate solutions across 5 models) and
data/replay/transfer.json (3,000 problems across 3 families under 5-fold hash CV vs. LOFO family transfer)
and prints clean Markdown summary tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def format_replay_report(replay_dir: Path) -> str:
    s_path = replay_dir / "summary.json"
    t_path = replay_dir / "transfer.json"
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    transfer = json.loads(t_path.read_text(encoding="utf-8"))

    lines: list[str] = [
        "# L4 Downstream Replay Summary (Frozen Equal-Budget Allocation & LOFO Transfer)",
        "",
        "## 1. Equal-Budget Test-Time Compute Allocation (50% Extra Budget, 512 Permutations)",
        "",
        "| Panel / Model | N | Initial-4 | Uniform | Margin (Within-Problem) | Adaptive | Full-8 | Adaptive - Uniform (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel_name, models in summary.get("panels", {}).items():
        for model_name, data in models.items():
            b50 = data["budgets"]["50"]
            p = data["paired"].get("adaptive-uniform", {})
            ci = p.get("ci95", [0.0, 0.0])
            lines.append(
                f"| {panel_name} / {model_name} | {data['n']} | "
                f"{100*b50['initial4']['accuracy']:.2f}% | "
                f"{100*b50['uniform']['accuracy']:.2f}% | "
                f"{100*b50['margin']['accuracy']:.2f}% | "
                f"{100*b50['adaptive']['accuracy']:.2f}% | "
                f"{100*b50['full8']['accuracy']:.2f}% | "
                f"{p.get('pp', 0.0):+.2f} pp [{ci[0]:+.2f}, {ci[1]:+.2f}] |"
            )

    lines.extend(
        [
            "",
            "## 2. Single-Attempt Retry Transfer (3,000 Problems, +10% Token Cap: In-Family Hash CV vs. Unseen-Family LOFO)",
            "",
            "| Split | Policy | Retries | Fix | Harm | Net Gain | Extra Tokens |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for split_key, split_label in (("hash", "5-Fold Hash (In-Family)"), ("family", "LOFO (Unseen Family)")):
        tot = transfer[split_key]["total"]
        for pol in ("ranked", "length", "no_box", "random"):
            r = tot[pol]
            lines.append(
                f"| {split_label} | `{pol}` | {r['retries']:.1f} | {r['fix']:.1f} | "
                f"{r['harm']:.1f} | {r['net']:+.1f} | {r['extra_tokens']:.0f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Print frozen L4 replay tables from data/replay/")
    ap.add_argument("--replay-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "replay")
    args = ap.parse_args()
    print(format_replay_report(args.replay_dir))


if __name__ == "__main__":
    main()
