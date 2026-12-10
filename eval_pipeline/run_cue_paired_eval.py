"""Run paired Qwen3-1.7B-Base continuations on the validated L2 traps."""

import argparse
import json
import math
import os
from pathlib import Path

from eval_pipeline.run_b0_eval import summarize_budget_records
from eval_pipeline.select_cue_labelfree import SEED, TEMPERATURE, TOP_P, generate, open_engine
from menv_v2.schemas import ProblemSpec, read_jsonl, write_jsonl
from menv_v2.verifier import MathVerifier

STRUCTURED = "Step 1 (Check domain constraints / substitution setup):"
BUDGETS = (1024, 2048)


def mcnemar(base, treatment, predicate):
    if base.keys() != treatment.keys():
        raise ValueError("McNemar requires identical problem IDs across arms")
    rescued = sorted(pid for pid in base if not predicate(base[pid]) and predicate(treatment[pid]))
    regressed = sorted(pid for pid in base if predicate(base[pid]) and not predicate(treatment[pid]))
    discordant = len(rescued) + len(regressed)
    tail = sum(math.comb(discordant, k) for k in range(min(len(rescued), len(regressed))+1))
    return {"n_pairs": len(base), "rescued": len(rescued), "regressed": len(regressed),
            "p_value": min(1.0, 2 * tail / 2**discordant),
            "rescued_ids": rescued, "regressed_ids": regressed}


def compare(records, calibration_ids):
    tests = {
        "EQUIV": lambda row: row.outcome_grade == "EQUIV",
        "STRONG_ACCEPT": lambda row: row.decision == "STRONG_ACCEPT",
        "avoid_EXTRA_or_WRONG": lambda row: row.outcome_grade not in {"EXTRA", "WRONG"},
    }
    contrasts = []
    for budget in BUDGETS:
        for control in ("B0_raw", "B0_auto_cue"):
            base = records[budget, control]
            treatment = records[budget, "B0_structured_cue"]
            for cohort, ids in (("all_60", set(base)), ("holdout_45", set(base)-calibration_ids)):
                a = {pid: base[pid] for pid in ids}
                b = {pid: treatment[pid] for pid in ids}
                for metric, predicate in tests.items():
                    contrasts.append({"budget": budget, "control": control, "cohort": cohort,
                                      "metric": metric, **mcnemar(a, b, predicate)})
    return contrasts


def render(report):
    lines = [
        "# L2 Taking-a-Cue 配对实验", "",
        f"模型 Qwen3-1.7B-Base，GPU {report['physical_gpu_index']}，"
        f"自动 Cue {report['auto_best_cue']}。前缀和续写共同计入生成预算。", "",
        "| 预算 | 实验臂 | N | EQUIV | STRONG | SOFT | EXTRA | PARTIAL | WRONG | INFRA | P50 | P90 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["summaries"]:
        grades = s["grade_distribution"]
        lines.append(
            f"| {s['budget']} | {s['arm']} | {s['total']} | {s['equiv_count']} | "
            f"{s['process_faithful_count']} | {s['soft_accept_count']} | {grades['EXTRA']['count']} | "
            f"{grades['PARTIAL']['count']} | {grades['WRONG']['count']} | "
            f"{s['decision_distribution']['INFRA_REJECT']['count']} | {s['P50_tokens']} | {s['P90_tokens']} |"
        )
    lines += ["", "## 双侧精确 McNemar", "",
              "对 EQUIV，救回指原先非等价、干预后等价。对 avoid_EXTRA_or_WRONG，"
              "救回表示离开这两个错误档，也可能流向格式失败等其他档。", "",
              "| 预算 | 对照臂 | 样本 | 指标 | 救回 | 退化 | p |", "|---:|---|---|---|---:|---:|---:|"]
    for c in report["mcnemar"]:
        lines.append(f"| {c['budget']} | {c['control']} | {c['cohort']} | {c['metric']} | "
                     f"{c['rescued']} | {c['regressed']} | {c['p_value']:.4g} |")
    lines += ["", "主分析使用全部 60 题，另列未参与 Cue 校准的 45 题。"
              "p 值为未做多重比较校正的双侧值。同预算设计控制长度上限，"
              "各臂实际用量以表中观测为准。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir
    selection = json.loads((output_dir / "cue_selection.json").read_text(encoding="utf-8"))
    problems = read_jsonl(args.dataset_path, cls=ProblemSpec)
    problem_map = {p.problem_id: p for p in problems}
    calibration_ids = set(selection["calibration_ids"])
    if len(problems) != 60 or len(problem_map) != 60 or len(calibration_ids) != 15 or not calibration_ids <= problem_map.keys():
        raise ValueError("Expected 60 distinct L2 problems and 15 known calibration IDs")
    prompt_rows = [{"problem_id": p.problem_id, "family": p.family, "prompt": p.prompt} for p in problems]
    arms = {"B0_raw": "", "B0_auto_cue": selection["auto_best_cue"], "B0_structured_cue": STRUCTURED}
    engine = open_engine(args.model_path)
    generation_files = {}
    for budget in BUDGETS:
        for arm, cue in arms.items():
            print(f"Generating {arm}, budget={budget}, N=60", flush=True)
            path = output_dir / f"l2_{arm}_budget{budget}_raw.jsonl"
            write_jsonl(generate(engine, prompt_rows, cue, budget), path)
            generation_files[budget, arm] = path

    verifier = MathVerifier()
    records = {}
    summaries = []
    family_summaries = []
    for (budget, arm), path in generation_files.items():
        verified = []
        records[budget, arm] = budget_records = {}
        for row in read_jsonl(path):
            pid = row["problem_id"]
            if row["gen_tokens"] > budget or pid in budget_records:
                raise ValueError(f"Invalid generated row for {arm}/{budget}/{pid}")
            rec = verifier.verify(
                problem_map[pid], row["raw_output"], model_ckpt="Qwen3-1.7B-Base", seed=SEED,
                max_tokens=budget, gen_tokens=row["gen_tokens"], stop_reason=row["stop_reason"],
            )
            budget_records[pid] = rec
            verified.append({**row, "max_tokens": budget, "arm": arm, "seed": SEED,
                             "temperature": TEMPERATURE, "top_p": TOP_P, "verification_record": rec.to_dict()})
        if len(budget_records) != 60:
            raise ValueError(f"Expected 60 unique samples for {arm}/{budget}")
        write_jsonl(verified, output_dir / f"l2_{arm}_budget{budget}.jsonl")
        summaries.append({"arm": arm, **summarize_budget_records(list(budget_records.values()), budget)})
        for family in sorted({problem.family for problem in problems}):
            subset = [record for pid, record in budget_records.items() if problem_map[pid].family == family]
            family_summaries.append({"arm": arm, "family": family, **summarize_budget_records(subset, budget)})

    report = {"model": "Qwen3-1.7B-Base", "backend": "vllm", "verifier_version": verifier.version,
              "gpu_ids": os.environ["CUDA_VISIBLE_DEVICES"], "physical_gpu_index": os.environ.get("SKIP_EXP_GPU_INDEX"),
              "gpu_uuid": os.environ.get("SKIP_EXP_GPU_UUID"),
              "auto_best_cue": selection["auto_best_cue"], "seed": SEED, "temperature": TEMPERATURE,
              "top_p": TOP_P, "summaries": summaries, "family_summaries": family_summaries,
              "mcnemar": compare(records, calibration_ids)}
    (output_dir / "l2_cue_paired_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "l2_cue_paired_report.md").write_text(render(report), encoding="utf-8")
    print("Saved paired L2 summaries", flush=True)


if __name__ == "__main__":
    main()
