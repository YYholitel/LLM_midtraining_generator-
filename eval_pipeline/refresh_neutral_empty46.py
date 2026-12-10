"""Apply the audited 46-item neutral EMPTY correction to the frozen repair funnel."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from eval_pipeline import run_repair_funnel as funnel
from eval_pipeline.build_reusable_repair_eval import EVAL_NAME, TRAIN_NAME
from menv_v2 import verifier

base = funnel.base
ROOT, OUT = funnel.ROOT, funnel.OUT
PATCH = ROOT / "neutral_empty46"
REFERENCE_COMMIT = "fe5a8017a59667763af0f82bb4ea6f4221400da8"


def read(path):
    return base.read_rows(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replace_rows(original, replacements, *, samples=False):
    key = (lambda row: (row["problem_id"], row["sample_index"])) if samples else (
        lambda row: row["problem_id"]
    )
    by_key = {key(row): row for row in replacements}
    if len(by_key) != len(replacements) or not by_key.keys() <= {key(row) for row in original}:
        raise ValueError("Replacement includes a duplicate or unknown row")
    return [by_key.get(key(row), row) for row in original]


def apply():
    original_meta = base.index_rows(read(base.RUN_DIR / "repair_input_metadata.jsonl"))
    ids = {pid for pid, row in original_meta.items() if row["diagnostic_reason"] == "recheck_empty_set"}
    prompts = base.index_rows(funnel.public_rows(PATCH / "prompts.jsonl"))
    selected = base.index_rows(read(PATCH / "selected.jsonl"))
    candidates = read(PATCH / "scored.jsonl")
    manifest = read_json(PATCH / "manifest.json")
    score = read_json(PATCH / "scoring.json")
    if (len(ids) != 46 or set(prompts) != ids or set(selected) != ids or manifest["rows"] != 46
            or manifest["k"] != 4 or manifest["model"] != funnel.SMALL or any(manifest["worker_exit_codes"])
            or not 1 <= len(manifest["gpus"]) <= 4 or manifest["prompt_sha256"] != base.file_sha(PATCH / "prompts.jsonl")
            or score["n_scored"] != 184 or score["accepted"] != 46
            or score["dataset_sha256"] != base.file_sha(base.DATASET_PATH)
            or score["verifier_sha256"] != base.file_sha(Path(verifier.__file__))
            or Counter((row["problem_id"], row["sample_index"]) for row in candidates)
            != Counter((pid, k) for pid in ids for k in range(4))):
        raise ValueError("Neutral correction must match the scoped 46×4 completed frozen-verifier run")
    for pid, row in selected.items():
        expected_prompt = prompts[pid]["repair_prompt"]
        neutral_check = f"\n\nCheck: {funnel.HINTS['recheck_empty_set']}\n\nSolution:\n{base.CUE}"
        if (row["accept"] is not True or row["reject_tag"] != "NONE" or row["model"] != funnel.SMALL
                or base.FAMILIES[row["family"]] != "B" or row["repair_prompt"] != expected_prompt
                or not expected_prompt.endswith(neutral_check)):
            raise ValueError(f"Invalid neutral selected row: {pid}")

    previous_all = read(ROOT / "clean_all.jsonl")
    for row in previous_all:
        pid = row["problem_id"]
        if pid in ids and row["repair_prompt"].split("\n\nCheck:", 1)[0] != prompts[pid]["repair_prompt"].split(
            "\n\nCheck:", 1
        )[0]:
            raise ValueError(f"Neutral prompt changed the actual question: {pid}")
    pilot_rows = read(ROOT / "clean_pilot.jsonl")
    pilot_ids = {r["problem_id"] for r in pilot_rows} & ids
    if len(pilot_ids) != 3:
        raise ValueError("Unexpected neutral prompt overlap with the pilot")
    stable_pilot_large = read(ROOT / "pilot_large" / "selected.jsonl")
    if {r["problem_id"] for r in stable_pilot_large} & ids:
        raise ValueError("This correction does not cover a prior pilot fallback")
    full_small = replace_rows(read(ROOT / "full_small" / "selected.jsonl"), list(selected.values()))
    full_large = [row for row in read(ROOT / "full_large" / "selected.jsonl") if row["problem_id"] not in ids]
    corrected = base.index_rows(funnel.combined(full_small, full_large))
    combined_before = read(ROOT / "full_funnel_verified.jsonl")
    final = replace_rows(combined_before, [{
        **corrected[pid], "repaired_model": corrected[pid]["model"],
        "repaired_accept": corrected[pid]["accept"], "repaired_reject_tag": corrected[pid]["reject_tag"],
        "repaired_outcome_grade": corrected[pid]["outcome_grade"],
        "orig_reject_tag": original_meta[pid]["orig_reject_tag"], "orig_outcome_grade": original_meta[pid]["orig_outcome_grade"],
    } for pid in sorted(ids)])

    def update_split(path):
        rows = read(path)
        fields = ("repair_prompt", "repaired_output", "repaired_accept", "repaired_reject_tag",
                  "repaired_model", "sample_index", "gen_tokens")
        by_id = base.index_rows(final)
        return [{**row, **{key: by_id[row["problem_id"]][key] for key in fields}}
                if row["problem_id"] in ids else row for row in rows]

    holdout, train = update_split(OUT / EVAL_NAME), update_split(OUT / TRAIN_NAME)
    holdout_ids, train_ids = set(base.index_rows(holdout)), set(base.index_rows(train))
    if (len(holdout) != 241 or len(train) != 724 or len(holdout_ids & ids) != 9 or len(train_ids & ids) != 37
            or {r["template_hash"] for r in holdout} & {r["template_hash"] for r in train}
            or holdout_ids | train_ids != {r["problem_id"] for r in final if r["accept"]}
            or holdout_ids != set(base.index_rows(read(OUT / "b0_repaired_budget2048.jsonl")))):
        raise ValueError("Neutral correction cannot change the frozen split membership or baseline cohort")
    clean_all = replace_rows(previous_all, list(prompts.values()))
    clean_pilot = replace_rows(pilot_rows, [prompts[pid] for pid in sorted(pilot_ids)])
    pilot_small = replace_rows(read(ROOT / "pilot_small" / "selected.jsonl"), [selected[pid] for pid in sorted(pilot_ids)])
    funnel.combined(pilot_small, stable_pilot_large)
    pure_rows = base.index_rows(clean_all)
    datasets = {
        ROOT / "clean_all.jsonl": clean_all,
        ROOT / "clean_pilot.jsonl": clean_pilot,
        ROOT / "full_small" / "selected.jsonl": full_small,
        ROOT / "full_small" / "scored.jsonl": replace_rows(read(ROOT / "full_small" / "scored.jsonl"), candidates, samples=True),
        ROOT / "full_small" / "unrecovered.jsonl": [pure_rows[row["problem_id"]] for row in full_small if not row["accept"]],
        ROOT / "full_large" / "selected.jsonl": full_large,
        ROOT / "full_large" / "scored.jsonl": [r for r in read(ROOT / "full_large" / "scored.jsonl") if r["problem_id"] not in ids],
        ROOT / "pilot_small" / "selected.jsonl": pilot_small,
        ROOT / "pilot_small_selected.jsonl": pilot_small,
        ROOT / "pilot_small" / "scored.jsonl": replace_rows(
            read(ROOT / "pilot_small" / "scored.jsonl"), [r for r in candidates if r["problem_id"] in pilot_ids], samples=True
        ),
        ROOT / "full_funnel_verified.jsonl": final,
        OUT / EVAL_NAME: holdout,
        OUT / TRAIN_NAME: train,
    }
    changed = []
    for path, rows in datasets.items():
        if read(path) != rows:
            base.write_rows(path, rows)
            changed.append(str(path.relative_to(OUT)).replace("\\", "/"))

    protocol_path = ROOT / "protocol.json"
    protocol = read_json(protocol_path)
    protocol.setdefault("reference_prompt_packet_sha256", protocol["prompt_packet_sha256"])
    protocol["prompt_packet_sha256"] = {
        name: base.file_sha(ROOT / name) for name in ("clean_all.jsonl", "clean_pilot.jsonl")
    }
    protocol["neutral_prompt_correction"] = "neutral_empty46/refresh.json"
    base.write_json(protocol_path, protocol)
    accepted_by_model = dict(Counter(r["model"] for r in final if r["accept"]))
    patch_summary_path = PATCH / "refresh.json"
    if patch_summary_path.exists() and not changed:
        changed = read_json(patch_summary_path)["refreshed_artifacts"]
    base.write_json(patch_summary_path, {
        "reference_commit": REFERENCE_COMMIT,
        "prompt": funnel.HINTS["recheck_empty_set"],
        "rerun_rows": len(ids), "rerun_accept": len(selected), "pilot_rows": len(pilot_ids),
        "holdout_rows": len(holdout_ids & ids), "train_rows": len(train_ids & ids),
        "gpu_ids": [g["id"] for g in manifest["gpus"]], "inference_sec": manifest["elapsed_sec"],
        "score_sec": score["elapsed_sec"], "accepted_by_model": accepted_by_model,
        "refreshed_artifacts": changed,
    })
    if funnel.pilot_report(SimpleNamespace(run_dir=ROOT)):
        raise ValueError("The corrected pilot did not pass the original gate")
    funnel.write_funnel_report(ROOT, OUT, final, holdout, train, read_json(OUT / "b0_repaired_summary.json"))
    historical = OUT / "repair_and_reusable_eval_report.md"
    text = historical.read_text(encoding="utf-8")
    note = (
        "> 历史探索运行。此版 Family B 的 EMPTY 提示包含实根存在性信息。"
        "中性提示的可引用恢复率见 [修复漏斗 v2 勘误](repair_funnel_v2_report.md)。\n\n"
    )
    if note not in text:
        heading, rest = text.split("\n\n", 1)
        historical.write_text(heading + "\n\n" + note + rest, encoding="utf-8")
    print(f"Neutral correction complete: 46/46, full accepted_by_model={accepted_by_model}")


if __name__ == "__main__":
    apply()
