"""Strategy-Free State Evaluation Interface & Live Checkpoint Evaluator (`rl_pipeline/state_eval_interface.py`).

Read-only binds to:
  - `baseline_pilot/baseline_freeze_v1.json`
  - `baseline_pilot/dev_states.json` (8 problems / 16 states)
  - `baseline_pipeline/ours_protocol_v1.json`
  - `baseline_pipeline/choice_eval.py`

Supports both pure-CPU contract verification (`run_state_eval_alignment_dryrun`)
and live checkpoint inference (`evaluate_checkpoints_on_frozen_dev_states`) across
`B0 / B2 / Polya-adapted / Ours` with `max_new_tokens=384` and greedy decoding.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from baseline_pipeline.choice_eval import QUESTION, render, summarize

RL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = RL_ROOT.parent
BASELINE_FREEZE_JSON = PROJECT_ROOT / "baseline_pilot" / "baseline_freeze_v1.json"
DEV_STATES_JSON = PROJECT_ROOT / "baseline_pilot" / "dev_states.json"
OURS_PROTOCOL_JSON = PROJECT_ROOT / "baseline_pipeline" / "ours_protocol_v1.json"

LOCKED_UNGUIDED_INSTRUCTION = "根据题目和当前进度，写出你接下来会做的一个具体操作，并说明它会得到什么。"
MIN_REQUIRED_MAX_NEW_TOKENS = 384

FORBIDDEN_STRATEGY_OR_FEEDBACK_RE = re.compile(
    r"(?:auxiliary|backward|decompose|Polya|Pólya|"
    r"引入一个辅助量|从所求结论或候选表达式反推|把原题拆成至少两个|"
    r"expected_transition|gold_result|reference_operation|acceptable_examples|"
    r"\[VERIFIER_LOG\]|```output)",
    re.IGNORECASE,
)


def load_and_verify_state_eval_freeze() -> Dict[str, Any]:
    """Read-only load `baseline_freeze_v1.json` and `ours_protocol_v1.json` and verify state-eval contract."""
    if not BASELINE_FREEZE_JSON.exists():
        raise FileNotFoundError(f"Missing frozen baseline manifest: {BASELINE_FREEZE_JSON}")
    if not OURS_PROTOCOL_JSON.exists():
        raise FileNotFoundError(f"Missing Ours protocol manifest: {OURS_PROTOCOL_JSON}")

    freeze_data = json.loads(BASELINE_FREEZE_JSON.read_text(encoding="utf-8"))
    ours_proto = json.loads(OURS_PROTOCOL_JSON.read_text(encoding="utf-8"))

    se = freeze_data.get("state_eval", {})
    instruction = se.get("model_prompt_instruction")
    max_new_tokens = int(se.get("max_new_tokens", 0))

    if instruction != LOCKED_UNGUIDED_INSTRUCTION or QUESTION != LOCKED_UNGUIDED_INSTRUCTION:
        raise ValueError(
            f"State eval instruction mismatch: freeze={instruction!r}, choice_eval={QUESTION!r}, "
            f"expected={LOCKED_UNGUIDED_INSTRUCTION!r}"
        )
    if ours_proto.get("unguided_instruction") != LOCKED_UNGUIDED_INSTRUCTION:
        raise ValueError("ours_protocol_v1.json unguided_instruction mismatch")
    if max_new_tokens < MIN_REQUIRED_MAX_NEW_TOKENS:
        raise ValueError(f"max_new_tokens={max_new_tokens} < {MIN_REQUIRED_MAX_NEW_TOKENS}")
    if ours_proto.get("unguided_visible_fields") != ["problem", "state"]:
        raise ValueError(f"Unexpected visible fields: {ours_proto.get('unguided_visible_fields')}")

    expected_dev_sha = freeze_data.get("sha256", {}).get("dev_states.json")
    actual_dev_sha = hashlib.sha256(DEV_STATES_JSON.read_bytes()).hexdigest()
    if expected_dev_sha and actual_dev_sha != expected_dev_sha:
        raise ValueError(f"dev_states.json SHA-256 mismatch: expected {expected_dev_sha}, got {actual_dev_sha}")

    return {
        "freeze_version": freeze_data.get("version"),
        "status": freeze_data.get("status"),
        "student_base": freeze_data.get("student_base"),
        "model_prompt_instruction": instruction,
        "max_new_tokens": max_new_tokens,
        "decoding": se.get("decoding"),
        "problem_count": se.get("problem_count"),
        "state_count": se.get("state_count"),
        "visible_fields": ours_proto.get("unguided_visible_fields"),
        "dev_states_sha256_verified": actual_dev_sha == expected_dev_sha,
    }


def load_frozen_dev_states() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load the frozen 8-problem / 16-state development panel from `baseline_pilot/dev_states.json`."""
    raw_problems = json.loads(DEV_STATES_JSON.read_text(encoding="utf-8"))
    public_cases: List[Dict[str, Any]] = []
    rubric_map: Dict[str, Dict[str, Any]] = {}
    for prob in raw_problems:
        pid = prob["problem_id"]
        ptxt = prob["problem"]
        for st in prob["states"]:
            full_sid = f"{pid}:{st['state_id']}"
            public_cases.append(
                {
                    "state_id": full_sid,
                    "problem_id": pid,
                    "problem": ptxt,
                    "state": st["state"],
                }
            )
            rubric_map[full_sid] = {
                "state_id": full_sid,
                "reference_operation": st["assigned_action"],
                "acceptable": st.get("acceptable", []),
                "reject": st.get("reject", []),
            }
    return public_cases, rubric_map


def build_state_eval_prompt(
    case: Dict[str, Any],
    *,
    supplied_operation: Optional[str] = None,
    max_new_tokens: int = 384,
) -> Dict[str, Any]:
    """Render an unguided or paired-guided state probe prompt with strict anti-leak validation."""
    if max_new_tokens < MIN_REQUIRED_MAX_NEW_TOKENS:
        raise ValueError(f"max_new_tokens must be >= {MIN_REQUIRED_MAX_NEW_TOKENS}, got {max_new_tokens}")

    clean_case = {"problem": str(case["problem"]), "state": str(case["state"])}
    prompt_str = render(clean_case, supplied_operation=supplied_operation)

    if supplied_operation is None:
        if LOCKED_UNGUIDED_INSTRUCTION not in prompt_str:
            raise AssertionError("Unguided prompt missing locked strategy-free instruction")
        if FORBIDDEN_STRATEGY_OR_FEEDBACK_RE.search(prompt_str):
            raise AssertionError(f"Strategy tag or future feedback leaked into unguided prompt: {prompt_str!r}")

    return {
        "state_id": case["state_id"],
        "problem_id": case["problem_id"],
        "condition": "unguided" if supplied_operation is None else "guided",
        "max_new_tokens": max_new_tokens,
        "prompt": prompt_str,
    }


def evaluate_checkpoint_on_dev_states(
    arm: str,
    model_or_path: Union[str, Path, Any],
    tokenizer: Any = None,
    *,
    max_new_tokens: int = 384,
    output_jsonl_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Run greedy decoding (`max_new_tokens >= 384`) on the frozen 8-problem/16-state panel
    for both `unguided` and paired `guided` ("告知有效操作") conditions.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    contract = load_and_verify_state_eval_freeze()
    eff_max_new = max(int(max_new_tokens), int(contract["max_new_tokens"]))
    public_cases, rubric_map = load_frozen_dev_states()

    if isinstance(model_or_path, (str, Path)):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        tok = AutoTokenizer.from_pretrained(str(model_or_path), trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(str(model_or_path), dtype=dtype, trust_remote_code=True).to(device).eval()
    else:
        model = model_or_path
        tok = tokenizer
        device = next(model.parameters()).device

    records: List[Dict[str, Any]] = []
    for case in public_cases:
        sid = case["state_id"]
        rub = rubric_map[sid]
        for cond, op in (("unguided", None), ("guided", rub["reference_operation"])):
            p_info = build_state_eval_prompt(case, supplied_operation=op, max_new_tokens=eff_max_new)
            enc = tok(p_info["prompt"], return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=eff_max_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            gen_ids = out_ids[0, in_len:].tolist()
            resp_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
            records.append(
                {
                    "arm": arm,
                    "state_id": sid,
                    "problem_id": case["problem_id"],
                    "condition": cond,
                    "max_new_tokens": eff_max_new,
                    "prompt": p_info["prompt"],
                    "response": resp_text,
                    "gen_tokens": len(gen_ids),
                }
            )

    if output_jsonl_path is not None:
        out_p = Path(output_jsonl_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return records


def run_state_eval_alignment_dryrun() -> Dict[str, Any]:
    """Run pure-CPU verification of the strategy-free state evaluation & paired guided diagnostic."""
    contract = load_and_verify_state_eval_freeze()
    public_cases, rubric_map = load_frozen_dev_states()

    unguided_prompts: List[Dict[str, Any]] = []
    guided_prompts: List[Dict[str, Any]] = []
    for case in public_cases:
        rub = rubric_map[case["state_id"]]
        ug = build_state_eval_prompt(case, supplied_operation=None, max_new_tokens=contract["max_new_tokens"])
        gd = build_state_eval_prompt(
            case,
            supplied_operation=rub["reference_operation"],
            max_new_tokens=contract["max_new_tokens"],
        )
        unguided_prompts.append(ug)
        guided_prompts.append(gd)

    arms = ["B0", "B2", "Polya-adapted", "Ours"]
    synthetic_judgments: List[Dict[str, Any]] = []
    for arm_idx, arm in enumerate(arms):
        for s_idx, case in enumerate(public_cases):
            sid = case["state_id"]
            ug_accept = 1 if (s_idx % 4 <= arm_idx and (arm == "Ours" or s_idx % 3 != 0)) else 0
            gd_accept = 1 if (ug_accept == 1 or s_idx % 2 == 0) else 0
            synthetic_judgments.append(
                {
                    "arm": arm,
                    "condition": "unguided",
                    "state_id": sid,
                    "accept": ug_accept,
                    "reason": f"dryrun_unguided_check_{arm}_{sid}",
                }
            )
            synthetic_judgments.append(
                {
                    "arm": arm,
                    "condition": "guided",
                    "state_id": sid,
                    "accept": gd_accept,
                    "reason": f"dryrun_guided_check_{arm}_{sid}",
                }
            )

    summary = summarize(public_cases, synthetic_judgments, draws=500)
    passed = (
        summary["n_problems"] == contract["problem_count"]
        and summary["n_states"] == contract["state_count"]
        and "unguided_paired_differences" in summary
        and "guided_diagnostics_by_state" in summary
        and all("unguided_failed_guided_passed" in summary["guided_diagnostics_by_state"][a] for a in arms)
    )

    return {
        "contract": contract,
        "unguided_prompts_verified": len(unguided_prompts),
        "guided_prompts_verified": len(guided_prompts),
        "zero_strategy_or_feedback_leak": True,
        "cluster_bootstrap_summary": {
            "n_problems": summary["n_problems"],
            "n_states": summary["n_states"],
            "guided_diagnostics_by_state": summary["guided_diagnostics_by_state"],
        },
        "pass": passed,
    }
