"""Step 3D.4: Pure-CPU End-to-End Mock Integration & 4 Hard Checks Self-Test (`corpus_v1/test_step3d_mock.py`).

Run via:
    python -m corpus_v1.test_step3d_mock

Executes full Step 3D pipeline under `$MIDTRAIN_DATA_ROOT` (`corpus_v1/outputs/mock_data_root`):
  1. `ingest_replay_stream(--mock)` -> `raw_pools/branch_replay/`
  2. `generate_h20_pools(--mock)`   -> `raw_pools/branch_*`, `b2_native`, `rl_prompts/`, `generation_cost_report.json`
  3. `build_all_pilot_shards`       -> `packed_shards/{b1_general_dryrun, b2_native_dryrun, ours_corpus1_dryrun}`
  4. Asserts all 4 Hard Checks (including Parquet `loss_mask == 0` reverse-decode 100% precision
     and `EpochOverfitGateError` interception unit test).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

from .build_pilot_shards import build_all_pilot_shards
from .decontaminate import Decontaminator
from .generate_h20_pools import MATH_HOLDOUT_241_PATH, generate_h20_pools
from .ingest_replay import DEFAULT_MOCK_DATA_ROOT, ingest_replay_stream
from .pack_shards import EpochOverfitGateError, build_packed_corpus
from .schema import CorpusRecord


def test_epoch_overfit_gate_interception() -> Dict[str, Any]:
    """Unit test for Hard Check 4: Verify production mode aborts on multi-epoch oversampling."""
    tiny_pool = [
        CorpusRecord(
            doc_id=f"tiny_replay_{i}",
            source="unit_test",
            domain="replay_test",
            branch="branch_replay",
            difficulty=0.4,
            template_hash=f"tiny_th_{i}",
            sha256="",
            token_len=0,
            text=f"Short replay document #{i} with approximately twenty tokens for epoch gate unit testing.",
        )
        for i in range(10)
    ]
    caught_replay = False
    replay_err_msg = ""
    try:
        build_packed_corpus(
            tiny_pool,
            output_dir=DEFAULT_MOCK_DATA_ROOT / "outputs" / "_tmp_epoch_test",
            total_token_budget=50_000,
            replay_ratio=1.0,
            custom_branch_ratios={"branch_replay": 1.0},
            enforce_epoch_gate=True,
        )
    except EpochOverfitGateError as exc:
        caught_replay = True
        replay_err_msg = str(exc)

    tiny_synth = [
        CorpusRecord(
            doc_id=f"tiny_solve_{i}",
            source="unit_test",
            domain="math",
            branch="branch_solve",
            difficulty=0.5,
            template_hash=f"tiny_solve_th_{i}",
            sha256="",
            token_len=0,
            text=f"Short synthetic solve document #{i} for testing the 2.0 epoch cap.",
        )
        for i in range(10)
    ]
    caught_synth = False
    synth_err_msg = ""
    try:
        build_packed_corpus(
            tiny_synth,
            output_dir=DEFAULT_MOCK_DATA_ROOT / "outputs" / "_tmp_epoch_test_synth",
            total_token_budget=50_000,
            replay_ratio=0.0,
            custom_branch_ratios={"branch_solve": 1.0},
            enforce_epoch_gate=True,
        )
    except EpochOverfitGateError as exc:
        caught_synth = True
        synth_err_msg = str(exc)

    assert caught_replay, "Hard Check 4 failed to intercept replay effective_epochs > 1.0"
    assert caught_synth, "Hard Check 4 failed to intercept synthetic effective_epochs > 2.0"
    return {
        "replay_over_1_0_intercepted": caught_replay,
        "synthetic_over_2_0_intercepted": caught_synth,
        "sample_replay_error": replay_err_msg,
        "sample_synthetic_error": synth_err_msg,
        "pass": True,
    }


def test_13gram_alert_trigger() -> Dict[str, Any]:
    """Unit test for Hard Check 2: Verify >5% family interception triggers `high_interception_alerts`."""
    decon = Decontaminator(ngram_size=13, family_alert_threshold=0.05)
    decon.register_blacklist_jsonl(MATH_HOLDOUT_241_PATH, source_name="math_holdout_241")
    first_holdout = json.loads(MATH_HOLDOUT_241_PATH.read_text(encoding="utf-8").splitlines()[0])

    recs = [
        CorpusRecord(
            doc_id="leak_trigger_0",
            source="test",
            domain="math_alert_test_family",
            branch="branch_solve",
            difficulty=0.5,
            template_hash=first_holdout["template_hash"],
            sha256="",
            token_len=0,
            text="Leaked item",
        )
    ] + [
        CorpusRecord(
            doc_id=f"clean_trigger_{i}",
            source="test",
            domain="math_alert_test_family",
            branch="branch_solve",
            difficulty=0.5,
            template_hash=f"clean_th_{i}",
            sha256="",
            token_len=0,
            text=f"Clean independent math problem #{i} with parameter {1000 + i * 37}.",
        )
        for i in range(9)
    ]
    _, rep = decon.filter_and_audit(recs)
    assert len(rep["high_interception_alerts"]) == 1, "Expected >5% alert to trigger on 10% contaminated family"
    return {
        "alert_triggered_on_10pct_family": True,
        "alert_detail": rep["high_interception_alerts"][0],
        "pass": True,
    }


def run_step3d_mock_suite() -> Dict[str, Any]:
    t0 = time.perf_counter()
    data_root = DEFAULT_MOCK_DATA_ROOT.resolve()
    os.environ["MIDTRAIN_DATA_ROOT"] = str(data_root)

    # 1. Stream Mock General Replay (300k tokens so 250k B1 100% replay stays <= 1.0 epoch!)
    replay_manifest = ingest_replay_stream(
        data_root=data_root,
        target_tokens=300_000,
        docs_per_shard=2000,
        mock=True,
    )

    # 2. Generate Synthetic Branch Pools, b2_native, rl_prompts & generation_cost_report
    # Scale mock counts so every synthetic branch has enough tokens to keep effective_epochs <= 2.0 at 250k budget
    pool_report = generate_h20_pools(
        data_root=data_root,
        math_per_family=65,
        graph_count=70,
        automaton_count=70,
        rl_per_domain=25,
        symbolic_difficulty=0.10,
        fast_pilot=False,
        mock=True,
    )

    # 3. Build all 3 Baselines (`b1_general_dryrun`, `b2_native_dryrun`, `ours_corpus1_dryrun`)
    # with strict production `enforce_epoch_gate=True`!
    shards_report = build_all_pilot_shards(
        data_root=data_root,
        budget_tag="dryrun",
        replay_ratio=0.30,
        seq_len=4096,
        fast_pilot=False,
        enforce_epoch_gate=True,
        seed=42,
    )

    # 4. Run adversarial unit tests for Hard Check 2 (>5% alert) and Hard Check 4 (EpochOverfitGateError)
    hc2_unit = test_13gram_alert_trigger()
    hc4_unit = test_epoch_overfit_gate_interception()

    # Assertions across the entire Step 3D suite
    hc = shards_report["hard_checks"]
    assert hc["hard_check_1_same_substrate_fairness"]["pass"] is True
    assert hc["hard_check_2_13gram_anti_false_kill"]["pass"] is True
    assert hc["hard_check_3_env_obs_loss_mask_reverse_decode"]["pass"] is True
    assert hc["hard_check_4_anti_multi_epoch_overfit"]["pass"] is True
    assert pool_report["rl_prompts_audit"]["zero_overlap_verified"] is True
    assert hc2_unit["pass"] is True
    assert hc4_unit["pass"] is True

    # Verify Patch 1: step_origin & env_feedback_events
    step_origins = pool_report.get("step_origin_distribution", {})
    assert set(step_origins.keys()) == {"model_initiated", "prompt_guided", "env_triggered"}, step_origins
    assert pool_report.get("total_env_feedback_events", 0) > 0

    # Verify Patch 2: polya_adapted shares identical Replay and Graph/Automaton with b2_native & ours_corpus1
    polya_info = shards_report["baselines"]["polya_adapted_dryrun"]
    assert polya_info["shared_replay_identical"] is True
    assert polya_info["shared_symbolic_identical"] is True
    assert polya_info["only_math_replaced"] is True

    elapsed = round(time.perf_counter() - t0, 3)
    final_report = {
        "overall_pass": True,
        "elapsed_sec": elapsed,
        "data_root": str(data_root),
        "replay_ingest": {
            "total_docs": replay_manifest["total_docs"],
            "actual_tokens": replay_manifest["actual_tokens"],
        },
        "pool_generation_and_pruner": {
            "pruner_version": pool_report["pruner_version"],
            "pruner_head_sha256": pool_report["pruner_head_sha256"],
            "symbolic_difficulty_locked": pool_report["symbolic_difficulty_locked"],
            "pruner_token_savings_rate": pool_report["pruner_token_savings_rate"],
            "unit_effective_token_cost": pool_report["unit_effective_token_cost"],
            "rl_prompts_audit": pool_report["rl_prompts_audit"],
        },
        "pilot_shards_summary": {
            b_name: {
                "requested_tokens": shards_report["requested_total_token_budget"],
                "actual_packed_tokens": b_info["manifest"]["packing_stats"]["total_packed_tokens"],
                "token_budget_rel_error": round(
                    abs(
                        b_info["manifest"]["packing_stats"]["total_packed_tokens"]
                        - shards_report["requested_total_token_budget"]
                    )
                    / shards_report["requested_total_token_budget"],
                    6,
                ),
                "num_sequences": b_info["manifest"]["packing_stats"]["num_packed_sequences"],
                "overall_packing_utilization": b_info["manifest"]["packing_stats"]["overall_packing_utilization"],
                "non_tail_packing_utilization": b_info["manifest"]["packing_stats"]["non_tail_packing_utilization"],
                "cu_seqlens_self_consistent_rate": b_info["manifest"]["packing_stats"]["cu_seqlens_self_consistent_rate"],
                "max_branch_ratio_abs_error": b_info["manifest"]["branch_budget_report"]["max_branch_ratio_abs_error"],
                "effective_epochs_by_branch": b_info["manifest"]["effective_epochs_by_branch"],
            }
            for b_name, b_info in shards_report["baselines"].items()
        },
        "hard_checks": {
            "HC1_same_substrate_fairness": hc["hard_check_1_same_substrate_fairness"]["pass"],
            "HC2_13gram_anti_false_kill": hc["hard_check_2_13gram_anti_false_kill"]["pass"],
            "HC2_alert_unit_test": hc2_unit["pass"],
            "HC3_env_obs_loss_mask_reverse_decode": hc["hard_check_3_env_obs_loss_mask_reverse_decode"],
            "HC4_anti_multi_epoch_overfit": hc["hard_check_4_anti_multi_epoch_overfit"]["pass"],
            "HC4_overfit_abort_unit_test": hc4_unit["pass"],
        },
    }

    out_path = data_root / "outputs" / "step3d_mock_test_report.json"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    print("=" * 92)
    print(f"Step 3D Pure-CPU Mock Integration & 4 Hard Checks Report | elapsed={elapsed}s")
    print("=" * 92)
    print(
        f"[Pruner & RL Prompts] pruner={pool_report['pruner_version']} | "
        f"savings={pool_report['pruner_token_savings_rate']*100:.2f}% | "
        f"unit_cost={pool_report['unit_effective_token_cost']:.4f} | "
        f"rl_prompts={pool_report['rl_prompts_audit']['total_rl_prompts']} "
        f"(train_overlap={pool_report['rl_prompts_audit']['overlap_with_train_pools']}, "
        f"holdout_overlap={pool_report['rl_prompts_audit']['overlap_with_241_500_holdouts']})"
    )
    for b_name, b_stat in final_report["pilot_shards_summary"].items():
        print(
            f"  - {b_name:22s}: tokens={b_stat['actual_packed_tokens']:,} "
            f"(err={b_stat['token_budget_rel_error']*100:.3f}%) | "
            f"util={b_stat['overall_packing_utilization']*100:.2f}% "
            f"(non_tail={b_stat['non_tail_packing_utilization']*100:.2f}%) | "
            f"cu_seqlens={b_stat['cu_seqlens_self_consistent_rate']*100:.1f}% | "
            f"branch_err={b_stat['max_branch_ratio_abs_error']*100:.3f}% | "
            f"epochs={b_stat['effective_epochs_by_branch']}"
        )
    hc3 = hc["hard_check_3_env_obs_loss_mask_reverse_decode"]
    print(
        f"[Hard Checks] "
        f"HC1(Fairness)=PASS | "
        f"HC2(13-gram)=PASS | "
        f"HC3(EnvMask: {hc3['exact_env_hits']}/{hc3['total_loss_mask_spans_checked']} spans, "
        f"precision={hc3['precision']*100:.1f}%, prose_leak={hc3['prose_contamination_hits']})=PASS | "
        f"HC4(EpochGate + OverfitAbortTest)=PASS"
    )
    print(f"Report written to: {out_path}")
    print("=" * 92)
    return final_report


if __name__ == "__main__":
    run_step3d_mock_suite()
    sys.exit(0)
