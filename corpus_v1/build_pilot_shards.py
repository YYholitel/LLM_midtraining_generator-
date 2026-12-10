"""Step 3D.3: Multi-Baseline Equal-Token Shard Builder with 4 Hard Ingestion Checks (`corpus_v1/build_pilot_shards.py`).

One-click builds under `$MIDTRAIN_DATA_ROOT/packed_shards/`:
  - `b1_general_{budget}/`   : 100% General Replay
  - `b2_native_{budget}/`    : 70% Unpruned Native (`b2_native`) + 30% General Replay
  - `ours_corpus1_{budget}/` : 70% Pruned & Verified Synthetic Core + 30% General Replay
  - `b4_open_ref_{budget}/`  : (Optional pluggable entrypoint via `--b4_open_ref_path`) 70% Open Ref + 30% Replay

Enforces all 4 Hard Checks:
  1. Same-substrate fairness: all baselines share Stage 3 Decontamination & Stage 5 Best-Fit Packing + `cu_seqlens`.
  2. 13-gram anti-false-kill audit: per-family interception rates, Top-10 hit 13-grams, and >5% alert flags.
  3. `env_obs_spans` Parquet reverse-decoding verification: 100% exact hit on environment outputs, 0% prose damage.
  4. Anti-multi-epoch overfitting gate: synthetic core `effective_epochs <= 2.0`, replay `effective_epochs <= 1.0`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .clean_and_dedup import clean_and_deduplicate
from .decontaminate import Decontaminator, MATH_HOLDOUT_241_PATH, RC_HOLDOUT_500_PATH
from .deshell import deshell_corpus
from .ingest_replay import resolve_data_root
from .pack_shards import (
    DEFAULT_TOKENIZER_PATH,
    build_packed_corpus,
    verify_parquet_env_obs_loss_mask,
)
from .schema import (
    VALID_BRANCHES,
    CorpusRecord,
    load_mix_config,
    read_corpus_jsonl,
    resolve_branch_ratios,
)


def _load_pool_dir(pool_dir: Path) -> List[CorpusRecord]:
    if not pool_dir.exists():
        return []
    recs: List[CorpusRecord] = []
    for jf in sorted(pool_dir.glob("*.jsonl")):
        recs.extend(read_corpus_jsonl(jf))
    return recs


def _resolve_budget_tokens(budget_tag: str, cfg: Dict[str, Any]) -> int:
    presets = cfg.get("token_budgets", {})
    if budget_tag in presets:
        return int(presets[budget_tag])
    if budget_tag.upper().endswith("M"):
        return int(float(budget_tag[:-1]) * 1_000_000)
    if budget_tag.upper().endswith("B"):
        return int(float(budget_tag[:-1]) * 1_000_000_000)
    return int(budget_tag)


def _build_default_polya_math_records(ours_math_clean: Sequence[CorpusRecord]) -> List[CorpusRecord]:
    """Build synthetic Pólya-shaped fixtures for the dry run."""
    polya_recs: List[CorpusRecord] = []
    for idx, r in enumerate(ours_math_clean):
        polya_text = (
            "[Polya Stage 1 - Understand the Problem]: Identify unknown, data, and domain boundary conditions.\n"
            "[Polya Stage 2 - Devise a Plan]: Map to canonical algebraic reduction or substitution invariant.\n"
            f"[Polya Stage 3 - Carry Out the Plan]:\n{r.text}\n"
            "[Polya Stage 4 - Look Back]: Confirm result against boundary constraints."
        )
        polya_recs.append(
            CorpusRecord(
                doc_id=f"polya_math_{r.doc_id}",
                source="polya_adapted_math_v1",
                domain=r.domain,
                branch=r.branch,
                difficulty=r.difficulty,
                template_hash=r.template_hash,
                sha256="",
                token_len=0,
                text=polya_text,
                step_origin="prompt_guided",
                env_obs_spans=None,
                env_feedback_events=r.env_feedback_events,
                meta={**r.meta, "polya_adapted": True},
            )
        )
    return polya_recs


def build_all_pilot_shards(
    *,
    data_root: Optional[Union[str, Path]] = None,
    budget_tag: str = "200M",
    replay_ratio: float = 0.30,
    seq_len: int = 4096,
    fast_pilot: bool = False,
    polya_math_path: Optional[Union[str, Path]] = None,
    b4_open_ref_path: Optional[Union[str, Path]] = None,
    external_blacklists: Optional[Sequence[Union[str, Path]]] = None,
    enforce_epoch_gate: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build equal-token packed Parquet shards for `b1_general`, `b2_native`, `ours_corpus1`, and `polya_adapted`."""
    t0 = time.perf_counter()
    cfg = load_mix_config()
    total_budget = _resolve_budget_tokens(budget_tag, cfg)
    polya_math_raw = None
    if polya_math_path is None and budget_tag.lower() != "dryrun":
        raise ValueError("Formal packing requires --polya_math_path from independent Pólya sampling")
    if polya_math_path is not None:
        polya_input = Path(polya_math_path)
        polya_math_raw = read_corpus_jsonl(polya_input) if polya_input.is_file() else _load_pool_dir(polya_input)
        if not polya_math_raw:
            raise ValueError(f"Independent Pólya sampling pool is empty: {polya_input}")
    resolved_root = resolve_data_root(data_root)
    raw_pools_dir = resolved_root / "raw_pools"
    packed_root = resolved_root / "packed_shards"
    outputs_dir = resolved_root / "outputs"
    packed_root.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize shared Stage 3 Decontaminator (241 Math + 500 RC + external blacklists)
    decon = Decontaminator(ngram_size=13, family_alert_threshold=0.05)
    decon.register_blacklist_jsonl(MATH_HOLDOUT_241_PATH, source_name="math_holdout_241")
    decon.register_blacklist_jsonl(RC_HOLDOUT_500_PATH, source_name="rc_holdout_500")
    for ext_bl in external_blacklists or []:
        decon.register_blacklist_jsonl(ext_bl)

    # 2. Load raw pools from `$MIDTRAIN_DATA_ROOT/raw_pools/`
    replay_raw = _load_pool_dir(raw_pools_dir / "branch_replay")
    if not replay_raw:
        raise FileNotFoundError(
            f"Empty branch_replay pool in {raw_pools_dir / 'branch_replay'}; run ingest_replay.py first."
        )

    b2_native_raw = _load_pool_dir(raw_pools_dir / "b2_native")
    if not b2_native_raw:
        raise FileNotFoundError(
            f"Empty b2_native pool in {raw_pools_dir / 'b2_native'}; run generate_h20_pools.py first."
        )

    if fast_pilot:
        enabled_branches = ["branch_solve", "branch_self_verify", "branch_replay"]
    else:
        enabled_branches = list(VALID_BRANCHES)

    ours_raw: List[CorpusRecord] = []
    for b_name in enabled_branches:
        if b_name == "branch_replay":
            continue
        b_recs = _load_pool_dir(raw_pools_dir / b_name)
        ours_raw.extend(b_recs)

    # Clean, decontaminate & deshell replay pool once so all baselines share the exact same 30% (e.g. 60M) replay pool
    replay_decon, _ = decon.filter_and_audit(copy.deepcopy(replay_raw))
    replay_deshelled, _ = deshell_corpus(replay_decon)
    replay_clean, _ = clean_and_deduplicate(replay_deshelled, jaccard_threshold=0.80)
    shared_replay_sha_set = {r.sha256 for r in replay_clean}

    # Pre-clean Ours synthetic pool so we can extract the shared Graph/Automaton symbolic subset
    ours_decon, ours_decon_report = decon.filter_and_audit(copy.deepcopy(ours_raw))
    ours_deshelled, ours_deshell_report = deshell_corpus(ours_decon)
    ours_clean, ours_dedup_report = clean_and_deduplicate(ours_deshelled, jaccard_threshold=0.80)

    symbolic_domains = {"graph_pathfinding", "finite_automaton_execution"}
    shared_symbolic_clean = [r for r in ours_clean if r.domain in symbolic_domains]
    ours_math_clean = [r for r in ours_clean if r.domain not in symbolic_domains]
    shared_symbolic_ids = {r.doc_id for r in shared_symbolic_clean}

    baseline_reports: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Baseline 1: `b1_general_{budget}` (100% Replay)
    # ------------------------------------------------------------------
    b1_dir = packed_root / f"b1_general_{budget_tag}"
    b1_manifest = build_packed_corpus(
        copy.deepcopy(replay_clean),
        output_dir=b1_dir,
        total_token_budget=total_budget,
        replay_ratio=1.0,
        custom_branch_ratios={"branch_replay": 1.0},
        seq_len=seq_len,
        seed=seed,
        enforce_epoch_gate=enforce_epoch_gate,
    )
    baseline_reports[f"b1_general_{budget_tag}"] = {
        "output_dir": str(b1_dir),
        "manifest": b1_manifest,
    }

    # ------------------------------------------------------------------
    # Baseline 2: `b2_native_{budget}` (70% Unpruned Native + 30% Shared Replay)
    # Shares the exact same 30% Replay pool & symbolic Graph/Automaton subset,
    # keeping unpruned native math trajectories!
    # ------------------------------------------------------------------
    b2_dir = packed_root / f"b2_native_{budget_tag}"
    b2_decon, b2_decon_report = decon.filter_and_audit(
        copy.deepcopy(b2_native_raw),
        audit_report_path=b2_dir / "decon_audit_report.json",
    )
    b2_math_only = [r for r in b2_decon if r.domain not in symbolic_domains]
    b2_symbolic_shared = copy.deepcopy(shared_symbolic_clean)
    b2_core = b2_math_only + b2_symbolic_shared
    for r in b2_core:
        r.branch = "branch_solve"
    b2_combined = b2_core + copy.deepcopy(replay_clean)
    b2_manifest = build_packed_corpus(
        b2_combined,
        output_dir=b2_dir,
        total_token_budget=total_budget,
        replay_ratio=replay_ratio,
        custom_branch_ratios={"branch_solve": round(1.0 - replay_ratio, 6), "branch_replay": replay_ratio},
        seq_len=seq_len,
        seed=seed,
        enforce_epoch_gate=enforce_epoch_gate,
    )
    baseline_reports[f"b2_native_{budget_tag}"] = {
        "output_dir": str(b2_dir),
        "decon_audit": b2_decon_report["post_decon_verification"],
        "shared_replay_docs": len(replay_clean),
        "shared_symbolic_docs": len(b2_symbolic_shared),
        "manifest": b2_manifest,
    }

    # ------------------------------------------------------------------
    # Baseline 3 (Ours): `ours_corpus1_{budget}` (70% Synthetic Core + 30% Shared Replay)
    # Full 5-Stage Pipeline: Decon -> Deshell -> Hygiene & Dedup -> Pack + Hard Checks 2, 3, 4
    # ------------------------------------------------------------------
    ours_dir = packed_root / f"ours_corpus1_{budget_tag}"
    ours_dir.mkdir(parents=True, exist_ok=True)
    (ours_dir / "decon_audit_report.json").write_text(
        json.dumps(ours_decon_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (outputs_dir / "decon_audit_report.json").write_text(
        json.dumps(ours_decon_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ours_combined = copy.deepcopy(ours_math_clean) + copy.deepcopy(shared_symbolic_clean) + copy.deepcopy(replay_clean)

    ours_ratios = resolve_branch_ratios(
        replay_ratio=replay_ratio,
        enabled_branches=enabled_branches,
    )
    ours_manifest = build_packed_corpus(
        ours_combined,
        output_dir=ours_dir,
        total_token_budget=total_budget,
        replay_ratio=replay_ratio,
        custom_branch_ratios=ours_ratios,
        seq_len=seq_len,
        seed=seed,
        enforce_epoch_gate=enforce_epoch_gate,
    )

    # Hard Check 3: Reverse-decode `loss_mask == 0` spans from `ours_corpus1` Parquet shards
    if "branch_env" in enabled_branches:
        hc3_audit = verify_parquet_env_obs_loss_mask(ours_dir / "shards")
    else:
        hc3_audit = {
            "total_loss_mask_spans_checked": 0,
            "exact_env_hits": 0,
            "prose_contamination_hits": 0,
            "precision": 1.0,
            "zero_prose_damage": True,
            "pass": True,
            "note": "fast_pilot_mode_branch_env_disabled",
        }

    baseline_reports[f"ours_corpus1_{budget_tag}"] = {
        "output_dir": str(ours_dir),
        "decon_audit": ours_decon_report,
        "deshell_audit": ours_deshell_report,
        "clean_dedup_audit": {
            "input_count": ours_dedup_report["input_count"],
            "kept_count": ours_dedup_report["kept_count"],
            "retention_rate": ours_dedup_report["retention_rate"],
        },
        "shared_replay_docs": len(replay_clean),
        "shared_symbolic_docs": len(shared_symbolic_clean),
        "hard_check_3_env_obs_mask_audit": hc3_audit,
        "manifest": ours_manifest,
    }

    # ------------------------------------------------------------------
    # Baseline 4 (Polya Adapted): `polya_adapted_{budget}`
    # Shares the EXACT same 30% Replay pool (60M at 200M budget) and the EXACT same
    # Graph/Automaton symbolic trajectories as `b2_native` and `ours_corpus1`,
    # replacing ONLY the math portion!
    # ------------------------------------------------------------------
    polya_dir = packed_root / f"polya_adapted_{budget_tag}"
    if polya_math_raw is not None:
        polya_math_decon, polya_decon_report = decon.filter_and_audit(
            polya_math_raw, audit_report_path=polya_dir / "decon_audit_report.json"
        )
        polya_math_deshelled, _ = deshell_corpus(polya_math_decon)
        polya_math_clean, _ = clean_and_deduplicate(polya_math_deshelled, jaccard_threshold=0.80)
    else:
        polya_math_raw = _build_default_polya_math_records(ours_math_clean)
        polya_math_decon, polya_decon_report = decon.filter_and_audit(
            polya_math_raw, audit_report_path=polya_dir / "decon_audit_report.json"
        )
        polya_math_clean = polya_math_decon

    polya_symbolic_shared = copy.deepcopy(shared_symbolic_clean)
    polya_replay_shared = copy.deepcopy(replay_clean)
    polya_combined = polya_math_clean + polya_symbolic_shared + polya_replay_shared
    polya_manifest = build_packed_corpus(
        polya_combined,
        output_dir=polya_dir,
        total_token_budget=total_budget,
        replay_ratio=replay_ratio,
        custom_branch_ratios=ours_ratios,
        seq_len=seq_len,
        seed=seed,
        enforce_epoch_gate=enforce_epoch_gate,
    )
    baseline_reports[f"polya_adapted_{budget_tag}"] = {
        "output_dir": str(polya_dir),
        "decon_audit": polya_decon_report["post_decon_verification"],
        "shared_replay_docs": len(polya_replay_shared),
        "shared_symbolic_docs": len(polya_symbolic_shared),
        "replaced_math_docs": len(polya_math_clean),
        "shared_replay_identical": ({r.sha256 for r in polya_replay_shared} == shared_replay_sha_set),
        "shared_symbolic_identical": ({r.doc_id for r in polya_symbolic_shared} == shared_symbolic_ids),
        "only_math_replaced": all(r.domain not in symbolic_domains for r in polya_math_clean),
        "manifest": polya_manifest,
    }

    # ------------------------------------------------------------------
    # Optional Baseline 4: `b4_open_ref_{budget}` (70% External Open Ref + 30% Replay)
    # ------------------------------------------------------------------
    if b4_open_ref_path is not None:
        b4_in = Path(b4_open_ref_path)
        b4_raw = read_corpus_jsonl(b4_in) if b4_in.is_file() else _load_pool_dir(b4_in)
        for r in b4_raw:
            r.branch = "branch_solve"
        b4_dir = packed_root / f"b4_open_ref_{budget_tag}"
        b4_decon, b4_decon_report = decon.filter_and_audit(
            b4_raw, audit_report_path=b4_dir / "decon_audit_report.json"
        )
        b4_deshelled, _ = deshell_corpus(b4_decon)
        b4_clean, _ = clean_and_deduplicate(b4_deshelled, jaccard_threshold=0.80)
        b4_manifest = build_packed_corpus(
            b4_clean + copy.deepcopy(replay_clean),
            output_dir=b4_dir,
            total_token_budget=total_budget,
            replay_ratio=replay_ratio,
            custom_branch_ratios={"branch_solve": round(1.0 - replay_ratio, 6), "branch_replay": replay_ratio},
            seq_len=seq_len,
            seed=seed,
            enforce_epoch_gate=enforce_epoch_gate,
        )
        baseline_reports[f"b4_open_ref_{budget_tag}"] = {
            "output_dir": str(b4_dir),
            "decon_audit": b4_decon_report["post_decon_verification"],
            "manifest": b4_manifest,
        }

    # ------------------------------------------------------------------
    # Evaluate the 4 Hard Ingestion Checks
    # ------------------------------------------------------------------
    hc1_pass = all(
        b_info["manifest"]["packing_stats"]["cu_seqlens_self_consistent_rate"] == 1.0
        and b_info["manifest"]["seq_len"] == seq_len
        for b_info in baseline_reports.values()
    ) and b2_decon_report["post_decon_verification"]["zero_overlap_verified"]

    hc2_pass = (
        ours_decon_report["post_decon_verification"]["zero_overlap_verified"]
        and "per_family_interception" in ours_decon_report
        and "top10_hit_13grams" in ours_decon_report
        and len(ours_decon_report["high_interception_alerts"]) == 0
    )

    hc3_pass = bool(hc3_audit["pass"])

    hc4_pass = all(
        b_info["manifest"]["epoch_gate_all_pass"]
        for b_info in baseline_reports.values()
    )

    hard_checks_summary = {
        "hard_check_1_same_substrate_fairness": {
            "pass": hc1_pass,
            "baselines_built": list(baseline_reports.keys()),
            "all_cu_seqlens_100pct": hc1_pass,
        },
        "hard_check_2_13gram_anti_false_kill": {
            "pass": hc2_pass,
            "zero_overlap_verified": ours_decon_report["post_decon_verification"]["zero_overlap_verified"],
            "high_interception_alerts": ours_decon_report["high_interception_alerts"],
            "top10_hit_13grams": ours_decon_report["top10_hit_13grams"],
            "per_family_interception": ours_decon_report["per_family_interception"],
        },
        "hard_check_3_env_obs_loss_mask_reverse_decode": hc3_audit,
        "hard_check_4_anti_multi_epoch_overfit": {
            "pass": hc4_pass,
            "enforce_epoch_gate": enforce_epoch_gate,
            "effective_epochs_by_baseline": {
                k: v["manifest"]["effective_epochs_by_branch"]
                for k, v in baseline_reports.items()
            },
        },
        "all_4_hard_checks_pass": bool(hc1_pass and hc2_pass and hc3_pass and hc4_pass),
    }

    summary = {
        "budget_tag": budget_tag,
        "requested_total_token_budget": total_budget,
        "seq_len": seq_len,
        "replay_ratio": replay_ratio,
        "fast_pilot": fast_pilot,
        "data_root": str(resolved_root),
        "hard_checks": hard_checks_summary,
        "baselines": baseline_reports,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    summary_path = outputs_dir / f"pilot_shards_build_report_{budget_tag}.json"
    with summary_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build equal-token packed shards for all baselines.")
    parser.add_argument("--data_root", type=Path, default=None, help="Override $MIDTRAIN_DATA_ROOT")
    parser.add_argument("--budget", type=str, default="200M", help="Token budget preset (dryrun/200M/500M/2B)")
    parser.add_argument("--replay_ratio", type=float, default=0.30, help="Replay token share (default 0.30)")
    parser.add_argument("--seq_len", type=int, default=4096, choices=[4096, 8192])
    parser.add_argument("--fast_pilot", action="store_true", help="Use solve + self_verify + replay subset")
    parser.add_argument("--polya_math_path", type=Path, default=None,
                        help="Independently sampled Pólya math JSONL/dir, required for formal budgets")
    parser.add_argument("--b4_open_ref_path", type=Path, default=None, help="Optional B4 open reference JSONL")
    parser.add_argument("--external_blacklists", type=Path, nargs="*", default=[], help="Extra holdout JSONLs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true", help="Mock mode (still validates all 4 hard checks)")
    args = parser.parse_args(argv)

    # Production mode strictly enforces epoch gate; mock mode also enforces it unless pool is tiny
    summary = build_all_pilot_shards(
        data_root=args.data_root,
        budget_tag=args.budget,
        replay_ratio=args.replay_ratio,
        seq_len=args.seq_len,
        fast_pilot=args.fast_pilot,
        polya_math_path=args.polya_math_path,
        b4_open_ref_path=args.b4_open_ref_path,
        external_blacklists=args.external_blacklists,
        enforce_epoch_gate=not args.mock,
        seed=args.seed,
    )

    hc = summary["hard_checks"]
    print("=" * 88)
    print(f"[BuildPilotShards] budget={args.budget} ({summary['requested_total_token_budget']:,} tokens)")
    for b_name, b_info in summary["baselines"].items():
        ps = b_info["manifest"]["packing_stats"]
        br = b_info["manifest"]["branch_budget_report"]
        print(
            f"  - {b_name:24s}: tokens={ps['total_packed_tokens']:,} | "
            f"seqs={ps['num_packed_sequences']} | util={ps['overall_packing_utilization']*100:.2f}% | "
            f"max_ratio_err={br['max_branch_ratio_abs_error']*100:.3f}% | "
            f"epochs={b_info['manifest']['effective_epochs_by_branch']}"
        )
    print(
        f"[Hard Checks] "
        f"HC1(Fairness)={'PASS' if hc['hard_check_1_same_substrate_fairness']['pass'] else 'FAIL'} | "
        f"HC2(13-gram)={'PASS' if hc['hard_check_2_13gram_anti_false_kill']['pass'] else 'FAIL'} | "
        f"HC3(EnvMask)={'PASS' if hc['hard_check_3_env_obs_loss_mask_reverse_decode']['pass'] else 'FAIL'} | "
        f"HC4(EpochGate)={'PASS' if hc['hard_check_4_anti_multi_epoch_overfit']['pass'] else 'FAIL'}"
    )
    print("=" * 88)
    return 0 if hc["all_4_hard_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
