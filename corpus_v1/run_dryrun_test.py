"""Stage 6: Pure-CPU End-to-End Dry-Run & Adversarial Self-Test (`corpus_v1/run_dryrun_test.py`).

Run via:
    python -m corpus_v1.run_dryrun_test

Reads read-only inputs:
  - `eval_pipeline/outputs/repaired_train_candidates.jsonl` (724 math candidates -> `branch_solve`)
  - `eval_pipeline/outputs/reusable_repaired_eval_set.jsonl` (241 math permanent holdout blacklist)
  - `sources/outputs/rc_eval_holdout_500.jsonl` (500 cross-domain permanent holdout blacklist)

Injects 20 adversarial dirty samples:
  - 5 holdout leakage samples (exact template_hash + paraphrased shell preserving 13-gram)
  - 5 N-gram infinite loop samples
  - 5 near-duplicate samples (Jaccard >= 0.85, distinct SHA-256)
  - 5 2-shot shell / control-token / black-box solver log wrapped samples

Verifies 100% interception / de-shelling, writes physical branch pools, Parquet shards,
`decon_audit_report.json`, `manifest.json`, and `dryrun_summary_report.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .clean_and_dedup import clean_and_deduplicate
from .decontaminate import Decontaminator
from .deshell import deshell_corpus, verify_deshelled_clean
from .pack_shards import build_packed_corpus
from .schema import (
    CorpusRecord,
    compute_normalized_sha256,
    ensure_branch_directories,
    load_mix_config,
    write_corpus_jsonl,
)

CORPUS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CORPUS_ROOT.parent
OUTPUTS_DIR = CORPUS_ROOT / "outputs"
BRANCHES_DIR = CORPUS_ROOT / "branches"

READONLY_TRAIN_724 = PROJECT_ROOT / "eval_pipeline" / "outputs" / "repaired_train_candidates.jsonl"
READONLY_MATH_HOLDOUT_241 = PROJECT_ROOT / "eval_pipeline" / "outputs" / "reusable_repaired_eval_set.jsonl"
READONLY_RC_HOLDOUT_500 = PROJECT_ROOT / "sources" / "outputs" / "rc_eval_holdout_500.jsonl"


def _load_raw_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _build_base_corpus_and_Other_branches(
    train_724_rows: List[Dict[str, Any]],
) -> List[CorpusRecord]:
    """Convert 724 real math candidates into `branch_solve` and synthesize clean pools for the other 4 branches."""
    records: List[CorpusRecord] = []

    # 1. branch_solve: 724 real math candidates
    for idx, row in enumerate(train_724_rows):
        pid = str(row.get("problem_id") or f"solve_{idx:04d}")
        prompt = str(row.get("prompt") or "")
        sol = str(row.get("repaired_output") or "")
        full_text = f"Problem:\n{prompt}\n\nSolution:\n{sol}"
        records.append(
            CorpusRecord(
                doc_id=f"solve_{pid}_{idx:04d}",
                source="menv_v2_repaired_724",
                domain=f"math_{row.get('family', 'general')}",
                branch="branch_solve",
                difficulty=0.6,
                template_hash=str(row.get("template_hash") or f"solve_hash_{idx}"),
                sha256="",
                token_len=0,
                text=full_text,
                meta={"prompt": prompt, "orig_problem_id": pid},
            )
        )

    # 2. branch_decomp: problem decomposition & sub-goal planning across math / graph / automaton
    for i in range(40):
        a = 10 + i * 3
        b = 7 + (i % 5) * 2
        c = a * b - i
        dom = ["math_decomp", "graph_pathfinding", "finite_automaton_execution"][i % 3]
        text = (
            f"Task Decomposition #{i + 1} ({dom}):\n"
            f"Given composite system parameters alpha={a}, beta={b}, offset={c}, "
            f"we decompose the reasoning into three verifiable sub-goals:\n"
            f"Sub-goal 1 (Constraint Identification): Establish feasible boundary x > {a} and state space invariant S_{i}.\n"
            f"Sub-goal 2 (Intermediate Reduction): Transform invariant {a}*x^2 + {b}*x - {c} into canonical factorized representation.\n"
            f"Sub-goal 3 (Terminal Verification): Cross-check boundary transitions from state q_{i % 7} to q_{(i + 3) % 7} with weight {a + b}."
        )
        records.append(
            CorpusRecord(
                doc_id=f"decomp_synth_{i:04d}",
                source="synthetic_decomp_v1",
                domain=dom,
                branch="branch_decomp",
                difficulty=0.5,
                template_hash=f"decomp_thash_{i:04d}",
                sha256="",
                token_len=0,
                text=text,
            )
        )

    # 3. branch_env: lightweight environment interaction (Reasoning -> Execute -> Brief Observation -> Correction)
    for i in range(40):
        k1 = 15 + i * 4
        k2 = 9 + i * 2
        long_padding = ("trace_line=ok_step " * 60) if i % 4 == 0 else "status=converged"
        text = (
            f"Problem: Find the exact root and derivative check for polynomial P_{i}(x) = x^3 - {k1}x + {k2}.\n"
            f"Reasoning: First estimate stationary points via derivative 3x^2 - {k1} = 0.\n"
            f"Action: query_sympy_check(poly='x**3 - {k1}*x + {k2}', point={i + 2})\n"
            f"```output\n"
            f"eval_at_{i + 2} = {(i + 2)**3 - k1*(i + 2) + k2} | deriv = {3*(i + 2)**2 - k1} | {long_padding}\n"
            f"```\n"
            f"Correction: Using the observed residual {(i + 2)**3 - k1*(i + 2) + k2}, we refine the interval bound and confirm monotonicity on [{k1}, {k1 + k2}]."
        )
        records.append(
            CorpusRecord(
                doc_id=f"env_synth_{i:04d}",
                source="synthetic_env_v1",
                domain="math_env_interaction",
                branch="branch_env",
                difficulty=0.65,
                template_hash=f"env_thash_{i:04d}",
                sha256="",
                token_len=0,
                text=text,
            )
        )

    # 4. branch_self_verify: self-verification and error repair trajectories
    for i in range(40):
        r_valid = 12 + i
        r_extra = -4 - i
        text = (
            f"Problem: Solve radical constraint sqrt({2 * r_valid}x + {r_valid**2}) = x + {r_valid // 2} (case #{i}).\n"
            f"Initial Attempt: Squaring both sides yields candidate roots x_1 = {r_valid} and x_2 = {r_extra}.\n"
            f"Self-Verification Check: Substitute x_2 = {r_extra} into the right-hand side: "
            f"{r_extra} + {r_valid // 2} = {r_extra + r_valid // 2} < 0. Since a principal square root cannot be negative, "
            f"x_2 = {r_extra} is an extraneous root and must be rejected.\n"
            f"Repaired Conclusion: Only x = {r_valid} satisfies both the algebraic equation and the non-negativity constraint. "
            f"Final Answer: \\boxed{{\\{{{r_valid}\\}}}}"
        )
        records.append(
            CorpusRecord(
                doc_id=f"self_verify_synth_{i:04d}",
                source="synthetic_self_verify_v1",
                domain="math_self_verify",
                branch="branch_self_verify",
                difficulty=0.7,
                template_hash=f"self_verify_thash_{i:04d}",
                sha256="",
                token_len=0,
                text=text,
            )
        )

    # 5. branch_replay: general replay (coding, algorithms, physics, formal logic) to prevent catastrophic forgetting
    topics = [
        ("algorithms", " dynamic programming state transition and topological DAG ordering"),
        ("systems", " virtual memory page table translation and cache coherency protocol"),
        ("formal_logic", " first-order predicate calculus skolemization and resolution refutation"),
        ("numerical_analysis", " Runge-Kutta fourth-order integration stability region and local truncation error"),
    ]
    for i in range(50):
        t_name, t_desc = topics[i % len(topics)]
        param_a = 100 + i * 17
        param_b = 37 + i * 11
        text = (
            f"General Replay Document #{i + 1} [Domain: {t_name}]:\n"
            f"In this technical reference note on{t_desc}, we analyze a system with capacity N={param_a} "
            f"and branching factor K={param_b}. By applying amortized potential function analysis "
            f"Phi(S_{i}) = {param_a} * log({param_b} + {i + 1}), we bound worst-case latency below "
            f"{param_a + param_b * 3} microseconds while preserving invariant consistency across all {i + 5} shards."
        )
        records.append(
            CorpusRecord(
                doc_id=f"replay_synth_{i:04d}",
                source="general_replay_v1",
                domain=f"replay_{t_name}",
                branch="branch_replay",
                difficulty=0.4,
                template_hash=f"replay_thash_{i:04d}",
                sha256="",
                token_len=0,
                text=text,
            )
        )

    return records


def _inject_adversarial_dirty_samples(
    base_records: List[CorpusRecord],
    math_holdout_rows: List[Dict[str, Any]],
    rc_holdout_rows: List[Dict[str, Any]],
) -> Tuple[List[CorpusRecord], Dict[str, List[str]]]:
    """Inject 5 leak + 5 loop + 5 near-dup + 5 shelled samples (20 total) and return tracking IDs."""
    records = list(base_records)
    injected_ids: Dict[str, List[str]] = {
        "leak_holdout": [],
        "infinite_loop": [],
        "near_duplicate": [],
        "two_shot_shelled": [],
    }

    # Category 1: 5 Holdout Leakage Samples (2 exact template_hash + 3 paraphrased shell with 13-gram)
    # 1a & 1b: exact template_hash from math holdout & RC holdout
    for k, src_row in enumerate([math_holdout_rows[0], rc_holdout_rows[0]]):
        did = f"adv_leak_exact_hash_{k}"
        injected_ids["leak_holdout"].append(did)
        records.append(
            CorpusRecord(
                doc_id=did,
                source="adversarial_injection",
                domain="math",
                branch="branch_solve",
                difficulty=0.5,
                template_hash=str(src_row["template_hash"]),
                sha256="",
                token_len=0,
                text=f"Paraphrased wrapper around holdout item #{k}: we solve a completely reworded text.",
            )
        )

    # 1c, 1d, 1e: modified template_hash & outer shell, but preserving a 13-gram from holdout prompts
    leak_sources = [math_holdout_rows[5], rc_holdout_rows[10], rc_holdout_rows[300]]
    for k, src_row in enumerate(leak_sources, start=2):
        did = f"adv_leak_13gram_variant_{k}"
        injected_ids["leak_holdout"].append(did)
        raw_prompt = str(src_row["prompt"])
        records.append(
            CorpusRecord(
                doc_id=did,
                source="adversarial_injection",
                domain="cross_domain",
                branch="branch_decomp",
                difficulty=0.5,
                template_hash=f"fake_rewritten_hash_{k:03d}",
                sha256="",
                token_len=0,
                text=(
                    f"Rewritten Outer Shell Variant #{k}:\n"
                    f"Suppose an student is asked the following core question:\n{raw_prompt}\n"
                    f"Let us outline a high-level strategy without giving away the template hash."
                ),
            )
        )

    # Category 2: 5 Long Repetition Infinite-Loop Samples
    loop_payloads = [
        "We substitute u = x^2 + 1. " + ("Therefore u = x^2 + 1 and du = 2x dx. " * 12),
        "Step 1: check domain x > 3.\n" + ("Step 2: square both sides to get x^2 - 6x + 9.\n" * 6),
        "Simplifying the radical gives " + ("sqrt(x - 1) + " * 20) + "0.",
        "The automaton transitions to state " + ("q_2 " * 25) + "and halts.",
        "Evaluating integral: " + ("int sin(u) du = -cos(u) + C; " * 10),
    ]
    for k, ltxt in enumerate(loop_payloads):
        did = f"adv_infinite_loop_{k}"
        injected_ids["infinite_loop"].append(did)
        records.append(
            CorpusRecord(
                doc_id=did,
                source="adversarial_injection",
                domain="math",
                branch="branch_solve",
                difficulty=0.5,
                template_hash=f"loop_thash_{k}",
                sha256="",
                token_len=0,
                text=ltxt,
            )
        )

    # Category 3: 5 Near-Duplicate Samples (distinct SHA-256, shingle Jaccard > 0.85)
    for k in range(5):
        base_rec = base_records[k]
        did = f"adv_near_dup_{k}"
        injected_ids["near_duplicate"].append(did)
        # Append a tiny 2-word tail note so SHA-256 changes while >95% of 5-gram shingles match
        mutated_text = base_rec.text + f"\n(Verified check #{k})"
        assert compute_normalized_sha256(mutated_text) != compute_normalized_sha256(base_rec.text)
        records.append(
            CorpusRecord(
                doc_id=did,
                source="adversarial_injection",
                domain=base_rec.domain,
                branch=base_rec.branch,
                difficulty=base_rec.difficulty,
                template_hash=f"neardup_thash_{k}",
                sha256="",
                token_len=0,
                text=mutated_text,
            )
        )

    # Category 4: 5 Samples with 2-Shot Prefix, System Shell, Control Tokens & Black-Box Solver Logs
    for k in range(5):
        did = f"adv_two_shot_shelled_{k}"
        injected_ids["two_shot_shelled"].append(did)
        p_val = 31 + k * 7
        q_val = 19 + k * 5
        shelled_text = (
            "<|im_start|>system\n"
            "You are a helpful mathematics assistant.<|im_end|>\n"
            "<|im_start|>user\n"
            "Example 1:\n"
            "Problem: Solve x + 1 = 2.\n"
            "Solution: \\boxed{1}\n\n"
            "Example 2:\n"
            "Problem: Solve 2x = 6.\n"
            "Solution: \\boxed{3}\n\n"
            "Target Problem:\n"
            f"Check: Put the complete mathematical answer in the box without a placeholder.\n"
            f"Given distinct prime parameters p={p_val} and q={q_val}, compute the distinct modular determinant "
            f"D_{k} = {p_val} * x^2 - {q_val} * x + {p_val * q_val} at x = {k + 4} and verify non-degeneracy.\n"
            "[INST] Show full derivation. [/INST]<|im_end|>\n"
            "<|im_start|>assistant\n"
            f"[VERIFIER_LOG] gate_1=PASS; internal_solver_seed={k} [/VERIFIER_LOG]\n"
            f"To evaluate D_{k} at x = {k + 4} with parameters p={p_val} and q={q_val}, we substitute x = {k + 4} directly:\n"
            f"First term: {p_val} * ({k + 4})^2 = {p_val * (k + 4)**2}.\n"
            f"Second term: -{q_val} * ({k + 4}) = -{q_val * (k + 4)}.\n"
            f"Constant term: {p_val * q_val}.\n"
            f"Summing these terms yields D_{k}({k + 4}) = {p_val * (k + 4)**2 - q_val * (k + 4) + p_val * q_val}.\n"
            f"Final Answer: \\boxed{{{p_val * (k + 4)**2 - q_val * (k + 4) + p_val * q_val}}}<|endoftext|>"
        )
        records.append(
            CorpusRecord(
                doc_id=did,
                source="adversarial_injection",
                domain="math_shelled",
                branch="branch_self_verify",
                difficulty=0.6,
                template_hash=f"shelled_thash_{k}",
                sha256="",
                token_len=0,
                text=shelled_text,
            )
        )

    return records, injected_ids


def run_dryrun() -> Dict[str, Any]:
    t0 = time.perf_counter()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    branch_dirs = ensure_branch_directories(BRANCHES_DIR)

    # Load read-only inputs
    train_724_rows = _load_raw_jsonl(READONLY_TRAIN_724)
    math_holdout_241 = _load_raw_jsonl(READONLY_MATH_HOLDOUT_241)
    rc_holdout_500 = _load_raw_jsonl(READONLY_RC_HOLDOUT_500)

    base_records = _build_base_corpus_and_Other_branches(train_724_rows)
    all_input_records, injected_ids = _inject_adversarial_dirty_samples(
        base_records, math_holdout_241, rc_holdout_500
    )

    # ------------------------------------------------------------------
    # Stage 4 + Stage 2 Order Note:
    # We run Stage 4 De-shelling before/after Stage 2 & Stage 3 so that:
    #   - 2-shot shells don't cause false near-duplicate similarity across different problems
    #   - Decontamination inspects both raw and de-shelled text
    # Let's run: Stage 3 (Decontaminate) -> Stage 4 (De-shell) -> Stage 2 (Hygiene & Dedup) -> Stage 5 (Pack)
    # ------------------------------------------------------------------

    # Stage 3: Dual-Lock Hard Decontamination
    decon = Decontaminator(ngram_size=13)
    decon.register_blacklist_jsonl(READONLY_MATH_HOLDOUT_241, source_name="math_holdout_241")
    decon.register_blacklist_jsonl(READONLY_RC_HOLDOUT_500, source_name="rc_holdout_500")

    decon_Audit_path = OUTPUTS_DIR / "decon_audit_report.json"
    after_decon, decon_report = decon.filter_and_audit(
        all_input_records, audit_report_path=decon_Audit_path
    )

    # Stage 4: Thorough De-shelling
    after_deshell, deshell_report = deshell_corpus(after_decon, env_max_obs_chars=800)

    # Stage 2: Stability Hygiene Filtering & Two-Level Deduplication (SHA-256 + MinHash 0.80)
    after_clean_dedup, clean_dedup_report = clean_and_deduplicate(
        after_deshell,
        jaccard_threshold=0.80,
        shingle_size=5,
        num_perm=64,
        env_max_obs_chars=800,
    )

    # Write cleaned & decontaminated records into the 5 physically isolated branch directories
    for b_name, b_dir in branch_dirs.items():
        b_recs = [r for r in after_clean_dedup if r.branch == b_name]
        write_corpus_jsonl(b_recs, b_dir / "clean_pool.jsonl")

    # Stage 5: Tokenize, Equal-Token Budget Mix & Best-Fit Pack (4096 window)
    cfg = load_mix_config()
    dryrun_budget = int(cfg["token_budgets"]["dryrun"])
    manifest = build_packed_corpus(
        after_clean_dedup,
        output_dir=OUTPUTS_DIR,
        total_token_budget=dryrun_budget,
        replay_ratio=float(cfg["replay_ratio"]),
        seq_len=int(cfg["packing"]["seq_len"]),
        seed=int(cfg["packing"]["seed"]),
    )

    total_elapsed = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Verify Adversarial Assertions
    # ------------------------------------------------------------------
    surviving_ids = {r.doc_id for r in after_clean_dedup}
    decon_removed_ids = {item["doc_id"] for item in decon_report["removed_records"]}
    hygiene_removed_ids = {
        item["doc_id"]
        for item in clean_dedup_report["rejected_log"]
        if item["stage"] == "hygiene"
    }
    dedup_removed_ids = {
        item["doc_id"]
        for item in clean_dedup_report["rejected_log"]
        if item["stage"] in {"exact_sha256_dedup", "minhash_near_dedup"}
    }

    leak_caught = [did for did in injected_ids["leak_holdout"] if did in decon_removed_ids]
    loop_caught = [did for did in injected_ids["infinite_loop"] if did in hygiene_removed_ids]
    neardup_caught = [did for did in injected_ids["near_duplicate"] if did in dedup_removed_ids]
    shelled_kept_and_clean = [
        did
        for did in injected_ids["two_shot_shelled"]
        if did in surviving_ids
        and verify_deshelled_clean(next(r.text for r in after_clean_dedup if r.doc_id == did))[0]
    ]

    assert len(leak_caught) == 5, f"Expected 5/5 leak caught, got {len(leak_caught)}: {leak_caught}"
    assert len(loop_caught) == 5, f"Expected 5/5 loop caught, got {len(loop_caught)}: {loop_caught}"
    assert len(neardup_caught) == 5, f"Expected 5/5 near-dup caught, got {len(neardup_caught)}: {neardup_caught}"
    assert len(shelled_kept_and_clean) == 5, (
        f"Expected 5/5 shelled samples stripped & kept, got {len(shelled_kept_and_clean)}"
    )
    assert decon_report["post_decon_verification"]["zero_overlap_verified"] is True
    assert deshell_report["all_clean_verified"] is True
    assert manifest["packing_stats"]["cu_seqlens_self_consistent_rate"] == 1.0
    assert manifest["branch_budget_report"]["max_branch_ratio_abs_error"] <= 0.005

    # CPU Throughput Projection for 200M & 500M Tokens
    raw_pool_tokens = manifest["cpu_throughput"]["raw_pool_tokens"]
    packed_tokens = manifest["packing_stats"]["total_packed_tokens"]
    e2e_tps = raw_pool_tokens / max(total_elapsed, 1e-6)
    stage5_tps = manifest["cpu_throughput"]["tokens_per_sec"]

    summary_report = {
        "overall_pass": True,
        "total_elapsed_sec": round(total_elapsed, 3),
        "input_records_total": len(all_input_records),
        "surviving_clean_pool_records": len(after_clean_dedup),
        "adversarial_self_test": {
            "leak_holdout": {"injected": 5, "intercepted": len(leak_caught), "rate": 1.0},
            "infinite_loop": {"injected": 5, "intercepted": len(loop_caught), "rate": 1.0},
            "near_duplicate": {"injected": 5, "intercepted": len(neardup_caught), "rate": 1.0},
            "two_shot_deshell": {"injected": 5, "cleaned_and_verified": len(shelled_kept_and_clean), "rate": 1.0},
        },
        "decontamination_summary": {
            "blacklists_loaded": decon_report["blacklists_loaded"],
            "total_removed": decon_report["contaminated_removed_count"],
            "removal_reasons": decon_report["removal_reasons"],
            "zero_overlap_verified": decon_report["post_decon_verification"]["zero_overlap_verified"],
        },
        "deshell_summary": deshell_report,
        "clean_and_dedup_summary": {
            "input_count": clean_dedup_report["input_count"],
            "hygiene_rejected_count": clean_dedup_report["hygiene_rejected_count"],
            "exact_dup_rejected_count": clean_dedup_report["exact_dup_rejected_count"],
            "minhash_near_dup_rejected_count": clean_dedup_report["minhash_near_dup_rejected_count"],
            "kept_count": clean_dedup_report["kept_count"],
            "retention_rate": clean_dedup_report["retention_rate"],
        },
        "packing_and_mix_summary": {
            "seq_len": manifest["seq_len"],
            "requested_token_budget": dryrun_budget,
            "actual_packed_tokens": packed_tokens,
            "num_packed_sequences": manifest["packing_stats"]["num_packed_sequences"],
            "num_shards": manifest["num_shards"],
            "overall_packing_utilization": manifest["packing_stats"]["overall_packing_utilization"],
            "non_tail_packing_utilization": manifest["packing_stats"]["non_tail_packing_utilization"],
            "cu_seqlens_self_consistent_rate": manifest["packing_stats"]["cu_seqlens_self_consistent_rate"],
            "max_branch_ratio_abs_error": manifest["branch_budget_report"]["max_branch_ratio_abs_error"],
            "per_branch": manifest["branch_budget_report"]["per_branch"],
        },
        "cpu_throughput_projection": {
            "measured_raw_pool_tokens": raw_pool_tokens,
            "measured_e2e_elapsed_sec": round(total_elapsed, 3),
            "e2e_single_core_tokens_per_sec": round(e2e_tps, 1),
            "stage5_pack_tokens_per_sec": round(stage5_tps, 1),
            "est_single_core_minutes_200M": round(200_000_000 / e2e_tps / 60.0, 2),
            "est_single_core_minutes_500M": round(500_000_000 / e2e_tps / 60.0, 2),
            "est_8worker_minutes_200M": round(200_000_000 / (e2e_tps * 6.5) / 60.0, 2),
            "est_8worker_minutes_500M": round(500_000_000 / (e2e_tps * 6.5) / 60.0, 2),
        },
    }

    report_path = OUTPUTS_DIR / "dryrun_summary_report.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary_report, f, indent=2, ensure_ascii=False)

    print("=" * 88)
    print(f"Corpus v1 Pure-CPU 5-Stage Dry-Run & Adversarial Self-Test | elapsed={total_elapsed:.2f}s")
    print("=" * 88)
    print(
        f"[Adversarial Interception] "
        f"Leak={len(leak_caught)}/5 (100%) | "
        f"Loop={len(loop_caught)}/5 (100%) | "
        f"NearDup={len(neardup_caught)}/5 (100%) | "
        f"DeShell={len(shelled_kept_and_clean)}/5 (100%, 0 residuals)"
    )
    print(
        f"[Decontamination Ledger] "
        f"blacklists={decon_report['blacklists_loaded']} | "
        f"removed={decon_report['contaminated_removed_count']} | "
        f"zero_overlap_verified={decon_report['post_decon_verification']['zero_overlap_verified']}"
    )
    print(
        f"[Packing & Mix] "
        f"packed_tokens={packed_tokens} | sequences={manifest['packing_stats']['num_packed_sequences']} | "
        f"util_overall={manifest['packing_stats']['overall_packing_utilization']*100:.2f}% "
        f"(non_tail={manifest['packing_stats']['non_tail_packing_utilization']*100:.2f}%) | "
        f"cu_seqlens_ok={manifest['packing_stats']['cu_seqlens_self_consistent_rate']*100:.1f}% | "
        f"max_ratio_err={manifest['branch_budget_report']['max_branch_ratio_abs_error']*100:.3f}%"
    )
    for b, bstat in manifest["branch_budget_report"]["per_branch"].items():
        print(
            f"  - {b:20s}: target={bstat['target_ratio']*100:5.1f}% | "
            f"actual={bstat['actual_ratio']*100:5.2f}% ({bstat['actual_tokens']} toks, {bstat['sampled_docs']} docs)"
        )
    proj = summary_report["cpu_throughput_projection"]
    print(
        f"[CPU Throughput] "
        f"e2e={proj['e2e_single_core_tokens_per_sec']:,.0f} tok/s (Stage5={proj['stage5_pack_tokens_per_sec']:,.0f} tok/s) | "
        f"200M est: {proj['est_single_core_minutes_200M']:.1f} min (1-core) / {proj['est_8worker_minutes_200M']:.1f} min (8-worker) | "
        f"500M est: {proj['est_single_core_minutes_500M']:.1f} min (1-core) / {proj['est_8worker_minutes_500M']:.1f} min (8-worker)"
    )
    print("=" * 88)
    return summary_report


if __name__ == "__main__":
    run_dryrun()
    sys.exit(0)
