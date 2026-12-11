"""End-to-End Backflow Curation, 5-Level Decontamination, Eval Quarantine,
Deduplication Trajectory Distribution & Quantitative Metrics Driver.

Implements and audits the 30% Backflow composition:
  - 20% Reasoning Backflow (verified internal multi-arm + repair + cross-domain + online DAPO rollouts)
  - 10% External Backflow (NuminaMath-CoT + verified OpenR1-Math-220k, strictly decontaminated)

Outputs under `corpus_v1/outputs/backflow_audit_v1/` (versioned lightweight summaries & human audit)
and `raw_pools/backflow_v1_clean/` (gitignored full JSONL pools).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from corpus_v1.backflow_metrics import compute_pool_summary, compute_trajectory_metrics
from corpus_v1.clean_and_dedup import (
    check_hygiene,
    compute_minhash_signature,
    extract_word_shingles,
    minhash_jaccard,
)
from corpus_v1.decontaminate import extract_core_problem_body
from corpus_v1.deshell import deshell_text
from corpus_v1.pack_shards import DEFAULT_TOKENIZER_PATH, Qwen3CpuTokenizer
from corpus_v1.schema import CorpusRecord, compute_normalized_sha256
from corpus_v1.strict_decon_audit import EvalItem, StrictBenchmarkGuard, normalize_prompt_strict

CACHE_DIR = PROJECT_ROOT / "raw_pools" / "external_cache"
CLEAN_OUT_DIR = PROJECT_ROOT / "raw_pools" / "backflow_v1_clean"
AUDIT_OUT_DIR = PROJECT_ROOT / "corpus_v1" / "outputs" / "backflow_audit_v1"


def _compute_template_hash(prompt: str, domain: str) -> str:
    norm = normalize_prompt_strict(prompt)
    return hashlib.sha256(f"{domain}::{norm}".encode("utf-8")).hexdigest()[:16]


def load_all_eval_benchmarks() -> StrictBenchmarkGuard:
    """Load all 7 internal & public evaluation benchmarks into StrictBenchmarkGuard."""
    guard = StrictBenchmarkGuard(hard_cos_threshold=0.72, borderline_cos_threshold=0.55)

    # 1. Frozen 241 math permanent holdout
    p241 = PROJECT_ROOT / "eval_pipeline" / "outputs" / "reusable_repaired_eval_set.jsonl"
    items_241 = []
    with p241.open("r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            items_241.append(
                EvalItem(
                    benchmark="math_holdout_241",
                    item_id=str(r.get("problem_id") or f"m241_{i}"),
                    prompt=str(r.get("prompt") or ""),
                    template_hash=str(r.get("template_hash") or ""),
                )
            )
    guard.register_eval_items("math_holdout_241", items_241)

    # 2. Frozen 500 cross-domain permanent holdout
    p500 = PROJECT_ROOT / "sources" / "outputs" / "rc_eval_holdout_500.jsonl"
    items_500 = []
    with p500.open("r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            items_500.append(
                EvalItem(
                    benchmark="rc_holdout_500",
                    item_id=str(r.get("task_id") or f"rc500_{i}"),
                    prompt=str(r.get("prompt") or ""),
                    template_hash=str(r.get("template_hash") or ""),
                )
            )
    guard.register_eval_items("rc_holdout_500", items_500)

    # 3. Frozen 8-problem / 16-state dev set
    pdev = PROJECT_ROOT / "baseline_pilot" / "dev_states.json"
    if pdev.exists():
        dev_raw = json.loads(pdev.read_text(encoding="utf-8"))
        seen_dev: set[str] = set()
        items_dev = []
        states = dev_raw.get("states", dev_raw) if isinstance(dev_raw, dict) else dev_raw
        for st in states:
            pid = str(st.get("problem_id") or st.get("id") or "")
            ptxt = str(st.get("problem") or st.get("prompt") or "")
            if pid and pid not in seen_dev and ptxt:
                seen_dev.add(pid)
                items_dev.append(EvalItem(benchmark="dev_states_8", item_id=pid, prompt=ptxt))
        guard.register_eval_items("dev_states_8", items_dev)

    # 4. Official MATH-500 test set
    pm500 = CACHE_DIR / "eval_math500_test.jsonl"
    if pm500.exists():
        items_m500 = []
        with pm500.open("r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                items_m500.append(
                    EvalItem(
                        benchmark="math500_test",
                        item_id=str(r.get("unique_id") or f"math500_{i:03d}"),
                        prompt=str(r.get("problem") or ""),
                    )
                )
        guard.register_eval_items("math500_test", items_m500)

    # 5. Official AIME 2024
    paime = CACHE_DIR / "eval_aime2024.parquet"
    if paime.exists():
        rows = pq.read_table(paime).to_pylist()
        items_aime = [
            EvalItem(
                benchmark="aime_2024",
                item_id=str(r.get("ID") or f"aime24_{i:02d}"),
                prompt=str(r.get("Problem") or ""),
            )
            for i, r in enumerate(rows)
        ]
        guard.register_eval_items("aime_2024", items_aime)

    # 6. Official AMC23
    pamc = CACHE_DIR / "eval_amc23.parquet"
    if pamc.exists():
        rows = pq.read_table(pamc).to_pylist()
        items_amc = [
            EvalItem(
                benchmark="amc23",
                item_id=str(r.get("id") or f"amc23_{i:02d}"),
                prompt=str(r.get("question") or ""),
            )
            for i, r in enumerate(rows)
        ]
        guard.register_eval_items("amc23", items_amc)

    # 7. HLE Verified Gold (text-only / math-relevant questions)
    phle = CACHE_DIR / "eval_hle_verified_gold.jsonl"
    if phle.exists():
        items_hle = []
        with phle.open("r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                qtxt = str(r.get("question") or "").strip()
                if qtxt:
                    items_hle.append(
                        EvalItem(
                            benchmark="hle_verified_gold",
                            item_id=str(r.get("id") or f"hle_{i:04d}"),
                            prompt=qtxt,
                        )
                    )
        guard.register_eval_items("hle_verified_gold", items_hle)

    return guard


def load_reasoning_backflow_candidates() -> List[Dict[str, Any]]:
    """Load real verified internal reasoning backflow trajectories from repo + online DAPO rollouts."""
    candidates: List[Dict[str, Any]] = []

    # Build prompt lookup map for real_3000
    p3000_map: Dict[str, Dict[str, Any]] = {}
    p3000_path = PROJECT_ROOT / "eval_pipeline" / "outputs" / "real_3000" / "prompts_only.jsonl"
    if p3000_path.exists():
        with p3000_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    p3000_map[str(r.get("problem_id") or "")] = r

    # 1. real_3000 verified arms (raw, auto_cue, structured_cue)
    for arm_tag, fname in (
        ("real3000_raw", "B0_raw_verified.jsonl"),
        ("real3000_auto_cue", "B0_auto_cue_verified.jsonl"),
        ("real3000_structured_cue", "B0_structured_cue_verified.jsonl"),
    ):
        fpath = PROJECT_ROOT / "eval_pipeline" / "outputs" / "real_3000" / fname
        if not fpath.exists():
            continue
        with fpath.open("r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                vrec = r.get("verification_record") or {}
                if not vrec.get("is_outcome_correct"):
                    continue
                pid = str(r.get("problem_id") or f"{arm_tag}_{i}")
                pmeta = p3000_map.get(pid) or {}
                prompt = str(pmeta.get("prompt") or r.get("prompt") or "").strip()
                sol = str(r.get("raw_output") or "").strip()
                if not prompt or not sol:
                    continue
                fam = str(r.get("family") or pmeta.get("family") or "math")
                th = str(pmeta.get("template_hash") or _compute_template_hash(prompt, fam))
                candidates.append(
                    {
                        "doc_id": f"rb_{arm_tag}_{pid}_{i:04d}",
                        "pool": "reasoning_backflow",
                        "source": "internal_reasoning_backflow",
                        "sub_source": arm_tag,
                        "domain": f"math_{fam}",
                        "problem_id": pid,
                        "template_hash": th,
                        "prompt": prompt,
                        "solution": sol,
                    }
                )

    # 2. 724 repaired_train_candidates
    rep724 = PROJECT_ROOT / "eval_pipeline" / "outputs" / "repaired_train_candidates.jsonl"
    if rep724.exists():
        with rep724.open("r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not r.get("repaired_accept", True):
                    continue
                prompt = str(r.get("prompt") or "").strip()
                sol = str(r.get("repaired_output") or "").strip()
                if not prompt or not sol:
                    continue
                fam = str(r.get("family") or "math")
                pid = str(r.get("problem_id") or f"rep724_{i}")
                th = str(r.get("template_hash") or _compute_template_hash(prompt, fam))
                candidates.append(
                    {
                        "doc_id": f"rb_rep724_{pid}_{i:04d}",
                        "pool": "reasoning_backflow",
                        "source": "internal_reasoning_backflow",
                        "sub_source": "repaired_2turn_724",
                        "domain": f"math_{fam}",
                        "problem_id": pid,
                        "template_hash": th,
                        "prompt": prompt,
                        "solution": sol,
                    }
                )

    # 3. Multidomain trajectories (verified graph + automaton + math)
    md_path = PROJECT_ROOT / "pruning_pipeline" / "outputs" / "pruner_v1_multidomain" / "trajectories.jsonl"
    if md_path.exists():
        with md_path.open("r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not r.get("accept"):
                    continue
                prompt = str(r.get("prompt") or "").strip()
                sol = str(r.get("output") or "").strip()
                dom = str(r.get("domain") or "symbolic")
                if not prompt or not sol:
                    continue
                th = str(r.get("template_hash") or _compute_template_hash(prompt, dom))
                candidates.append(
                    {
                        "doc_id": f"rb_md_{dom}_{i:04d}",
                        "pool": "reasoning_backflow",
                        "source": "internal_reasoning_backflow",
                        "sub_source": f"multidomain_{dom}",
                        "domain": dom,
                        "problem_id": str(r.get("example_id") or f"md_{i}"),
                        "template_hash": th,
                        "prompt": prompt,
                        "solution": sol,
                    }
                )

    # 4. Real Online DAPO B2 rollouts pulled from lihy
    dapo_path = CACHE_DIR / "dapo_b2_rollout_examples.jsonl"
    if dapo_path.exists():
        with dapo_path.open("r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                prompt = str(r.get("prompt") or "").strip()
                dom = str(r.get("domain") or "dapo_math")
                pid = str(r.get("prompt_id") or f"dapo_{i}")
                th = _compute_template_hash(prompt, dom)
                for j, ro in enumerate(r.get("rollouts") or []):
                    if not (ro.get("correct") or ro.get("outcome_correct") or float(ro.get("reward", 0)) > 0):
                        continue
                    sol = str(ro.get("response") or ro.get("text") or ro.get("output") or "").strip()
                    if not sol:
                        continue
                    candidates.append(
                        {
                            "doc_id": f"rb_dapo_online_{pid}_{i:03d}_{j:02d}",
                            "pool": "reasoning_backflow",
                            "source": "online_dapo_rollout",
                            "sub_source": "dapo_b2_online",
                            "domain": dom,
                            "problem_id": pid,
                            "template_hash": th,
                            "prompt": prompt,
                            "solution": sol,
                        }
                    )

    return candidates


def load_external_backflow_candidates(
    *,
    numina_budget: int = 15_000,
    openr1_budget: int = 5_000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load stratified external math candidates from NuminaMath-CoT + verified OpenR1-Math-220k."""
    rng = random.Random(seed)
    candidates: List[Dict[str, Any]] = []

    # 1. AI-MO/NuminaMath-CoT shard 0 (171,899 rows across 9 sub-sources)
    numina_path = CACHE_DIR / "ext_numinamath_cot_shard0.parquet"
    if numina_path.exists():
        tbl = pq.read_table(numina_path, columns=["source", "problem", "solution"])
        by_src: Dict[str, List[int]] = defaultdict(list)
        src_col = tbl.column("source").to_pylist()
        for idx, s in enumerate(src_col):
            by_src[str(s or "unknown")].append(idx)

        # Keep ALL `math` (1,494) & `amc_aime` (821) to rigorously stress-test decontamination,
        # and sample proportionally from the remaining 7 sub-sources up to `numina_budget`.
        selected_indices: List[int] = []
        stress_sources = ("math", "amc_aime")
        for ss in stress_sources:
            idxs = by_src.get(ss, [])
            selected_indices.extend(idxs)
        rem_budget = max(0, numina_budget - len(selected_indices))
        other_sources = [k for k in sorted(by_src.keys()) if k not in stress_sources]
        other_total = sum(len(by_src[k]) for k in other_sources)
        for k in other_sources:
            idxs = list(by_src[k])
            rng.shuffle(idxs)
            quota = max(200, int(round(rem_budget * (len(idxs) / float(max(1, other_total))))))
            selected_indices.extend(idxs[: min(len(idxs), quota)])

        selected_indices = sorted(set(selected_indices))[:numina_budget]
        probs = tbl.column("problem")
        sols = tbl.column("solution")
        for pos, row_i in enumerate(selected_indices):
            sub_s = str(src_col[row_i] or "unknown")
            ptxt = str(probs[row_i].as_py() or "").strip()
            stxt = str(sols[row_i].as_py() or "").strip()
            if len(ptxt) < 12 or len(stxt) < 20:
                continue
            th = _compute_template_hash(ptxt, f"numina_{sub_s}")
            candidates.append(
                {
                    "doc_id": f"ext_numina_{sub_s}_{pos:05d}",
                    "pool": "external_backflow",
                    "source": "external_numinamath_cot",
                    "sub_source": f"numina:{sub_s}",
                    "domain": f"math_ext_{sub_s}",
                    "problem_id": f"numina_{row_i:06d}",
                    "template_hash": th,
                    "prompt": ptxt,
                    "solution": stxt,
                }
            )

    # 2. open-r1/OpenR1-Math-220k shard 0 (verified DeepSeek-R1 Long-CoT)
    or1_path = CACHE_DIR / "ext_openr1_math_shard0.parquet"
    if or1_path.exists():
        tbl = pq.read_table(
            or1_path,
            columns=["source", "problem", "generations", "correctness_math_verify", "correctness_count", "uuid"],
        )
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        taken = 0
        for row_i, r in enumerate(rows):
            if taken >= openr1_budget:
                break
            if int(r.get("correctness_count") or 0) < 1:
                continue
            gens = r.get("generations") or []
            ver = r.get("correctness_math_verify") or []
            chosen_sol = None
            for g, ok in zip(gens, ver):
                if ok and isinstance(g, str) and len(g.strip()) >= 40:
                    chosen_sol = g.strip()
                    break
            if chosen_sol is None and gens and isinstance(gens[0], str):
                chosen_sol = gens[0].strip()
            ptxt = str(r.get("problem") or "").strip()
            if not ptxt or not chosen_sol:
                continue
            # Strip <think>...</think> wrapper tags cleanly while keeping the full reasoning text
            clean_sol = re.sub(r"</?think>", "", chosen_sol).strip()
            sub_s = str(r.get("source") or "openr1")
            th = _compute_template_hash(ptxt, f"openr1_{sub_s}")
            candidates.append(
                {
                    "doc_id": f"ext_openr1_{sub_s}_{taken:05d}",
                    "pool": "external_backflow",
                    "source": "external_openr1_math",
                    "sub_source": f"openr1:{sub_s}",
                    "domain": f"math_ext_{sub_s}",
                    "problem_id": str(r.get("uuid") or f"openr1_{row_i:06d}"),
                    "template_hash": th,
                    "prompt": ptxt,
                    "solution": clean_sol,
                }
            )
            taken += 1

    return candidates


def run_dedup_and_quality_funnel(
    records: Sequence[Dict[str, Any]],
    *,
    tokenizer: Qwen3CpuTokenizer,
    max_per_template: int = 4,
    min_density_threshold: float = 0.28,
    min_sol_tokens: int = 24,
    max_sol_tokens: int = 8192,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """Run 5-stage Hygiene -> SHA-256 -> MinHash(0.80) -> TemplateCap(<=4) -> Density Gate.

    Returns `(curated_records, funnel_report, rejected_low_density_samples)`.
    """
    n_in = len(records)
    stage_counts: Dict[str, int] = {"0_input_decontaminated": n_in}
    hygiene_reasons: Counter[str] = Counter()

    # Stage 1: De-shell + Hygiene & Infinite-Loop Filter
    s1_kept: List[Dict[str, Any]] = []
    for r in records:
        sol_clean, _ = deshell_text(r["solution"], branch="branch_solve")
        full_txt = f"Problem:\n{r['prompt']}\n\nSolution:\n{sol_clean}"
        crec = CorpusRecord(
            doc_id=r["doc_id"],
            source=r["source"],
            domain=r["domain"],
            branch="branch_solve",
            difficulty=0.6,
            template_hash=r["template_hash"],
            sha256="",
            token_len=0,
            text=full_txt,
        )
        ok, reason = check_hygiene(crec, min_char_len=24, max_abnormal_symbol_ratio=0.35)
        if not ok:
            hygiene_reasons[str(reason)] += 1
            continue
        r["solution"] = sol_clean
        r["full_text"] = crec.text
        r["sha256"] = compute_normalized_sha256(crec.text)
        s1_kept.append(r)
    stage_counts["1_after_hygiene_and_loop_filter"] = len(s1_kept)

    # Stage 2: Exact SHA-256 Dedup
    seen_sha: set[str] = set()
    s2_kept: List[Dict[str, Any]] = []
    for r in s1_kept:
        if r["sha256"] in seen_sha:
            continue
        seen_sha.add(r["sha256"])
        s2_kept.append(r)
    stage_counts["2_after_exact_sha256_dedup"] = len(s2_kept)

    # Stage 3: MinHash LSH Near-Dedup (Jaccard >= 0.80, 16 bands x 4 rows = 64 perms)
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)
    kept_sigs: List[Tuple[int, ...]] = []
    s3_kept: List[Dict[str, Any]] = []
    dup_cluster_sizes: Counter[int] = Counter()
    num_bands, rows_per_band = 16, 4

    for r in s2_kept:
        shingles = extract_word_shingles(r["full_text"], k=5)
        sig = compute_minhash_signature(shingles)
        keys = [(b, sig[b * rows_per_band : (b + 1) * rows_per_band]) for b in range(num_bands)]
        cand_ids: set[int] = set()
        for k in keys:
            cand_ids.update(buckets.get(k, ()))
        matched_idx: Optional[int] = None
        for cid in cand_ids:
            if minhash_jaccard(sig, kept_sigs[cid]) >= 0.80:
                matched_idx = cid
                break
        if matched_idx is not None:
            dup_cluster_sizes[matched_idx] += 1
            continue
        new_id = len(kept_sigs)
        kept_sigs.append(sig)
        dup_cluster_sizes[new_id] = 1
        for k in keys:
            buckets[k].append(new_id)
        s3_kept.append(r)
    stage_counts["3_after_minhash_0p80_dedup"] = len(s3_kept)

    # Compute per-trajectory metrics BEFORE template cap & density gate so we can keep highest-density per template!
    for r in s3_kept:
        if "metrics" not in r:
            r["metrics"] = compute_trajectory_metrics(r["prompt"], r["solution"], tokenizer=tokenizer)

    # Stage 4: Hard Per-Mother-Problem Diversity Cap (keep top-`max_per_template` by composite_reasoning_density!)
    by_th: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in s3_kept:
        by_th[r["template_hash"]].append(r)

    s4_kept: List[Dict[str, Any]] = []
    capped_dropped = 0
    for th, grp in by_th.items():
        grp_sorted = sorted(grp, key=lambda x: -float(x["metrics"]["composite_reasoning_density"]))
        s4_kept.extend(grp_sorted[:max_per_template])
        capped_dropped += max(0, len(grp_sorted) - max_per_template)
    stage_counts["4_after_template_cap_le4"] = len(s4_kept)

    # Stage 5: Low-Density / Length / Noise Quality Gate
    s5_kept: List[Dict[str, Any]] = []
    low_density_rejected: List[Dict[str, Any]] = []
    gate_reasons: Counter[str] = Counter()
    for r in s4_kept:
        m = r["metrics"]
        if m["solution_tokens"] < min_sol_tokens:
            gate_reasons["too_short_solution"] += 1
            low_density_rejected.append({**r, "reject_reason": "too_short_solution"})
            continue
        if m["solution_tokens"] > max_sol_tokens:
            gate_reasons["too_long_solution"] += 1
            low_density_rejected.append({**r, "reject_reason": "too_long_solution"})
            continue
        if m["ngram4_repetition_ratio"] > 0.45:
            gate_reasons["high_4gram_repetition"] += 1
            low_density_rejected.append({**r, "reject_reason": "high_4gram_repetition"})
            continue
        if m["composite_reasoning_density"] < min_density_threshold:
            gate_reasons["low_reasoning_density"] += 1
            low_density_rejected.append({**r, "reject_reason": "low_reasoning_density"})
            continue
        s5_kept.append(r)
    stage_counts["5_after_density_quality_gate"] = len(s5_kept)

    c_sizes = list(dup_cluster_sizes.values())
    funnel_report = {
        "stage_counts": stage_counts,
        "overall_survival_rate": round(len(s5_kept) / float(max(1, n_in)), 4),
        "hygiene_drop_reasons": dict(hygiene_reasons),
        "exact_sha256_removed": stage_counts["1_after_hygiene_and_loop_filter"] - stage_counts["2_after_exact_sha256_dedup"],
        "minhash_near_dups_removed": stage_counts["2_after_exact_sha256_dedup"] - stage_counts["3_after_minhash_0p80_dedup"],
        "template_cap_removed": capped_dropped,
        "quality_gate_drop_reasons": dict(gate_reasons),
        "minhash_cluster_size_distribution": {
            "singleton_clusters": sum(1 for c in c_sizes if c == 1),
            "size_2_to_3": sum(1 for c in c_sizes if 2 <= c <= 3),
            "size_4_to_9": sum(1 for c in c_sizes if 4 <= c <= 9),
            "size_ge_10": sum(1 for c in c_sizes if c >= 10),
            "max_cluster_size": int(max(c_sizes)) if c_sizes else 0,
        },
    }
    return s5_kept, funnel_report, low_density_rejected


def main() -> int:
    t0 = time.perf_counter()
    CLEAN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = Qwen3CpuTokenizer(tokenizer_path=DEFAULT_TOKENIZER_PATH)

    print("[Phase 1] Loading all 7 evaluation benchmarks & building 5-level StrictBenchmarkGuard...", flush=True)
    guard = load_all_eval_benchmarks()
    guard_index_info = guard.build_indices()
    print(f"  Indexed eval benchmarks: {guard_index_info}", flush=True)

    print("[Phase 2] Loading Reasoning Backflow (20% slice) & External Backflow (10% slice) candidates...", flush=True)
    rb_raw = load_reasoning_backflow_candidates()
    ext_raw = load_external_backflow_candidates(numina_budget=15_000, openr1_budget=5_000, seed=42)
    print(f"  Loaded raw candidates: Reasoning={len(rb_raw):,}, External={len(ext_raw):,}", flush=True)

    # Pre-compute metrics on raw pools for exact Before-vs-After Dedup comparison
    print("[Phase 3] Running 5-level strict decontamination & benchmark quarantine audit...", flush=True)
    # For internal programmatic reasoning backflow, enforce L1-L4 exact/hash/13-gram locks across ALL 7 benchmarks
    # and L5 cosine lock across natural-language public benchmarks (excluding same-generator template shells 241/500).
    # For external backflow, enforce FULL L1-L5 locks across ALL 7 benchmarks!
    rb_decon, rb_decon_rep = guard.audit_candidates(
        rb_raw,
        quarantine_borderline=True,
        l5_exclude_benchmarks=("math_holdout_241", "rc_holdout_500"),
    )
    ext_decon, ext_decon_rep = guard.audit_candidates(ext_raw, quarantine_borderline=True)
    print(
        f"  Reasoning decon: kept={len(rb_decon):,}/{len(rb_raw):,} | hard_rej={rb_decon_rep['hard_rejected_count']} | borderline={rb_decon_rep['borderline_flagged_count']}",
        flush=True,
    )
    print(
        f"  External  decon: kept={len(ext_decon):,}/{len(ext_raw):,} | hard_rej={ext_decon_rep['hard_rejected_count']} | borderline={ext_decon_rep['borderline_flagged_count']}",
        flush=True,
    )

    # Compute raw-decontaminated metrics BEFORE dedup (sample metrics on all decon items)
    print("[Phase 4] Running 5-stage Deduplication, Template Cap (<=4) & Density Quality Gate...", flush=True)
    for r in rb_decon:
        r["metrics"] = compute_trajectory_metrics(r["prompt"], r["solution"], tokenizer=tokenizer)
    for r in ext_decon:
        r["metrics"] = compute_trajectory_metrics(r["prompt"], r["solution"], tokenizer=tokenizer)

    rb_before_summary = compute_pool_summary("reasoning_backflow_before_dedup", rb_decon)
    ext_before_summary = compute_pool_summary("external_backflow_before_dedup", ext_decon)

    rb_clean, rb_funnel, rb_low_dens = run_dedup_and_quality_funnel(
        rb_decon, tokenizer=tokenizer, max_per_template=4, min_density_threshold=0.28
    )
    ext_clean, ext_funnel, ext_low_dens = run_dedup_and_quality_funnel(
        ext_decon, tokenizer=tokenizer, max_per_template=4, min_density_threshold=0.28
    )

    print(f"  Reasoning funnel: {rb_funnel['stage_counts']}", flush=True)
    print(f"  External  funnel: {ext_funnel['stage_counts']}", flush=True)

    print("[Phase 5] Computing full pool diversity, density & sub-source summaries...", flush=True)
    rb_after_summary = compute_pool_summary("reasoning_backflow_curated_20pct", rb_clean)
    ext_after_summary = compute_pool_summary("external_backflow_curated_10pct", ext_clean)
    ext_numina_clean = [r for r in ext_clean if r["source"] == "external_numinamath_cot"]
    ext_openr1_clean = [r for r in ext_clean if r["source"] == "external_openr1_math"]
    ext_numina_summary = compute_pool_summary("external_numinamath_curated", ext_numina_clean)
    ext_openr1_summary = compute_pool_summary("external_openr1_curated", ext_openr1_clean)

    # Also build a token-matched 20% Reasoning + 10% External (2:1 token ratio) combined backflow preview
    rb_tokens_avail = sum(r["metrics"]["total_tokens"] for r in rb_clean)
    target_ext_tokens = rb_tokens_avail // 2  # 20% : 10% = 2 : 1 token ratio!
    rng = random.Random(42)
    ext_shuffled = list(ext_clean)
    rng.shuffle(ext_shuffled)
    ext_2to1_slice: List[Dict[str, Any]] = []
    acc_ext_toks = 0
    for r in ext_shuffled:
        tlen = r["metrics"]["total_tokens"]
        if acc_ext_toks + tlen <= target_ext_tokens:
            ext_2to1_slice.append(r)
            acc_ext_toks += tlen
    combined_30pct = rb_clean + ext_2to1_slice
    combined_summary = compute_pool_summary("combined_30pct_backflow_20R_10E", combined_30pct)

    # Save full cleaned pools to gitignored raw_pools/backflow_v1_clean/
    for fname, recs in (
        ("reasoning_backflow_curated.jsonl", rb_clean),
        ("external_backflow_curated.jsonl", ext_clean),
        ("combined_30pct_20R_10E_preview.jsonl", combined_30pct),
    ):
        with (CLEAN_OUT_DIR / fname).open("w", encoding="utf-8", newline="\n") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save stratified 600-trajectory sample for GPU Qwen3-1.7B-Base NLL & Policy Entropy scoring on lihy!
    def _strat_sample(pool: List[Dict[str, Any]], k: int, s: int) -> List[Dict[str, Any]]:
        if len(pool) <= k:
            return list(pool)
        # Stratify by composite_reasoning_density quartiles
        ordered = sorted(pool, key=lambda x: x["metrics"]["composite_reasoning_density"])
        step = len(ordered) / float(k)
        return [ordered[min(len(ordered) - 1, int(i * step))] for i in range(k)]

    nll_sample = (
        _strat_sample(rb_clean, 200, 1)
        + _strat_sample(ext_numina_clean, 200, 2)
        + _strat_sample(ext_openr1_clean, 200, 3)
    )
    with (CLEAN_OUT_DIR / "nll_entropy_eval_sample_600.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in nll_sample:
            f.write(
                json.dumps(
                    {
                        "doc_id": r["doc_id"],
                        "pool": r["pool"],
                        "source": r["source"],
                        "sub_source": r["sub_source"],
                        "prompt": r["prompt"],
                        "solution": r["solution"],
                        "metrics": r["metrics"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Export compact per-trajectory numeric table for plotting & reproducibility
    traj_dist_rows = []
    for tag, recs in (
        ("reasoning_before_dedup", rb_decon),
        ("reasoning_curated", rb_clean),
        ("external_numina_curated", ext_numina_clean),
        ("external_openr1_curated", ext_openr1_clean),
    ):
        for r in recs:
            m = r["metrics"]
            traj_dist_rows.append(
                {
                    "group": tag,
                    "sub_source": r["sub_source"],
                    "template_hash": r["template_hash"],
                    "solution_tokens": m["solution_tokens"],
                    "total_tokens": m["total_tokens"],
                    "zlib_ratio": m["zlib_compression_ratio"],
                    "formula_char_ratio": m["formula_char_ratio"],
                    "equation_line_ratio": m["equation_line_ratio"],
                    "logical_per_100": m["logical_connector_per_100tok"],
                    "ngram4_rep": m["ngram4_repetition_ratio"],
                    "shell_hit": int(m["shell_or_fence_hit"]),
                    "density": m["composite_reasoning_density"],
                    "decon_max_cos": r.get("decon_max_cos_sim", 0.0),
                }
            )
    with (CLEAN_OUT_DIR / "trajectory_metrics_table.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in traj_dist_rows:
            f.write(json.dumps(row) + "\n")

    # Save versioned audit manifests into corpus_v1/outputs/backflow_audit_v1/
    quarantine_manifest = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_index_info": guard_index_info,
        "external_backflow_decon_summary": {
            k: v
            for k, v in ext_decon_rep.items()
            if k not in ("benchmark_quarantine_summary", "sample_hard_rejected", "sample_borderline_flagged")
        },
        "reasoning_backflow_decon_summary": {
            k: v
            for k, v in rb_decon_rep.items()
            if k not in ("benchmark_quarantine_summary", "sample_hard_rejected", "sample_borderline_flagged")
        },
        "external_triggered_eval_quarantine": {
            bm: {k: v for k, v in info.items() if k != "clean_scoring_eval_ids"}
            for bm, info in ext_decon_rep["benchmark_quarantine_summary"].items()
        },
        "reasoning_triggered_eval_quarantine": {
            bm: {k: v for k, v in info.items() if k != "clean_scoring_eval_ids"}
            for bm, info in rb_decon_rep["benchmark_quarantine_summary"].items()
        },
    }
    (AUDIT_OUT_DIR / "quarantined_eval_items.json").write_text(
        json.dumps(quarantine_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Also save strict clean scoring ID allowlist (excluding ANY question touched by external OR reasoning raw pools!)
    clean_scoring_allowlist: Dict[str, Any] = {}
    for bm in guard_index_info["by_benchmark"]:
        ext_clean_ids = set(ext_decon_rep["benchmark_quarantine_summary"][bm]["clean_scoring_eval_ids"])
        rb_clean_ids = set(rb_decon_rep["benchmark_quarantine_summary"][bm]["clean_scoring_eval_ids"])
        pure_ids = sorted(ext_clean_ids & rb_clean_ids)
        total_bm = guard_index_info["by_benchmark"][bm]
        clean_scoring_allowlist[bm] = {
            "total_eval_items": total_bm,
            "pure_untouched_scoring_count": len(pure_ids),
            "excluded_quarantined_count": total_bm - len(pure_ids),
            "retention_rate": round(len(pure_ids) / float(max(1, total_bm)), 4),
            "pure_scoring_eval_ids": pure_ids,
        }
    (AUDIT_OUT_DIR / "clean_scoring_eval_sets.json").write_text(
        json.dumps(clean_scoring_allowlist, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    full_metrics_report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ratio_design": {
            "total_backflow_share": 0.30,
            "reasoning_backflow_share": 0.20,
            "external_backflow_share": 0.10,
            "preview_2to1_tokens": {
                "reasoning_tokens": rb_tokens_avail,
                "external_tokens": acc_ext_toks,
                "achieved_reasoning_fraction_of_backflow": round(
                    rb_tokens_avail / float(max(1, rb_tokens_avail + acc_ext_toks)), 4
                ),
                "achieved_external_fraction_of_backflow": round(
                    acc_ext_toks / float(max(1, rb_tokens_avail + acc_ext_toks)), 4
                ),
            },
        },
        "dedup_funnels": {
            "reasoning_backflow": rb_funnel,
            "external_backflow": ext_funnel,
        },
        "pool_summaries": {
            "reasoning_before_dedup": rb_before_summary,
            "reasoning_curated_20pct": rb_after_summary,
            "external_before_dedup": ext_before_summary,
            "external_curated_10pct": ext_after_summary,
            "external_numina_curated": ext_numina_summary,
            "external_openr1_curated": ext_openr1_summary,
            "combined_30pct_20R_10E": combined_summary,
        },
        "decon_sample_hits": {
            "external_hard_rejected": ext_decon_rep["sample_hard_rejected"][:20],
            "external_borderline_flagged": ext_decon_rep["sample_borderline_flagged"][:20],
            "reasoning_hard_rejected": rb_decon_rep["sample_hard_rejected"][:10],
        },
    }
    (AUDIT_OUT_DIR / "backflow_metrics_summary.json").write_text(
        json.dumps(full_metrics_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Export stratified Human Audit raw candidates for Phase 6 formatting (after GPU NLL merge!)
    human_audit_bundle = {
        "clean_external_numina_10": _strat_sample(ext_numina_clean, 10, 101),
        "clean_external_openr1_10": _strat_sample(ext_openr1_clean, 10, 102),
        "clean_reasoning_internal_12": _strat_sample(
            [r for r in rb_clean if r["sub_source"] != "dapo_b2_online"], 12, 103
        ),
        "clean_reasoning_dapo_online": _strat_sample(
            [r for r in rb_clean if r["sub_source"] == "dapo_b2_online"], 5, 104
        ),
        "decon_hard_rejected_8": ext_decon_rep["sample_hard_rejected"][:8],
        "decon_borderline_10": ext_decon_rep["sample_borderline_flagged"][:10],
        "low_density_rejected_10": (ext_low_dens[:5] + rb_low_dens[:5]),
    }
    (CLEAN_OUT_DIR / "human_audit_raw_bundle.json").write_text(
        json.dumps(human_audit_bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[DONE] Full backflow curation & 5-level decon audit completed in {time.perf_counter() - t0:.2f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
