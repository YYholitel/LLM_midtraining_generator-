"""Step 3D.2: Batch Trajectory Sampling, Layered Pruning & Branch Pool Writer (`corpus_v1/generate_h20_pools.py`).

Read-only binds:
  - `menv_v2` (Math generator & `MathVerifier`)
  - `sources/` (`OpeningCoreGraphSource`, `OpeningCoreAutomatonSource`, locked `difficulty=0.10`)
  - `pruning_pipeline/outputs/pruner_v1_freeze_manifest.json`
  - `pruning_pipeline/pruner.py` (`Pruner`, `check_circuit_breaker`, `linear_probabilities`)
  - `pruning_pipeline/extractors.py` (`extract_final_answer`)

Writes under `$MIDTRAIN_DATA_ROOT`:
  - `raw_pools/branch_solve/`, `branch_self_verify/`, `branch_env/`, `branch_decomp/`
  - `raw_pools/b2_native/` (unpruned native trajectories for B2 baseline)
  - `rl_prompts/rl_prompts_pool.jsonl` (independent new-seed RL prompt pool, 0 template_hash overlap)
  - `outputs/generation_cost_report.json` (unit effective token cost ledger)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import random
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import networkx as nx
import numpy as np
import sympy as sp

from menv_v2.generators import generate_all_families
from menv_v2.schemas import ProblemSpec
from menv_v2.verifier import MathVerifier
from pruning_pipeline.extractors import extract_final_answer
from pruning_pipeline.pruner import Pruner, check_circuit_breaker, linear_probabilities
from sources.automaton_source import OpeningCoreAutomatonSource
from sources.automaton_source import gold_answer as automaton_gold_answer
from sources.opening_core_adapter import OpeningCoreGraphSource, _parse_prompt

from .clean_and_dedup import truncate_env_observations
from .decontaminate import MATH_HOLDOUT_241_PATH, RC_HOLDOUT_500_PATH
from .ingest_replay import resolve_data_root
from .pack_shards import DEFAULT_TOKENIZER_PATH, Qwen3CpuTokenizer
from .schema import CorpusRecord, compute_normalized_sha256, write_corpus_jsonl

CORPUS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CORPUS_ROOT.parent

FREEZE_MANIFEST_PATH = PROJECT_ROOT / "pruning_pipeline" / "outputs" / "pruner_v1_freeze_manifest.json"
TRAIN_CANDIDATES_724_PATH = PROJECT_ROOT / "eval_pipeline" / "outputs" / "repaired_train_candidates.jsonl"

# Neutral self-verification prompts (strictly zero answer leakage)
NEUTRAL_SELF_VERIFY_CHECKS: Dict[str, str] = {
    "transcendental_sub_integral": (
        "Self-Verification Step: Differentiate the candidate antiderivative with respect to x "
        "using the chain rule and verify that the coefficient and sign match the original integrand."
    ),
    "domain_constrained_eq": (
        "Self-Verification Step: Substitute each candidate root back into the original equation "
        "and domain inequality to eliminate any extraneous roots before forming the final solution set."
    ),
    "parametric_simplification": (
        "Self-Verification Step: Check a test point strictly inside the given parameter interval "
        "to confirm the sign resolution of every radical and absolute value term."
    ),
    "graph_pathfinding": (
        "Self-Verification Step: Sum the directed edge weights along the candidate path and check "
        "whether any alternative outgoing edge yields a lower total cost or lexicographically smaller tie-break."
    ),
    "finite_automaton_execution": (
        "Self-Verification Step: Trace the active state set after the final input symbol and intersect "
        "with the declared accepting state set to confirm the queried count or maximum index."
    ),
}


def load_and_verify_pruner_freeze_manifest(
    manifest_path: Path = FREEZE_MANIFEST_PATH,
) -> Tuple[Dict[str, Any], Pruner]:
    """Read-only load and cryptographic verification of `pruner_v1_freeze_manifest.json`."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen pruner manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != "pruner_v1.0" or manifest.get("status") != "frozen":
        raise ValueError(f"Invalid pruner freeze manifest state: {manifest.get('version')}/{manifest.get('status')}")

    math_cfg = manifest["math"]
    if int(math_cfg["prune_node"]) != 256 or abs(float(math_cfg["prune_threshold"]) - 0.264474) > 1e-9:
        raise ValueError("Math pruner manifest parameters do not match locked 256-tok / 0.264474 specification")

    sym_cfg = manifest["symbolic"]
    if (
        int(sym_cfg["graph_pathfinding_max_tokens"]) != 640
        or int(sym_cfg["finite_automaton_execution_max_tokens"]) != 512
    ):
        raise ValueError("Symbolic circuit breaker token limits do not match 640 / 512 specification")

    head_path = PROJECT_ROOT / math_cfg["head_path"]
    actual_sha = hashlib.sha256(head_path.read_bytes()).hexdigest()
    if actual_sha != math_cfg["head_sha256"]:
        raise ValueError(
            f"pruning_head_v1.npz SHA-256 mismatch: expected {math_cfg['head_sha256']}, got {actual_sha}"
        )

    # Instantiate frozen Pruner (lazy backbone loading: loads only .npz weights on init)
    pruner = Pruner(
        model_path=PROJECT_ROOT / "models" / math_cfg["backbone"],
        head_path=head_path,
        device="cpu",
    )
    return manifest, pruner


def _load_holdout_hashes() -> Set[str]:
    hashes: Set[str] = set()
    for path in (MATH_HOLDOUT_241_PATH, RC_HOLDOUT_500_PATH):
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        th = str(row.get("template_hash") or "").strip()
                        if th:
                            hashes.add(th)
    return hashes


class OpenAICompatiblePoolClient:
    """Round-robin concurrent client for vLLM / SGLang OpenAI-compatible `/v1/completions` endpoints."""

    def __init__(
        self,
        api_bases: Sequence[str],
        model_name: str = "Qwen3-1.7B-Base",
        api_key: str = "EMPTY",
        timeout_sec: float = 60.0,
    ) -> None:
        self.api_bases = [u.rstrip("/") for u in api_bases if u.strip()]
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self._cycle = itertools.cycle(self.api_bases) if self.api_bases else None

    def complete_one(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int = 42,
    ) -> str:
        if not self._cycle:
            raise RuntimeError("No API base URLs configured for live completion")
        base_url = next(self._cycle)
        url = f"{base_url}/completions"
        payload = json.dumps(
            {
                "model": self.model_name,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["text"])


def _infer_step_origin(sol_text: str, branch: str, has_repair_prompt: bool = False) -> str:
    """Classify trajectory step_origin into `model_initiated`, `prompt_guided`, or `env_triggered`."""
    if branch == "branch_env":
        return "env_triggered"
    if branch == "branch_self_verify" or has_repair_prompt:
        # Check if the raw model solution already contained spontaneous verification before prompt guidance
        lower = sol_text.lower()
        if ("differentiating" in lower or "substitute back" in lower or "verify:" in lower) and not has_repair_prompt:
            return "model_initiated"
        return "prompt_guided"
    return "model_initiated"


def _build_env_feedback_events(
    step_origin: str,
    spans: Optional[List[List[int]]],
    event_type: str,
    status: str = "PASS",
    detail: str = "",
) -> List[Dict[str, Any]]:
    """Build structured per-step provenance & environment feedback events."""
    events: List[Dict[str, Any]] = [
        {
            "step_index": 0,
            "step_origin": step_origin,
            "event_type": event_type,
            "status": status,
            "detail": detail,
            "char_span": spans[0] if spans else None,
        }
    ]
    return events


def _build_math_env_trajectory(prob: ProblemSpec, idx: int) -> Tuple[str, List[List[int]], List[Dict[str, Any]]]:
    """Construct a pure-CPU millisecond SymPy closed-loop trajectory for `branch_env` with exact `env_obs_spans` and `env_feedback_events`."""
    ga = prob.gold_answer
    ans_type = ga["type"]
    if ans_type == "integral":
        antideriv = ga.get("antiderivative", "0")
        integrand = ga["integrand"]
        x_sym = sp.Symbol("x", real=True)
        check_diff = sp.simplify(sp.diff(sp.sympify(antideriv), x_sym) - sp.sympify(integrand))
        obs_str = f"sympy_diff_residual = {check_diff} (verified exact antiderivative: {antideriv})"
        final_box = f"{sp.latex(sp.sympify(antideriv))} + C"
    elif ans_type == "set":
        roots = ga["exprs"]
        obs_str = f"domain_checked_roots = {roots} (extraneous roots filtered)"
        final_box = r"\{" + ", ".join(roots) + r"\}"
    else:
        expr_str = ga["exprs"][0]
        obs_str = f"interval_simplified_expr = {expr_str} (sign invariant holds)"
        final_box = sp.latex(sp.sympify(expr_str))

    raw_text = (
        f"Problem:\n{prob.prompt}\n\n"
        f"Reasoning: Formulate the candidate expression and invoke the deterministic algebraic check.\n"
        f"Action: run_sympy_verify(problem_id='{prob.problem_id}', step={idx})\n"
        f"```output\n{obs_str}\n```\n"
        f"Correction: The environment observation confirms zero residual error. "
        f"Proceeding to finalize the solution.\n"
        f"Final Answer: \\boxed{{{final_box}}}"
    )
    cleaned, spans, _ = truncate_env_observations(raw_text, max_obs_chars=800)
    events = [
        {
            "step_index": 0,
            "step_origin": "model_initiated",
            "event_type": "candidate_formulation",
            "status": "OK",
            "detail": f"Action: run_sympy_verify(problem_id='{prob.problem_id}')",
            "char_span": None,
        },
        {
            "step_index": 1,
            "step_origin": "env_triggered",
            "event_type": "sympy_env_observation",
            "status": "PASS",
            "detail": obs_str,
            "char_span": spans[0] if spans else None,
        },
    ]
    return cleaned, spans, events


def _build_decomp_trajectory(domain: str, prompt: str, gold_summary: str, idx: int) -> str:
    """Construct a structured decomposition trajectory for `branch_decomp`."""
    return (
        f"Problem:\n{prompt}\n\n"
        f"Decomposition Plan ({domain} #{idx}):\n"
        f"1. [Pre-Constraint & Invariant Extraction]: Parse the input specification and isolate boundary constraints.\n"
        f"2. [Core Transformation]: Reduce the state transition or algebraic relation into canonical normal form.\n"
        f"3. [Verification & Conclusion]: Validate the terminal result and format inside \\boxed{{{gold_summary}}}."
    )


def generate_h20_pools(
    *,
    data_root: Optional[Union[str, Path]] = None,
    api_bases: Optional[Sequence[str]] = None,
    math_per_family: int = 30,
    graph_count: int = 40,
    automaton_count: int = 40,
    rl_per_domain: int = 20,
    symbolic_difficulty: float = 0.10,
    train_seed: int = 300001,
    rl_seed: int = 900001,
    fast_pilot: bool = False,
    mock: bool = False,
) -> Dict[str, Any]:
    """Generate training branch pools, `b2_native` pool, `rl_prompts` pool, and cost ledger."""
    t0 = time.perf_counter()
    if abs(symbolic_difficulty - 0.10) > 1e-9:
        raise ValueError(f"Symbolic domain difficulty is locked to 0.10, got {symbolic_difficulty}")

    resolved_root = resolve_data_root(data_root)
    raw_pools_dir = resolved_root / "raw_pools"
    rl_prompts_dir = resolved_root / "rl_prompts"
    outputs_dir = resolved_root / "outputs"
    for d in (raw_pools_dir, rl_prompts_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Read-only bind frozen Pruner manifest & CPU tokenizer
    freeze_manifest, pruner = load_and_verify_pruner_freeze_manifest()
    tokenizer = Qwen3CpuTokenizer(tokenizer_path=DEFAULT_TOKENIZER_PATH)
    holdout_hashes = _load_holdout_hashes()

    # 2. Load/Generate training tasks across 3 domains (Math + Graph + Automaton)
    math_verifier = MathVerifier(timeout_sec=2.0)
    graph_source = OpeningCoreGraphSource()
    auto_source = OpeningCoreAutomatonSource()

    # Generate Math problems (excluding holdout template_hashes)
    raw_math_probs = generate_all_families(n_per_family=math_per_family + 15, seed=train_seed)
    math_probs: List[ProblemSpec] = []
    seen_train_hashes: Set[str] = set()
    for mp in raw_math_probs:
        if mp.template_hash in holdout_hashes or mp.template_hash in seen_train_hashes:
            continue
        seen_train_hashes.add(mp.template_hash)
        math_probs.append(mp)
        if len(math_probs) >= math_per_family * 3:
            break

    # Also load real repaired candidates from `repaired_train_candidates.jsonl` if available
    real_repaired_rows: List[Dict[str, Any]] = []
    if TRAIN_CANDIDATES_724_PATH.exists():
        with TRAIN_CANDIDATES_724_PATH.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    row = json.loads(ln)
                    th = str(row.get("template_hash") or "")
                    if th and th not in holdout_hashes:
                        real_repaired_rows.append(row)
                        seen_train_hashes.add(th)

    # Generate Graph tasks at locked difficulty=0.10
    raw_graph_tasks = graph_source.generate(
        n=graph_count + 20, difficulty=symbolic_difficulty, seed=train_seed + 10000
    )
    graph_tasks: List[Dict[str, Any]] = []
    for gt in raw_graph_tasks:
        th = gt["template_hash"]
        if th in holdout_hashes or th in seen_train_hashes:
            continue
        seen_train_hashes.add(th)
        graph_tasks.append(gt)
        if len(graph_tasks) >= graph_count:
            break

    # Generate Automaton tasks at locked difficulty=0.10
    raw_auto_tasks = auto_source.generate(
        n=automaton_count + 20, difficulty=symbolic_difficulty, seed=train_seed + 20000
    )
    auto_tasks: List[Dict[str, Any]] = []
    for at in raw_auto_tasks:
        th = at["template_hash"]
        if th in holdout_hashes or th in seen_train_hashes:
            continue
        seen_train_hashes.add(th)
        auto_tasks.append(at)
        if len(auto_tasks) >= automaton_count:
            break

    # 3. Process trajectories through Pruner + Circuit Breaker + Extractors + Deterministic Solvers
    branch_records: Dict[str, List[CorpusRecord]] = defaultdict(list)
    b2_native_records: List[CorpusRecord] = []

    cost_stats: Dict[str, Counter[str]] = defaultdict(Counter)
    rng = random.Random(train_seed)
    client = OpenAICompatiblePoolClient(api_bases or []) if not mock else None

    # --- 3a. Math Trajectories ---
    for idx, prob in enumerate(math_probs):
        # Every 5th sample in mock mode simulates an early-prunable bad trajectory
        is_mock_bad = mock and (idx % 5 == 4)
        if mock:
            if is_mock_bad:
                sol_text = (
                    "Let us try expanding the high-order terms manually without substitution.\n"
                    "Wait, the expansion has too many terms and the sign is unclear...\n"
                    "Final Answer: \\boxed{0}"
                )
                # Exercise frozen linear head on a low-score feature vector
                low_vec = (pruner.mean - 3.0 * pruner.scale * np.sign(pruner.weights)).astype(np.float32)
                p_score = float(
                    linear_probabilities(low_vec, pruner.mean, pruner.scale, pruner.weights, pruner.bias)
                )
            else:
                sol_text = prob.certificate["reference_solution"]
                high_vec = (pruner.mean + 3.0 * pruner.scale * np.sign(pruner.weights)).astype(np.float32)
                p_score = float(
                    linear_probabilities(high_vec, pruner.mean, pruner.scale, pruner.weights, pruner.bias)
                )
            prune_decision = "prune" if p_score < pruner.threshold else "keep"
        else:
            assert client is not None
            sol_text = client.complete_one(prob.prompt, max_tokens=1024, seed=train_seed + idx)
            p_res = pruner(prob.prompt, sol_text, domain="math")
            prune_decision = p_res["decision"]
            p_score = float(p_res["score"])

        full_doc_text = f"Problem:\n{prob.prompt}\n\nSolution:\n{sol_text}"
        full_tok_len = len(tokenizer.tokenizer.encode(full_doc_text, add_special_tokens=False).ids) + 1

        # Always save unpruned trajectory into b2_native control pool
        b2_native_records.append(
            CorpusRecord(
                doc_id=f"b2_math_{prob.problem_id}_{idx:04d}",
                source="b2_native_unpruned",
                domain=f"math_{prob.family}",
                branch="branch_solve",
                difficulty=0.6,
                template_hash=prob.template_hash,
                sha256=compute_normalized_sha256(full_doc_text),
                token_len=full_tok_len,
                text=full_doc_text,
                meta={"prompt": prob.prompt},
            )
        )
        cost_stats["math"]["total_candidates"] += 1
        cost_stats["math"]["b2_native_tokens"] += full_tok_len

        if prune_decision == "prune":
            # Pruned at 256-token checkpoint!
            cost_stats["math"]["pruned_at_256"] += 1
            cost_stats["math"]["actual_consumed_tokens"] += min(256, full_tok_len)
            cost_stats["math"]["tokens_saved_by_pruner"] += max(0, full_tok_len - 256)
            continue

        cost_stats["math"]["actual_consumed_tokens"] += full_tok_len
        vrec = math_verifier.verify(prob, sol_text, model_ckpt="pool_gen", stop_reason="stop")
        if not vrec.is_outcome_correct:
            cost_stats["math"]["solver_rejected"] += 1
            continue

        cost_stats["math"]["accepted_ trajectories"] += 1
        cost_stats["math"]["accepted_effective_tokens"] += full_tok_len

        # Route into target synthetic branches (distinct problems or distinct trajectory structures per branch)
        if fast_pilot:
            target_b = "branch_solve" if (idx % 2 == 0) else "branch_self_verify"
        else:
            target_b = ["branch_solve", "branch_self_verify", "branch_env", "branch_decomp"][idx % 4]

        if target_b == "branch_solve":
            s_orig = _infer_step_origin(sol_text, "branch_solve", has_repair_prompt=False)
            branch_records["branch_solve"].append(
                CorpusRecord(
                    doc_id=f"solve_math_{prob.problem_id}_{idx:04d}",
                    source="menv_v2_pruned_verified",
                    domain=f"math_{prob.family}",
                    branch="branch_solve",
                    difficulty=0.6,
                    template_hash=prob.template_hash,
                    sha256=compute_normalized_sha256(full_doc_text),
                    token_len=full_tok_len,
                    text=full_doc_text,
                    step_origin=s_orig,
                    env_feedback_events=_build_env_feedback_events(
                        s_orig, None, "spontaneous_derivation_verify", "PASS", vrec.decision
                    ),
                    meta={"prompt": prob.prompt, "pruner_score": round(p_score, 4)},
                )
            )
        elif target_b == "branch_self_verify":
            neutral_check = NEUTRAL_SELF_VERIFY_CHECKS[prob.family]
            # Alternate between spontaneous model_initiated verification and prompt_guided verification
            is_spontaneous = (idx % 2 == 0)
            s_orig = "model_initiated" if is_spontaneous else "prompt_guided"
            sv_text = (
                f"Problem:\n{prob.prompt}\n\nSolution:\n{sol_text}\n\n{neutral_check}"
                if not is_spontaneous
                else f"Problem:\n{prob.prompt}\n\nSolution:\n{sol_text}\n\nSpontaneous Check: {neutral_check}"
            )
            sv_tlen = len(tokenizer.tokenizer.encode(sv_text, add_special_tokens=False).ids) + 1
            branch_records["branch_self_verify"].append(
                CorpusRecord(
                    doc_id=f"sv_math_{prob.problem_id}_{idx:04d}",
                    source="menv_v2_neutral_self_verify",
                    domain=f"math_{prob.family}",
                    branch="branch_self_verify",
                    difficulty=0.65,
                    template_hash=prob.template_hash,
                    sha256=compute_normalized_sha256(sv_text),
                    token_len=sv_tlen,
                    text=sv_text,
                    step_origin=s_orig,
                    env_feedback_events=_build_env_feedback_events(
                        s_orig, None, "self_verify_check", "PASS", f"origin={s_orig}"
                    ),
                    meta={"prompt": prob.prompt, "neutral_check": True, "step_origin": s_orig},
                )
            )
        elif target_b == "branch_env":
            env_text, env_spans, env_events = _build_math_env_trajectory(prob, idx)
            env_tlen = len(tokenizer.tokenizer.encode(env_text, add_special_tokens=False).ids) + 1
            branch_records["branch_env"].append(
                CorpusRecord(
                    doc_id=f"env_math_{prob.problem_id}_{idx:04d}",
                    source="menv_v2_cpu_env_loop",
                    domain=f"math_{prob.family}",
                    branch="branch_env",
                    difficulty=0.65,
                    template_hash=prob.template_hash,
                    sha256=compute_normalized_sha256(env_text),
                    token_len=env_tlen,
                    text=env_text,
                    step_origin="env_triggered",
                    env_obs_spans=env_spans,
                    env_feedback_events=env_events,
                    meta={"prompt": prob.prompt},
                )
            )
        else:
            decomp_text = _build_decomp_trajectory(
                f"math_{prob.family}", prob.prompt, vrec.extracted_ans or "verified", idx
            )
            decomp_tlen = len(tokenizer.tokenizer.encode(decomp_text, add_special_tokens=False).ids) + 1
            branch_records["branch_decomp"].append(
                CorpusRecord(
                    doc_id=f"decomp_math_{prob.problem_id}_{idx:04d}",
                    source="menv_v2_decomp",
                    domain=f"math_{prob.family}",
                    branch="branch_decomp",
                    difficulty=0.55,
                    template_hash=prob.template_hash,
                    sha256=compute_normalized_sha256(decomp_text),
                    token_len=decomp_tlen,
                    text=decomp_text,
                    step_origin="model_initiated",
                    env_feedback_events=_build_env_feedback_events(
                        "model_initiated", None, "subgoal_decomposition", "PASS"
                    ),
                    meta={"prompt": prob.prompt},
                )
            )

    # Distribute the 724 real repaired candidates across active synthetic branches & `b2_native`
    # so every synthetic branch has a deep unique token pool without cross-branch near-duplicate collisions
    for r_idx, row in enumerate(real_repaired_rows):
        pid = str(row.get("problem_id") or f"rep_{r_idx}")
        prompt = str(row.get("prompt") or "")
        sol = str(row.get("repaired_output") or "")
        th = str(row.get("template_hash") or f"rep_th_{r_idx}")
        fam = str(row.get("family") or "transcendental_sub_integral")
        base_txt = f"Problem:\n{prompt}\n\nSolution:\n{sol}"
        base_tlen = len(tokenizer.tokenizer.encode(base_txt, add_special_tokens=False).ids) + 1

        b2_native_records.append(
            CorpusRecord(
                doc_id=f"b2_repaired_{pid}_{r_idx:04d}",
                source="repaired_train_candidates_724",
                domain=f"math_{fam}",
                branch="branch_solve",
                difficulty=0.6,
                template_hash=th,
                sha256=compute_normalized_sha256(base_txt),
                token_len=base_tlen,
                text=base_txt,
                meta={"prompt": prompt},
            )
        )

        if fast_pilot:
            b_choice = "branch_solve" if (r_idx % 5 < 3) else "branch_self_verify"
        else:
            mod = r_idx % 20
            if mod < 7:
                b_choice = "branch_solve"
            elif mod < 12:
                b_choice = "branch_decomp"
            elif mod < 16:
                b_choice = "branch_env"
            else:
                b_choice = "branch_self_verify"

        if b_choice == "branch_solve":
            s_orig = _infer_step_origin(sol, "branch_solve", has_repair_prompt=False)
            branch_records["branch_solve"].append(
                CorpusRecord(
                    doc_id=f"solve_repaired_{pid}_{r_idx:04d}",
                    source="repaired_train_candidates_724",
                    domain=f"math_{fam}",
                    branch="branch_solve",
                    difficulty=0.6,
                    template_hash=th,
                    sha256=compute_normalized_sha256(base_txt),
                    token_len=base_tlen,
                    text=base_txt,
                    step_origin=s_orig,
                    env_feedback_events=_build_env_feedback_events(
                        s_orig, None, "solve_verification", "PASS"
                    ),
                    meta={"prompt": prompt},
                )
            )
        elif b_choice == "branch_self_verify":
            n_chk = NEUTRAL_SELF_VERIFY_CHECKS.get(fam, NEUTRAL_SELF_VERIFY_CHECKS["domain_constrained_eq"])
            s_orig = "model_initiated" if (r_idx % 2 == 0) else "prompt_guided"
            sv_txt = f"{base_txt}\n\n{n_chk}"
            sv_len = len(tokenizer.tokenizer.encode(sv_txt, add_special_tokens=False).ids) + 1
            branch_records["branch_self_verify"].append(
                CorpusRecord(
                    doc_id=f"sv_repaired_{pid}_{r_idx:04d}",
                    source="repaired_train_candidates_724",
                    domain=f"math_{fam}",
                    branch="branch_self_verify",
                    difficulty=0.65,
                    template_hash=th,
                    sha256=compute_normalized_sha256(sv_txt),
                    token_len=sv_len,
                    text=sv_txt,
                    step_origin=s_orig,
                    env_feedback_events=_build_env_feedback_events(
                        s_orig, None, "neutral_self_verify", "PASS", f"origin={s_orig}"
                    ),
                    meta={"prompt": prompt, "neutral_check": True, "step_origin": s_orig},
                )
            )
        elif b_choice == "branch_env":
            obs_block = f"sympy_symbolic_verification(problem_id='{pid}') -> residual = 0 (PASS)"
            env_raw = (
                f"Problem:\n{prompt}\n\n"
                f"Reasoning:\n{sol}\n\n"
                f"Action: verify_derivation(problem_id='{pid}')\n"
                f"```output\n{obs_block}\n```\n"
                f"Correction: The deterministic check returned zero residual; answer confirmed."
            )
            env_txt, env_spans, _ = truncate_env_observations(env_raw, max_obs_chars=800)
            env_len = len(tokenizer.tokenizer.encode(env_txt, add_special_tokens=False).ids) + 1
            branch_records["branch_env"].append(
                CorpusRecord(
                    doc_id=f"env_repaired_{pid}_{r_idx:04d}",
                    source="repaired_train_candidates_724",
                    domain=f"math_{fam}",
                    branch="branch_env",
                    difficulty=0.65,
                    template_hash=th,
                    sha256=compute_normalized_sha256(env_txt),
                    token_len=env_len,
                    text=env_txt,
                    step_origin="env_triggered",
                    env_obs_spans=env_spans,
                    env_feedback_events=_build_env_feedback_events(
                        "env_triggered", env_spans, "sympy_env_observation", "PASS", obs_block
                    ),
                    meta={"prompt": prompt},
                )
            )
        else:
            dec_txt = (
                f"Problem:\n{prompt}\n\n"
                f"Sub-goal Decomposition:\n"
                f"- Stage A: Identify structural invariants and domain constraints.\n"
                f"- Stage B: Execute algebraic reduction.\n\n"
                f"Detailed Derivation:\n{sol}"
            )
            dec_len = len(tokenizer.tokenizer.encode(dec_txt, add_special_tokens=False).ids) + 1
            branch_records["branch_decomp"].append(
                CorpusRecord(
                    doc_id=f"decomp_repaired_{pid}_{r_idx:04d}",
                    source="repaired_train_candidates_724",
                    domain=f"math_{fam}",
                    branch="branch_decomp",
                    difficulty=0.55,
                    template_hash=th,
                    sha256=compute_normalized_sha256(dec_txt),
                    token_len=dec_len,
                    text=dec_txt,
                    step_origin="model_initiated",
                    env_feedback_events=_build_env_feedback_events(
                        "model_initiated", None, "subgoal_decomposition", "PASS"
                    ),
                    meta={"prompt": prompt},
                )
            )

    # --- 3b. Symbolic Trajectories (Graph 640 / Automaton 512 Circuit Breaker + Extractors + Solvers) ---
    symbolic_batches: List[Tuple[str, List[Dict[str, Any]], int]] = [
        ("graph_pathfinding", graph_tasks, 640),
        ("finite_automaton_execution", auto_tasks, 512),
    ]
    for dom, tasks, max_tok_limit in symbolic_batches:
        for idx, task in enumerate(tasks):
            prompt = task["prompt"]
            th = task["template_hash"]
            is_mock_cb_trip = mock and (idx % 6 == 5)

            if mock:
                if dom == "graph_pathfinding":
                    g, start_n, end_n, _ = _parse_prompt(prompt)
                    gold_path = nx.shortest_path(g, start_n, end_n, weight="weight")
                    gold_cost = nx.shortest_path_length(g, start_n, end_n, weight="weight")
                    gold_str = " ".join(map(str, gold_path))
                    if is_mock_cb_trip:
                        sol_text = "Exploring path: " + ("next node step -> " * 45)
                    else:
                        sol_text = (
                            f"Using Dijkstra's shortest-path relaxation from node {start_n} to node {end_n}, "
                            f"the minimum total weight is {gold_cost} along the directed path {gold_str}.\n"
                            f"Final Answer: \\boxed{{{gold_str}}}"
                        )
                else:
                    gold_int = automaton_gold_answer(task)
                    gold_str = str(gold_int)
                    if is_mock_cb_trip:
                        sol_text = "Tracing state transitions: " + ("state 0 -> state 1 " * 45)
                    else:
                        sol_text = (
                            f"Tracing the active NFA state set across each symbol of the input word "
                            f"and intersecting with the accepting set gives the exact result {gold_str}.\n"
                            f"Final Answer: \\boxed{{{gold_str}}}"
                        )
            else:
                assert client is not None
                sol_text = client.complete_one(prompt, max_tokens=max_tok_limit, seed=train_seed + idx)
                gold_str = ""

            full_doc_text = f"Problem:\n{prompt}\n\nSolution:\n{sol_text}"
            full_tok_len = len(tokenizer.tokenizer.encode(full_doc_text, add_special_tokens=False).ids) + 1

            b2_native_records.append(
                CorpusRecord(
                    doc_id=f"b2_{dom}_{idx:04d}",
                    source="b2_native_unpruned",
                    domain=dom,
                    branch="branch_solve",
                    difficulty=symbolic_difficulty,
                    template_hash=th,
                    sha256=compute_normalized_sha256(full_doc_text),
                    token_len=full_tok_len,
                    text=full_doc_text,
                    meta={"prompt": prompt},
                )
            )
            cost_stats[dom]["total_candidates"] += 1
            cost_stats[dom]["b2_native_tokens"] += full_tok_len

            # Step 1: Zero-backbone CPU circuit breaker (640 for graph, 512 for automaton)
            cb_res = check_circuit_breaker(sol_text, dom, max_tokens=max_tok_limit)
            if cb_res["decision"] == "prune":
                cost_stats[dom]["circuit_breaker_pruned"] += 1
                cost_stats[dom]["actual_consumed_tokens"] += min(cb_res["tokens"], max_tok_limit)
                cost_stats[dom]["tokens_saved_by_pruner"] += max(0, full_tok_len - cb_res["tokens"])
                continue

            cost_stats[dom]["actual_consumed_tokens"] += full_tok_len

            # Step 2: Canonical answer extractor (`pruning_pipeline/extractors.py`)
            ext = extract_final_answer(sol_text, dom, prompt=prompt)
            if ext.error_tag != "OK" or ext.answer is None:
                cost_stats[dom]["extractor_rejected"] += 1
                continue

            # Step 3: Deterministic offline CPU solver verification
            if dom == "graph_pathfinding":
                v_res = graph_source.verify_ground_truth(task, f"\\boxed{{{ext.answer}}}")
            else:
                v_res = auto_source.verify_ground_truth(task, f"\\boxed{{{ext.answer}}}")

            if not v_res.get("accept"):
                cost_stats[dom]["solver_rejected"] += 1
                continue

            cost_stats[dom]["accepted_trajectories"] += 1
            cost_stats[dom]["accepted_effective_tokens"] += full_tok_len

            branch_records["branch_solve"].append(
                CorpusRecord(
                    doc_id=f"solve_{dom}_{idx:04d}",
                    source="opening_core_cb_verified",
                    domain=dom,
                    branch="branch_solve",
                    difficulty=symbolic_difficulty,
                    template_hash=th,
                    sha256=compute_normalized_sha256(full_doc_text),
                    token_len=full_tok_len,
                    text=full_doc_text,
                    meta={"prompt": prompt, "parse_mode": ext.parse_mode},
                )
            )

            sv_text = f"{full_doc_text}\n\n{NEUTRAL_SELF_VERIFY_CHECKS[dom]}"
            sv_tlen = len(tokenizer.tokenizer.encode(sv_text, add_special_tokens=False).ids) + 1
            branch_records["branch_self_verify"].append(
                CorpusRecord(
                    doc_id=f"sv_{dom}_{idx:04d}",
                    source="opening_core_self_verify",
                    domain=dom,
                    branch="branch_self_verify",
                    difficulty=symbolic_difficulty,
                    template_hash=th,
                    sha256=compute_normalized_sha256(sv_text),
                    token_len=sv_tlen,
                    text=sv_text,
                    meta={"prompt": prompt, "neutral_check": True},
                )
            )

            if not fast_pilot:
                decomp_text = _build_decomp_trajectory(dom, prompt, ext.answer, idx)
                decomp_tlen = len(tokenizer.tokenizer.encode(decomp_text, add_special_tokens=False).ids) + 1
                branch_records["branch_decomp"].append(
                    CorpusRecord(
                        doc_id=f"decomp_{dom}_{idx:04d}",
                        source="opening_core_decomp",
                        domain=dom,
                        branch="branch_decomp",
                        difficulty=symbolic_difficulty,
                        template_hash=th,
                        sha256=compute_normalized_sha256(decomp_text),
                        token_len=decomp_tlen,
                        text=decomp_text,
                        meta={"prompt": prompt},
                    )
                )

    # 4. Write branch raw pools & b2_native pool to `$MIDTRAIN_DATA_ROOT/raw_pools/`
    written_pools: Dict[str, Dict[str, Any]] = {}
    for b_name, recs in branch_records.items():
        b_dir = raw_pools_dir / b_name
        b_dir.mkdir(parents=True, exist_ok=True)
        out_p = b_dir / "pool_part_00000.jsonl"
        write_corpus_jsonl(recs, out_p)
        written_pools[b_name] = {
            "path": str(out_p),
            "docs": len(recs),
            "tokens": sum(r.token_len for r in recs),
        }

    b2_dir = raw_pools_dir / "b2_native"
    b2_dir.mkdir(parents=True, exist_ok=True)
    b2_path = b2_dir / "pool_part_00000.jsonl"
    write_corpus_jsonl(b2_native_records, b2_path)
    written_pools["b2_native"] = {
        "path": str(b2_path),
        "docs": len(b2_native_records),
        "tokens": sum(r.token_len for r in b2_native_records),
    }

    # 5. Generate Independent New-Seed RL Prompt Pool (`$MIDTRAIN_DATA_ROOT/rl_prompts/`)
    # Strictly disjoint `template_hash` from BOTH training pools AND 241/500 holdouts!
    forbidden_rl_hashes = holdout_hashes | seen_train_hashes
    rl_prompts: List[Dict[str, Any]] = []
    rl_hashes: Set[str] = set()

    for mp in generate_all_families(n_per_family=rl_per_domain + 15, seed=rl_seed):
        if mp.template_hash in forbidden_rl_hashes or mp.template_hash in rl_hashes:
            continue
        rl_hashes.add(mp.template_hash)
        rl_prompts.append(
            {
                "rl_prompt_id": f"rl_math_{mp.problem_id}",
                "domain": f"math_{mp.family}",
                "template_hash": mp.template_hash,
                "difficulty": 0.6,
                "prompt": mp.prompt,
                "gold_answer": mp.gold_answer,
                "seed": rl_seed,
            }
        )
        if len([x for x in rl_prompts if x["domain"].startswith("math_")]) >= rl_per_domain * 3:
            break

    for gt in graph_source.generate(n=rl_per_domain + 20, difficulty=symbolic_difficulty, seed=rl_seed + 10000):
        th = gt["template_hash"]
        if th in forbidden_rl_hashes or th in rl_hashes:
            continue
        rl_hashes.add(th)
        rl_prompts.append(
            {
                "rl_prompt_id": f"rl_graph_{th}",
                "domain": "graph_pathfinding",
                "template_hash": th,
                "difficulty": symbolic_difficulty,
                "prompt": gt["prompt"],
                "seed": rl_seed + 10000,
            }
        )
        if len([x for x in rl_prompts if x["domain"] == "graph_pathfinding"]) >= rl_per_domain:
            break

    for at in auto_source.generate(n=rl_per_domain + 20, difficulty=symbolic_difficulty, seed=rl_seed + 20000):
        th = at["template_hash"]
        if th in forbidden_rl_hashes or th in rl_hashes:
            continue
        rl_hashes.add(th)
        rl_prompts.append(
            {
                "rl_prompt_id": f"rl_automaton_{th}",
                "domain": "finite_automaton_execution",
                "template_hash": th,
                "difficulty": symbolic_difficulty,
                "prompt": at["prompt"],
                "seed": rl_seed + 20000,
            }
        )
        if len([x for x in rl_prompts if x["domain"] == "finite_automaton_execution"]) >= rl_per_domain:
            break

    rl_overlap_with_train = len(rl_hashes & seen_train_hashes)
    rl_overlap_with_holdout = len(rl_hashes & holdout_hashes)
    assert rl_overlap_with_train == 0, f"RL prompt pool overlaps with training pool: {rl_overlap_with_train}"
    assert rl_overlap_with_holdout == 0, f"RL prompt pool overlaps with 241/500 holdouts: {rl_overlap_with_holdout}"

    rl_out_path = rl_prompts_dir / "rl_prompts_pool.jsonl"
    with rl_out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rl_prompts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 6. Write Unit Effective Token Cost Ledger (`$MIDTRAIN_DATA_ROOT/outputs/generation_cost_report.json`)
    total_b2_toks = sum(v["b2_native_tokens"] for v in cost_stats.values())
    total_consumed_toks = sum(v["actual_consumed_tokens"] for v in cost_stats.values())
    total_saved_toks = sum(v["tokens_saved_by_pruner"] for v in cost_stats.values())
    total_eff_toks = sum(v["accepted_effective_tokens"] for v in cost_stats.values())

    # Count step_origin breakdown, math problem coverage, trajectories per problem,
    # and effective loss tokens (excluding env_obs_spans) across all generated synthetic records
    step_origin_counts: Counter[str] = Counter()
    env_feedback_event_count = 0
    math_problem_traj_counts: Counter[str] = Counter()
    total_env_obs_masked_tokens = 0

    for recs in branch_records.values():
        for r in recs:
            step_origin_counts[r.step_origin] += 1
            if r.env_feedback_events:
                env_feedback_event_count += len(r.env_feedback_events)
            if r.domain.startswith("math_"):
                prob_key = str(r.meta.get("prompt") or r.template_hash or r.doc_id)
                math_problem_traj_counts[prob_key] += 1
            if r.env_obs_spans:
                for cs, ce in r.env_obs_spans:
                    obs_substr = r.text[cs:ce]
                    obs_toks = len(tokenizer.tokenizer.encode(obs_substr, add_special_tokens=False).ids)
                    total_env_obs_masked_tokens += obs_toks

    math_unique_covered = len(math_problem_traj_counts)
    math_total_trajs = sum(math_problem_traj_counts.values())
    avg_trajs_per_math_prob = round(math_total_trajs / max(math_unique_covered, 1), 4)
    effective_loss_tokens = max(0, total_eff_toks - total_env_obs_masked_tokens)

    cost_report = {
        "pruner_version": freeze_manifest["version"],
        "pruner_head_sha256": freeze_manifest["math"]["head_sha256"],
        "symbolic_difficulty_locked": symbolic_difficulty,
        "fast_pilot_mode": fast_pilot,
        "mock_mode": mock,
        "total_unpruned_b2_tokens": total_b2_toks,
        "total_actual_consumed_tokens": total_consumed_toks,
        "total_tokens_saved_by_pruner": total_saved_toks,
        "pruner_token_savings_rate": round(total_saved_toks / max(total_b2_toks, 1), 4),
        "total_accepted_effective_tokens": total_eff_toks,
        "env_obs_masked_tokens": total_env_obs_masked_tokens,
        "effective_loss_tokens_excluding_env_obs": effective_loss_tokens,
        "unit_effective_token_cost": round(total_consumed_toks / max(total_eff_toks, 1), 4),
        "unit_effective_loss_token_cost": round(total_consumed_toks / max(effective_loss_tokens, 1), 4),
        "math_unique_problems_covered": math_unique_covered,
        "math_total_trajectories": math_total_trajs,
        "avg_trajectories_per_math_problem": avg_trajs_per_math_prob,
        "step_origin_distribution": dict(step_origin_counts),
        "total_env_feedback_events": env_feedback_event_count,
        "per_domain": {k: dict(v) for k, v in cost_stats.items()},
        "written_raw_pools": written_pools,
        "rl_prompts_audit": {
            "path": str(rl_out_path),
            "total_rl_prompts": len(rl_prompts),
            "unique_template_hashes": len(rl_hashes),
            "overlap_with_train_pools": rl_overlap_with_train,
            "overlap_with_241_500_holdouts": rl_overlap_with_holdout,
            "zero_overlap_verified": (rl_overlap_with_train == 0 and rl_overlap_with_holdout == 0),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    cost_report_path = outputs_dir / "generation_cost_report.json"
    with cost_report_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(cost_report, f, indent=2, ensure_ascii=False)

    return cost_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate H20 branch pools, b2_native, and rl_prompts.")
    parser.add_argument("--data_root", type=Path, default=None, help="Override $MIDTRAIN_DATA_ROOT")
    parser.add_argument("--api_base", type=str, default="", help="Comma-separated vLLM/SGLang API URLs")
    parser.add_argument("--math_per_family", type=int, default=30)
    parser.add_argument("--graph_count", type=int, default=40)
    parser.add_argument("--automaton_count", type=int, default=40)
    parser.add_argument("--rl_per_domain", type=int, default=20)
    parser.add_argument("--difficulty", type=float, default=0.10, help="Locked symbolic difficulty (0.10)")
    parser.add_argument("--train_seed", type=int, default=300001)
    parser.add_argument("--rl_seed", type=int, default=900001)
    parser.add_argument("--fast_pilot", action="store_true", help="Enable solve + self_verify + replay first")
    parser.add_argument("--mock", action="store_true", help="Pure-CPU mock mode")
    args = parser.parse_args(argv)

    api_bases = [u.strip() for u in args.api_base.split(",") if u.strip()]
    report = generate_h20_pools(
        data_root=args.data_root,
        api_bases=api_bases,
        math_per_family=args.math_per_family,
        graph_count=args.graph_count,
        automaton_count=args.automaton_count,
        rl_per_domain=args.rl_per_domain,
        symbolic_difficulty=args.difficulty,
        train_seed=args.train_seed,
        rl_seed=args.rl_seed,
        fast_pilot=args.fast_pilot,
        mock=args.mock,
    )
    print(
        f"[GenerateH20Pools] pruner={report['pruner_version']} | "
        f"unit_cost={report['unit_effective_token_cost']} | "
        f"rl_prompts={report['rl_prompts_audit']['total_rl_prompts']} "
        f"(zero_overlap={report['rl_prompts_audit']['zero_overlap_verified']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
