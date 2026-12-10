"""TI-ONE 2x8 H20 Downstream DAPO Execution Backend & Post-RL State Evaluator (`rl_pipeline/run_dapo.py`).

Full executable PyTorch FSDP + 300-step DAPO training loop:
  - Distributed PyTorch Native FSDP (`FULL_SHARD`, `bf16`, `use_orig_params=True`) / DDP / single-GPU
  - Dual Rollout Engine: live vLLM OpenAI-compatible servers (`--vllm_api_base`) OR self-contained
    in-process FSDP/HF batched rollout generation (`FSDP.summon_full_params`)
  - Deterministic CPU Verifier Scoring (`MathVerifier`, `OpeningCoreGraphSource`, `OpeningCoreAutomatonSource`)
  - Dynamic Sampling (`DynamicSamplingBuffer`: filters all-correct/all-wrong zero-variance groups)
  - Exact Token-Level Policy Gradient Loss (`compute_dapo_token_level_pg_loss_torch`) with
    Clip-Higher `[0.80, 1.28]`, Overlong Reward Shaping, and `env_obs` Loss Mask (`token_loss_mask == 0`)
  - Full 3-field Efficiency Telemetry (`zero_step_baseline_accuracy`,
    `gain_within_fixed_rollout_token_budget`, `cumulative_gen_tokens_to_target`)
  - HuggingFace checkpoint export + automatic post-RL 8-problem/16-state evaluation (`max_new_tokens=384`)
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from menv_v2.schemas import ProblemSpec
from menv_v2.verifier import MathVerifier
from pruning_pipeline.extractors import extract_final_answer
try:
    from sources.automaton_source import OpeningCoreAutomatonSource
    from sources.opening_core_adapter import OpeningCoreGraphSource
except ModuleNotFoundError:
    OpeningCoreAutomatonSource = None  # type: ignore[assignment]
    OpeningCoreGraphSource = None  # type: ignore[assignment]
from train_pipeline.dataset_and_mask import PROJECT_ROOT, resolve_midtrain_data_root
from train_pipeline.run_midtrain import _load_causal_lm_compat, probe_cluster_frameworks, verify_all_arms_cpu

from .dapo_core import (
    RL_ROOT,
    DynamicSamplingBuffer,
    RolloutSample,
    apply_overlong_shaped_reward,
    build_dapo_efficiency_telemetry,
    compute_dapo_token_level_pg_loss,
    compute_dapo_token_level_pg_loss_torch,
    compute_overlong_reward_penalty,
    compute_sequence_token_logprobs_torch,
    load_dapo_config,
    probe_rl_frameworks,
)
from .state_eval_interface import (
    evaluate_checkpoint_on_dev_states,
    run_state_eval_alignment_dryrun,
)

ENV_OBS_RESPONSE_RE = re.compile(
    r"```output\s*\n.*?\n```|\[OBS\].*?\[/OBS\]",
    re.DOTALL,
)


def _load_rl_prompt_pool(path: Path) -> List[Dict[str, Any]]:
    """Load RL prompts from JSONL (compatible with `rl_prompts_pool.jsonl` and `ProblemSpec` JSONL)."""
    if not path.exists():
        raise FileNotFoundError(f"RL prompt pool JSONL not found: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, raw in enumerate(f):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            if "domain" not in row and "family" in row:
                row["domain"] = f"math_{row['family']}"
            if "rl_prompt_id" not in row:
                row["rl_prompt_id"] = str(row.get("problem_id") or row.get("task_id") or f"rl_{idx:05d}")
            rows.append(row)
    if not rows:
        raise ValueError(f"RL prompt pool is empty: {path}")
    return rows


def _format_rl_prompt(prompt_row: Dict[str, Any]) -> str:
    """Format RL problem prompt matching the unified base-model completion style."""
    raw_prompt = str(prompt_row.get("prompt") or "").strip()
    return (
        "Solve the following problem step by step. "
        "Verify key constraints before concluding and place your final answer inside \\boxed{...}.\n\n"
        f"Problem:\n{raw_prompt}\n\n"
        "Solution:\n"
    )


def _score_rl_rollout_deterministic(
    prompt_row: Dict[str, Any],
    response_text: str,
    math_verifier: MathVerifier,
    graph_source: OpeningCoreGraphSource,
    auto_source: OpeningCoreAutomatonSource,
) -> bool:
    """Score a rollout trajectory using the deterministic CPU verifiers."""
    dom = str(prompt_row.get("domain") or "")
    prompt_txt = str(prompt_row.get("prompt") or "")
    if dom.startswith("math_"):
        fam = dom.replace("math_", "", 1)
        pspec = ProblemSpec(
            problem_id=str(prompt_row.get("rl_prompt_id") or "rl_math"),
            family=fam,
            template_hash=str(prompt_row.get("template_hash") or "rl_th"),
            prompt=prompt_txt,
            gold_answer=dict(prompt_row["gold_answer"]),
            node_gates=[],
            certificate={},
            provenance={},
        )
        vrec = math_verifier.verify(pspec, response_text, model_ckpt="dapo_rollout", stop_reason="stop")
        return bool(vrec.is_outcome_correct)

    if dom in ("graph_pathfinding", "finite_automaton_execution"):
        if graph_source is None or auto_source is None:
            raise ImportError(
                f"Symbolic domain {dom!r} requires optional package `reasoning_core` to be installed."
            )
        ext = extract_final_answer(response_text, dom, prompt=prompt_txt)
        if ext.error_tag != "OK" or ext.answer is None:
            return False
        task_dict = {
            "domain": dom,
            "template_hash": str(prompt_row["template_hash"]),
            "difficulty": float(prompt_row.get("difficulty", 0.10)),
            "prompt": prompt_txt,
        }
        src = graph_source if dom == "graph_pathfinding" else auto_source
        res = src.verify_ground_truth(task_dict, f"\\boxed{{{ext.answer}}}")
        return bool(res.get("accept"))

    return False


def _find_env_obs_token_spans(
    response_text: str,
    tokenizer: Any,
    prompt_len: int,
    max_shift_len: int,
) -> List[List[int]]:
    """Map any environment observation blocks in `response_text` to shifted token indices `[s, e)`
    aligned with `compute_sequence_token_logprobs_torch` (where index `t` predicts `input_ids[t + 1]`).
    """
    matches = list(ENV_OBS_RESPONSE_RE.finditer(response_text))
    if not matches:
        return []

    spans: List[List[int]] = []
    try:
        enc = tokenizer(response_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping") or []
        for m in matches:
            cs, ce = m.start(), m.end()
            ts: Optional[int] = None
            te: Optional[int] = None
            for idx, (os_s, os_e) in enumerate(offsets):
                if os_e <= os_s:
                    continue
                if os_s >= cs and os_e <= ce:
                    if ts is None:
                        ts = idx
                    te = idx + 1
            if ts is not None and te is not None and te > ts:
                # Shifted logprob index for response token `idx` is `prompt_len - 1 + idx`
                s_idx = max(0, prompt_len - 1 + ts)
                e_idx = min(max_shift_len, prompt_len - 1 + te)
                if e_idx > s_idx:
                    spans.append([s_idx, e_idx])
    except Exception:
        pass
    return spans


def _vllm_rollout_group(
    api_cycle: Any,
    model_name: str,
    prompt_text: str,
    group_size: int,
    max_response_length: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> List[str]:
    """Query an OpenAI-compatible vLLM server for `group_size` sampled completions."""
    base_url = next(api_cycle).rstrip("/")
    url = f"{base_url}/completions"
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt_text,
            "n": group_size,
            "max_tokens": max_response_length,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stop": ["\n\nProblem:", "\nProblem:", "<|endoftext|>", "<|im_end|>"],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [str(choice["text"]) for choice in data["choices"]]


DAPO_STOP_STRINGS: Tuple[str, ...] = ("\n\nProblem:", "\nProblem:")


def _dapo_cosine_lr(
    actual_update_step: int,
    total_updates: int,
    peak_lr: float,
    min_lr: float,
    warmup_updates: int = 15,
) -> float:
    """Cosine LR schedule keyed by actual optimizer update step (matching lihy handoff spec)."""
    if warmup_updates > 0 and actual_update_step < warmup_updates:
        return peak_lr * float(actual_update_step + 1) / float(warmup_updates)
    if actual_update_step >= total_updates:
        return min_lr
    denom = max(1, total_updates - warmup_updates)
    progress = float(actual_update_step - warmup_updates) / float(denom)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class CpuEmaTracker:
    """Lightweight CPU EMA shadow parameter tracker (`decay=0.99`)."""

    def __init__(self, model: Any, decay: float = 0.99) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            name: param.detach().to(device="cpu", dtype=torch.float32).clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: Any) -> None:
        one_minus = 1.0 - self.decay
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            p_cpu = param.detach().to(device="cpu", dtype=torch.float32)
            self.shadow[name].mul_(self.decay).add_(p_cpu, alpha=one_minus)

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.shadow = {k: v.to(device="cpu", dtype=torch.float32).clone() for k, v in state["shadow"].items()}


def _sync_weights_to_vllm(
    vllm_urls: Sequence[str],
    ckpt_dir: Path,
    sync_mode: str,
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    """Synchronize updated policy weights to live vLLM rollout endpoints.

    Supported explicit modes:
      - `http_reload_ckpt`: POST `{"checkpoint_dir": str(ckpt_dir)}` to `<base>/reload_weights`
        on each configured vLLM server (custom reloadable vLLM worker).
      - `allow_stale_for_ablation`: explicitly opted-in off-policy ablation (logged in telemetry).
    """
    if sync_mode == "allow_stale_for_ablation":
        return {"mode": sync_mode, "synced": False, "warning": "explicit_stale_vllm_ablation"}
    if sync_mode != "http_reload_ckpt":
        raise ValueError(
            f"Unsupported vllm_weight_sync_mode={sync_mode!r}. Use 'http_reload_ckpt' or 'allow_stale_for_ablation'."
        )
    synced_urls: List[str] = []
    for base_url in vllm_urls:
        url = f"{base_url.rstrip('/')}/reload_weights"
        payload = json.dumps({"checkpoint_dir": str(ckpt_dir.resolve())}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"vLLM weight sync failed at {url} with HTTP {resp.status}")
        synced_urls.append(url)
    return {"mode": sync_mode, "synced": True, "synced_urls": synced_urls, "checkpoint_dir": str(ckpt_dir)}


def _save_dapo_full_checkpoint(
    save_dir: Path,
    model: Any,
    optimizer: torch.optim.Optimizer,
    tokenizer: Any,
    *,
    ema: Optional[CpuEmaTracker],
    state_meta: Dict[str, Any],
    use_fsdp: bool,
    rank: int,
    is_distributed: bool,
) -> Path:
    """Save full resumable DAPO checkpoint (HF weights + optimizer + EMA + RNG + cursor/counters)."""
    _save_hf_checkpoint(
        model,
        tokenizer,
        save_dir,
        use_fsdp=use_fsdp,
        rank=rank,
        is_distributed=is_distributed,
    )
    trainer_state_dir = save_dir / "trainer_state"
    if rank == 0:
        trainer_state_dir.mkdir(parents=True, exist_ok=True)
    if is_distributed and dist.is_initialized():
        dist.barrier()

    rng_payload: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    rank_payload: Dict[str, Any] = {
        "rank": rank,
        "optimizer_state_dict": optimizer.state_dict(),
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "rng": rng_payload,
        "meta": dict(state_meta),
    }
    torch.save(rank_payload, trainer_state_dir / f"rank_{rank:04d}.pt")
    if rank == 0:
        (save_dir / "dapo_resume_meta.json").write_text(
            json.dumps(state_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if is_distributed and dist.is_initialized():
        dist.barrier()
    return save_dir


def _load_dapo_full_checkpoint(
    resume_dir: Path,
    model: Any,
    optimizer: torch.optim.Optimizer,
    *,
    ema: Optional[CpuEmaTracker],
    rank: int,
) -> Dict[str, Any]:
    """Restore optimizer, EMA, RNG, prompt cursor, and step/token counters from a DAPO checkpoint."""
    rank_file = resume_dir / "trainer_state" / f"rank_{rank:04d}.pt"
    if not rank_file.exists():
        raise FileNotFoundError(f"Resumable DAPO rank state missing: {rank_file}")
    payload = torch.load(rank_file, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if ema is not None and payload.get("ema_state_dict") is not None:
        ema.load_state_dict(payload["ema_state_dict"])
    rng = payload.get("rng") or {}
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "torch_cpu" in rng:
        torch.set_rng_state(rng["torch_cpu"])
    if torch.cuda.is_available() and rng.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    return dict(payload.get("meta") or {})


def _generate_rollout_groups_batched_hf_or_fsdp(
    model: Any,
    tokenizer: Any,
    prompt_texts: Sequence[str],
    *,
    group_size: int,
    max_response_length: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    use_fsdp: bool,
    do_sample: bool = True,
) -> List[Tuple[List[List[int]], List[str], int]]:
    """Generate `len(prompt_texts) * group_size` rollouts in ONE `FSDP.summon_full_params` call
    with proper `stop_strings` (`\\n\\nProblem:`, `\\nProblem:`) to avoid wasting tokens.
    """
    if not prompt_texts:
        return []
    enc = tokenizer(
        list(prompt_texts),
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(device)
    padded_prompt_len = int(enc["input_ids"].shape[1])
    per_prompt_lens = enc["attention_mask"].sum(dim=1).tolist()

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_response_length,
        "num_return_sequences": group_size,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
        "stop_strings": list(DAPO_STOP_STRINGS),
        "tokenizer": tokenizer,
    }
    if do_sample and temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    was_training = model.training
    model.eval()
    raw_mod = model.module if hasattr(model, "module") else model
    if hasattr(raw_mod, "gradient_checkpointing_disable"):
        raw_mod.gradient_checkpointing_disable()

    if use_fsdp:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        ctx = FSDP.summon_full_params(model, writeback=False, recurse=True)
    else:
        ctx = nullcontext()

    with torch.inference_mode(), ctx:
        try:
            out_ids = raw_mod.generate(**enc, **gen_kwargs)
        except TypeError:
            # Fallback if an older transformers build rejects `stop_strings`
            gen_kwargs.pop("stop_strings", None)
            gen_kwargs.pop("tokenizer", None)
            out_ids = raw_mod.generate(**enc, **gen_kwargs)

    if was_training:
        model.train()
        if hasattr(raw_mod, "gradient_checkpointing_enable"):
            raw_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    pad_id = tokenizer.pad_token_id
    grouped_results: List[Tuple[List[List[int]], List[str], int]] = []
    for p_idx, true_plen in enumerate(per_prompt_lens):
        # Left-padding means real prompt tokens live at [padded_prompt_len - true_plen : padded_prompt_len]
        left_pad = padded_prompt_len - int(true_plen)
        full_seqs: List[List[int]] = []
        resp_texts: List[str] = []
        for g_idx in range(group_size):
            row_ids = out_ids[p_idx * group_size + g_idx].tolist()
            unpadded_prompt = row_ids[left_pad:padded_prompt_len]
            resp_ids = row_ids[padded_prompt_len:]
            while len(resp_ids) > 1 and resp_ids[-1] == pad_id:
                resp_ids.pop()
            decoded = tokenizer.decode(resp_ids, skip_special_tokens=True)
            for stop_s in DAPO_STOP_STRINGS:
                cut = decoded.find(stop_s)
                if cut != -1:
                    decoded = decoded[:cut]
                    resp_ids = tokenizer.encode(decoded, add_special_tokens=False) or resp_ids[:1]
            full_seqs.append(unpadded_prompt + resp_ids)
            resp_texts.append(decoded)
        grouped_results.append((full_seqs, resp_texts, len(unpadded_prompt)))

    return grouped_results


def _generate_rollout_group_hf_or_fsdp(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    group_size: int,
    max_response_length: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    use_fsdp: bool,
    do_sample: bool = True,
) -> Tuple[List[List[int]], List[str], int]:
    """Single-prompt wrapper delegating to `_generate_rollout_groups_batched_hf_or_fsdp`."""
    return _generate_rollout_groups_batched_hf_or_fsdp(
        model,
        tokenizer,
        [prompt_text],
        group_size=group_size,
        max_response_length=max_response_length,
        temperature=temperature,
        top_p=top_p,
        device=device,
        use_fsdp=use_fsdp,
        do_sample=do_sample,
    )[0]


def _evaluate_probe_accuracy(
    model: Any,
    tokenizer: Any,
    probe_prompts: Sequence[Dict[str, Any]],
    *,
    max_response_length: int,
    device: torch.device,
    use_fsdp: bool,
    is_distributed: bool,
    rank: int,
    world_size: int,
    math_verifier: MathVerifier,
    graph_source: OpeningCoreGraphSource,
    auto_source: OpeningCoreAutomatonSource,
    vllm_api_cycle: Any = None,
    vllm_model_name: str = "Qwen3-1.7B-Base",
) -> Tuple[float, int, int]:
    """Evaluate greedy pass@1 accuracy on the held-out RL probe slice across all ranks."""
    local_prompts = [p for i, p in enumerate(probe_prompts) if i % world_size == rank]
    local_correct = 0
    local_total = len(local_prompts)

    for idx, prow in enumerate(local_prompts):
        ptxt = _format_rl_prompt(prow)
        if vllm_api_cycle is not None:
            resps = _vllm_rollout_group(
                vllm_api_cycle,
                vllm_model_name,
                ptxt,
                group_size=1,
                max_response_length=max_response_length,
                temperature=0.0,
                top_p=1.0,
                seed=42 + idx,
            )
            resp_text = resps[0]
        else:
            _, resps, _ = _generate_rollout_group_hf_or_fsdp(
                model,
                tokenizer,
                ptxt,
                group_size=1,
                max_response_length=max_response_length,
                temperature=0.0,
                top_p=1.0,
                device=device,
                use_fsdp=use_fsdp,
                do_sample=False,
            )
            resp_text = resps[0]

        if _score_rl_rollout_deterministic(prow, resp_text, math_verifier, graph_source, auto_source):
            local_correct += 1

    if is_distributed and dist.is_initialized():
        t_stats = torch.tensor([local_correct, local_total], dtype=torch.long, device=device)
        dist.all_reduce(t_stats, op=dist.ReduceOp.SUM)
        global_correct = int(t_stats[0].item())
        global_total = int(t_stats[1].item())
    else:
        global_correct = local_correct
        global_total = local_total

    acc = float(global_correct) / float(max(global_total, 1))
    return acc, global_correct, global_total


def _save_hf_checkpoint(
    model: Any,
    tokenizer: Any,
    save_dir: Path,
    *,
    use_fsdp: bool,
    rank: int,
    is_distributed: bool,
) -> None:
    """Save full HuggingFace checkpoint cleanly under FSDP, DDP, or single-device."""
    if use_fsdp:
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            cpu_state = model.state_dict()
        if rank == 0:
            save_dir.mkdir(parents=True, exist_ok=True)
            model.module.save_pretrained(str(save_dir), state_dict=cpu_state)
            tokenizer.save_pretrained(str(save_dir))
    elif rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
        raw_m = model.module if hasattr(model, "module") else model
        raw_m.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))

    if is_distributed and dist.is_initialized():
        dist.barrier()


def run_distributed_dapo(
    *,
    arm: str = "Ours",
    ckpt_path: str = "models/Qwen3-1.7B-Base",
    rl_prompts_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    steps: int = 300,
    rollout_token_budget: int = 50_000_000,
    target_accuracy: float = 0.80,
    group_size: Optional[int] = None,
    target_effective_batch_groups: Optional[int] = None,
    max_response_length: Optional[int] = None,
    policy_micro_batch_size: int = 4,
    rollout_prompt_batch_size: int = 4,
    ppo_epochs: int = 1,
    eval_every: int = 25,
    save_every: int = 50,
    zero_step_eval_size: int = 32,
    vllm_api_base: str = "",
    vllm_weight_sync_mode: str = "none",
    min_lr: float = 1e-7,
    warmup_updates: int = 15,
    ema_decay: float = 0.99,
    enable_ema: bool = True,
    resume_from_checkpoint: Optional[Path] = None,
    backend: str = "auto",
    eval_dev_states_after_rl: bool = True,
    seed: int = 42,
    tiny_smoke_model: bool = False,
) -> Dict[str, Any]:
    """Full Executable PyTorch FSDP + 300-Step DAPO Training Loop with Cosine LR, CPU EMA,
    Batched FSDP Rollout, Cross-Rank Micro-Batch Sync, Stale-vLLM Guard, and Full Resume.
    """
    t_start = time.perf_counter()
    cfg = load_dapo_config()

    # Fail-fast guard: NEVER allow silent off-policy training on frozen vLLM weights
    vllm_urls = [u.strip() for u in vllm_api_base.split(",") if u.strip()]
    if vllm_urls and vllm_weight_sync_mode == "none":
        raise ValueError(
            "Passing --vllm_api_base without --vllm_weight_sync_mode is forbidden because vLLM would "
            "silently sample from frozen initial weights. Set --vllm_weight_sync_mode=http_reload_ckpt "
            "(for reloadable vLLM workers) or --vllm_weight_sync_mode=allow_stale_for_ablation."
        )

    eff_group_size = int(group_size or cfg["rollout"]["group_size_G"])
    eff_target_groups = int(
        target_effective_batch_groups or cfg["dynamic_sampling"]["target_effective_batch_groups"]
    )
    eff_max_resp_len = int(max_response_length or cfg["rollout"]["max_response_length"])
    temperature = float(cfg["rollout"]["temperature"])
    top_p = float(cfg["rollout"]["top_p"])
    eps_low = float(cfg["clip_higher"]["eps_low"])
    eps_high = float(cfg["clip_higher"]["eps_high"])
    lr = float(cfg["loss"]["learning_rate"])
    weight_decay = float(cfg["loss"]["weight_decay"])
    max_grad_norm = float(cfg["loss"]["max_grad_norm"])
    overlong_max_len = int(cfg["overlong_reward_shaping"]["max_length"])
    overlong_buf_len = int(cfg["overlong_reward_shaping"]["soft_buffer_length"])
    overlong_penalty = float(cfg["overlong_reward_shaping"]["max_penalty"])

    # 1. Initialize Distributed Process Group (torchrun)
    is_distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_distributed and not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
    rank = dist.get_rank() if (is_distributed and dist.is_initialized()) else 0
    world_size = dist.get_world_size() if (is_distributed and dist.is_initialized()) else 1
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    rng = random.Random(seed + rank)

    # 2. Resolve Paths & Load RL Prompt Pool
    data_root = resolve_midtrain_data_root()
    resolved_rl_path = (
        Path(rl_prompts_path)
        if rl_prompts_path is not None
        else (data_root / cfg["rollout"]["rl_prompts_subpath"])
    )
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else (data_root / "checkpoints" / f"dapo_{arm}")
    )
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_distributed and dist.is_initialized():
        dist.barrier()

    all_prompts = _load_rl_prompt_pool(resolved_rl_path)
    probe_cnt = min(zero_step_eval_size, max(1, len(all_prompts) // 4))
    probe_prompts = all_prompts[:probe_cnt]
    train_prompts = all_prompts[probe_cnt:] if len(all_prompts) > probe_cnt else list(all_prompts)

    # 3. Load Tokenizer & Policy Model (PyTorch FSDP / DDP / single-device)
    ckpt_dir = Path(resume_from_checkpoint) if resume_from_checkpoint is not None else Path(ckpt_path)
    if not ckpt_dir.exists() and (PROJECT_ROOT / str(ckpt_dir)).exists():
        ckpt_dir = PROJECT_ROOT / str(ckpt_dir)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if tiny_smoke_model:
        qwen_cfg = AutoConfig.from_pretrained(str(ckpt_dir))
        qwen_cfg.num_hidden_layers = 2
        if getattr(qwen_cfg, "layer_types", None):
            qwen_cfg.layer_types = list(qwen_cfg.layer_types)[:2]
        qwen_cfg.hidden_size = 128
        qwen_cfg.intermediate_size = 256
        qwen_cfg.num_attention_heads = 4
        qwen_cfg.num_key_value_heads = 2
        qwen_cfg.head_dim = 32
        qwen_cfg._attn_implementation = "eager"
        if resume_from_checkpoint is not None and (ckpt_dir / "model.safetensors").exists() or (
            resume_from_checkpoint is not None and (ckpt_dir / "pytorch_model.bin").exists()
        ):
            model = _load_causal_lm_compat(str(ckpt_dir), dtype=dtype, attn_implementation="eager").to(device)
        else:
            model = AutoModelForCausalLM.from_config(qwen_cfg).to(device=device, dtype=dtype)
    else:
        model = _load_causal_lm_compat(
            str(ckpt_dir),
            dtype=dtype,
            attn_implementation="sdpa" if device.type == "cuda" else "eager",
        ).to(device)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    probe_info = probe_cluster_frameworks()
    eff_backend = probe_info["selected_backend"] if backend == "auto" else backend
    use_fsdp = bool(is_distributed and world_size > 1 and eff_backend in ("fsdp", "pytorch_fsdp"))

    if use_fsdp:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        layer_cls = type(model.model.layers[0])
        wrap_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls})
        mp_policy = MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype)
        model = FSDP(
            model,
            auto_wrap_policy=wrap_policy,
            mixed_precision=mp_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=device if device.type == "cuda" else None,
            use_orig_params=True,
        )
    elif is_distributed and world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ema = CpuEmaTracker(model, decay=ema_decay) if enable_ema else None

    # Optional vLLM rollout endpoints (already validated against vllm_weight_sync_mode above)
    vllm_api_cycle = itertools.cycle(vllm_urls) if vllm_urls else None
    vllm_model_name = ckpt_dir.name

    math_verifier = MathVerifier(timeout_sec=2.0)
    graph_source = OpeningCoreGraphSource() if OpeningCoreGraphSource is not None else None
    auto_source = OpeningCoreAutomatonSource() if OpeningCoreAutomatonSource is not None else None

    if rank == 0:
        print(
            f"[DAPO Start] arm={arm} | ckpt={ckpt_dir} | backend={'FSDP' if use_fsdp else eff_backend} | "
            f"world_size={world_size} | steps={steps} | G={eff_group_size} | "
            f"target_groups={eff_target_groups} | clip=[{1.0 - eps_low:.2f}, {1.0 + eps_high:.2f}] | "
            f"lr={lr:.1e}->{min_lr:.1e} (warmup={warmup_updates}) | ema={ema_decay if enable_ema else 'off'} | "
            f"budget={rollout_token_budget:,} | prompts={len(train_prompts)} train / {len(probe_prompts)} probe",
            flush=True,
        )

    # 5. Main DAPO State (restored cleanly if `resume_from_checkpoint` is provided)
    local_target_groups = max(1, math.ceil(eff_target_groups / world_size))
    ds_buffer = DynamicSamplingBuffer(
        target_effective_batch_groups=local_target_groups,
        min_group_reward_std=float(cfg["dynamic_sampling"]["min_group_reward_std"]),
        filter_all_correct=bool(cfg["dynamic_sampling"]["filter_all_correct"]),
        filter_all_wrong=bool(cfg["dynamic_sampling"]["filter_all_wrong"]),
    )

    rank_prompts = [p for i, p in enumerate(train_prompts) if i % world_size == rank]
    if not rank_prompts:
        rank_prompts = list(train_prompts)
    prompt_cursor = 0
    prompt_epoch = 0
    cumulative_rollout_tokens = 0
    actual_update_steps = 0
    rollout_step = 0
    cumulative_gen_tokens_to_target: Optional[int] = None
    step_logs_path = out_dir / f"dapo_step_logs_{arm}.jsonl"

    if resume_from_checkpoint is not None:
        restored = _load_dapo_full_checkpoint(
            Path(resume_from_checkpoint), model, optimizer, ema=ema, rank=rank
        )
        prompt_cursor = int(restored.get("prompt_cursor", 0))
        prompt_epoch = int(restored.get("prompt_epoch", 0))
        cumulative_rollout_tokens = int(restored.get("cumulative_rollout_tokens", 0))
        actual_update_steps = int(restored.get("actual_update_steps", 0))
        rollout_step = int(restored.get("rollout_step", 0))
        zero_step_acc = float(restored.get("zero_step_baseline_accuracy", 0.0))
        latest_eval_acc = float(restored.get("latest_eval_acc", zero_step_acc))
        cumulative_gen_tokens_to_target = restored.get("cumulative_gen_tokens_to_target")
        if "ds_buffer_stats" in restored:
            ds_buffer.stats.update({k: int(v) for k, v in restored["ds_buffer_stats"].items()})
        if rank == 0:
            print(
                f"[DAPO Resume] resumed from {resume_from_checkpoint} at actual_update_steps={actual_update_steps}, "
                f"rollout_step={rollout_step}, cum_tokens={cumulative_rollout_tokens:,}",
                flush=True,
            )
    else:
        # 4. Step-0 Baseline Capability Evaluation (`zero_step_baseline_accuracy`)
        zero_step_acc, z_corr, z_tot = _evaluate_probe_accuracy(
            model,
            tokenizer,
            probe_prompts,
            max_response_length=eff_max_resp_len,
            device=device,
            use_fsdp=use_fsdp,
            is_distributed=is_distributed,
            rank=rank,
            world_size=world_size,
            math_verifier=math_verifier,
            graph_source=graph_source,
            auto_source=auto_source,
            vllm_api_cycle=vllm_api_cycle,
            vllm_model_name=vllm_model_name,
        )
        latest_eval_acc = zero_step_acc
        if zero_step_acc >= target_accuracy:
            cumulative_gen_tokens_to_target = 0
        if rank == 0:
            print(
                f"[DAPO Step 0] zero_step_baseline_accuracy={zero_step_acc:.4f} ({z_corr}/{z_tot})",
                flush=True,
            )

    steps_completed = actual_update_steps
    eff_rollout_batch = max(1, min(int(rollout_prompt_batch_size), local_target_groups))
    vllm_sync_count = 0

    while actual_update_steps < steps and cumulative_rollout_tokens < rollout_token_budget:
        rollout_step += 1
        step_t0 = time.perf_counter()
        step_local_rollout_tokens = 0
        step_local_rollouts = 0
        step_local_correct = 0
        step_local_overlong = 0
        step_local_shaped_rewards: List[float] = []
        fallback_groups: List[Tuple[List[RolloutSample], np.ndarray]] = []
        sampling_rounds = 0
        max_sampling_rounds = max(local_target_groups * 8, 8)

        # 5a. Dynamic Sampling Asynchronous Replenishment (batched prompts per FSDP summon!)
        while not ds_buffer.is_batch_ready() and sampling_rounds < max_sampling_rounds:
            need_groups = max(1, local_target_groups - len(ds_buffer.active_groups))
            batch_n = min(eff_rollout_batch, need_groups, max_sampling_rounds - sampling_rounds)
            batch_prows: List[Dict[str, Any]] = []
            batch_ptxts: List[str] = []
            for _ in range(batch_n):
                if prompt_cursor >= len(rank_prompts):
                    prompt_epoch += 1
                    rng.shuffle(rank_prompts)
                    prompt_cursor = 0
                prow = rank_prompts[prompt_cursor]
                prompt_cursor += 1
                batch_prows.append(prow)
                batch_ptxts.append(_format_rl_prompt(prow))
            sampling_rounds += batch_n

            if vllm_api_cycle is not None:
                batched_gens: List[Tuple[List[List[int]], List[str], int]] = []
                for b_i, ptxt in enumerate(batch_ptxts):
                    resp_texts = _vllm_rollout_group(
                        vllm_api_cycle,
                        vllm_model_name,
                        ptxt,
                        group_size=eff_group_size,
                        max_response_length=eff_max_resp_len,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed + rollout_step * 1000 + sampling_rounds + b_i,
                    )
                    p_ids = tokenizer.encode(ptxt, add_special_tokens=False)
                    full_seqs = [p_ids + tokenizer.encode(rt, add_special_tokens=False) for rt in resp_texts]
                    batched_gens.append((full_seqs, resp_texts, len(p_ids)))
            else:
                batched_gens = _generate_rollout_groups_batched_hf_or_fsdp(
                    model,
                    tokenizer,
                    batch_ptxts,
                    group_size=eff_group_size,
                    max_response_length=eff_max_resp_len,
                    temperature=temperature,
                    top_p=top_p,
                    device=device,
                    use_fsdp=use_fsdp,
                    do_sample=True,
                )

            for prow, (full_seqs, resp_texts, prompt_len) in zip(batch_prows, batched_gens):
                pid = str(prow["rl_prompt_id"])
                max_seq_l = max(len(s) for s in full_seqs)
                pad_id = tokenizer.pad_token_id
                seq_tensor = torch.full((len(full_seqs), max_seq_l), pad_id, dtype=torch.long, device=device)
                attn_tensor = torch.zeros((len(full_seqs), max_seq_l), dtype=torch.long, device=device)
                for gi, seq in enumerate(full_seqs):
                    seq_tensor[gi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    attn_tensor[gi, : len(seq)] = 1

                model.eval()
                with torch.no_grad():
                    old_logits = model(input_ids=seq_tensor, attention_mask=attn_tensor, use_cache=False).logits
                    old_lps_all = compute_sequence_token_logprobs_torch(old_logits, seq_tensor).detach()

                group_samples: List[RolloutSample] = []
                for gi, (seq, rtxt) in enumerate(zip(full_seqs, resp_texts)):
                    resp_tok_len = max(1, len(seq) - prompt_len)
                    step_local_rollout_tokens += resp_tok_len
                    step_local_rollouts += 1
                    if resp_tok_len > (overlong_max_len - overlong_buf_len):
                        step_local_overlong += 1

                    if tiny_smoke_model:
                        is_corr = (gi % 2 == 0)
                    else:
                        is_corr = _score_rl_rollout_deterministic(
                            prow, rtxt, math_verifier, graph_source, auto_source
                        )
                    if is_corr:
                        step_local_correct += 1

                    base_r = 1.0 if is_corr else 0.0
                    shaped_r = apply_overlong_shaped_reward(
                        base_r,
                        resp_tok_len,
                        max_length=overlong_max_len,
                        soft_buffer_length=overlong_buf_len,
                        max_penalty=overlong_penalty,
                    )
                    step_local_shaped_rewards.append(shaped_r)

                    shift_len = len(seq) - 1
                    t_mask = np.zeros(shift_len, dtype=np.float32)
                    resp_start_shift = max(0, prompt_len - 1)
                    t_mask[resp_start_shift:shift_len] = 1.0

                    env_spans = _find_env_obs_token_spans(rtxt, tokenizer, prompt_len, shift_len)
                    for sp_s, sp_e in env_spans:
                        t_mask[sp_s:sp_e] = 0.0

                    olp_np = old_lps_all[gi, :shift_len].cpu().float().numpy()
                    group_samples.append(
                        RolloutSample(
                            prompt_id=pid,
                            rollout_idx=gi,
                            outcome_correct=is_corr,
                            base_reward=base_r,
                            shaped_reward=shaped_r,
                            logprobs=olp_np.copy(),
                            old_logprobs=olp_np,
                            token_loss_mask=t_mask,
                            env_obs_spans=env_spans,
                            input_ids=seq,
                            prompt_len=prompt_len,
                        )
                    )

                accepted = ds_buffer.push_group(group_samples)
                if not accepted and len(fallback_groups) < local_target_groups:
                    fallback_groups.append((group_samples, np.zeros(len(group_samples), dtype=np.float64)))

        # Cross-rank synchronization: verify global valid groups before entering FSDP backward
        local_valid_groups = len(ds_buffer.active_groups)
        if is_distributed and dist.is_initialized():
            t_vg = torch.tensor([local_valid_groups], dtype=torch.long, device=device)
            dist.all_reduce(t_vg, op=dist.ReduceOp.SUM)
            global_valid_groups = int(t_vg.item())
        else:
            global_valid_groups = local_valid_groups

        # All-Reduce Global Rollout Token Counter & Step Accuracy
        if is_distributed and dist.is_initialized():
            t_sync = torch.tensor(
                [step_local_rollout_tokens, step_local_correct, step_local_rollouts, step_local_overlong],
                dtype=torch.long,
                device=device,
            )
            dist.all_reduce(t_sync, op=dist.ReduceOp.SUM)
            global_step_tokens = int(t_sync[0].item())
            global_step_correct = int(t_sync[1].item())
            global_step_rollouts = int(t_sync[2].item())
            global_step_overlong = int(t_sync[3].item())
        else:
            global_step_tokens = step_local_rollout_tokens
            global_step_correct = step_local_correct
            global_step_rollouts = step_local_rollouts
            global_step_overlong = step_local_overlong

        cumulative_rollout_tokens += global_step_tokens
        rollout_acc = float(global_step_correct) / float(max(global_step_rollouts, 1))
        overlong_rate = float(global_step_overlong) / float(max(global_step_rollouts, 1))
        mean_shaped_reward = float(np.mean(step_local_shaped_rewards)) if step_local_shaped_rewards else 0.0

        # Skip update honestly if ZERO valid groups across all ranks (never fabricate loss/grad_norm!)
        if global_valid_groups == 0:
            skip_log = {
                "rollout_step": rollout_step,
                "step": actual_update_steps,
                "actual_update_steps": actual_update_steps,
                "arm": arm,
                "skipped": True,
                "skip_reason": "zero_valid_groups_globally",
                "pg_loss": None,
                "grad_norm": None,
                "policy_entropy": None,
                "lr": None,
                "mean_shaped_reward": round(mean_shaped_reward, 6),
                "overlong_rate": round(overlong_rate, 4),
                "rollout_pass_rate": round(rollout_acc, 4),
                "probe_eval_accuracy": None,
                "step_rollout_tokens": global_step_tokens,
                "cumulative_rollout_tokens": cumulative_rollout_tokens,
                "dynamic_sampling_stats": dict(ds_buffer.stats),
                "step_elapsed_sec": round(time.perf_counter() - step_t0, 2),
            }
            if rank == 0:
                with step_logs_path.open("a", encoding="utf-8", newline="\n") as lf:
                    lf.write(json.dumps(skip_log, ensure_ascii=False) + "\n")
            continue

        if ds_buffer.is_batch_ready():
            effective_batch = ds_buffer.pop_effective_batch()
        else:
            effective_batch = list(ds_buffer.active_groups)
            ds_buffer.active_groups.clear()
            while len(effective_batch) < local_target_groups and fallback_groups:
                effective_batch.append(fallback_groups.pop(0))

        flat_samples: List[Tuple[RolloutSample, float]] = [
            (s, float(a)) for grp, advs in effective_batch for s, a in zip(grp, advs)
        ]

        # Ensure EVERY rank runs the EXACT same number of FSDP micro-batches to prevent collective deadlock
        local_num_mbs = max(1, math.ceil(len(flat_samples) / max(1, policy_micro_batch_size)))
        if is_distributed and dist.is_initialized():
            t_mbs = torch.tensor([local_num_mbs], dtype=torch.long, device=device)
            dist.all_reduce(t_mbs, op=dist.ReduceOp.MAX)
            global_num_mbs = int(t_mbs.item())
        else:
            global_num_mbs = local_num_mbs

        while len(flat_samples) < global_num_mbs * policy_micro_batch_size and flat_samples:
            # Pad with zero-advantage clone of first sample so FSDP backward count matches with 0 gradient contribution
            flat_samples.append((flat_samples[0][0], 0.0))

        total_step_active_tokens = max(
            1.0, sum(float(np.sum(s.token_loss_mask)) for s, _ in flat_samples)
        )

        # Apply cosine LR schedule keyed by actual_update_steps
        lr_now = _dapo_cosine_lr(
            actual_update_steps,
            total_updates=steps,
            peak_lr=lr,
            min_lr=min_lr,
            warmup_updates=warmup_updates,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # 5b. Policy Gradient Update (Clip-Higher [0.80, 1.28], Token-Level Loss, Env-Obs Mask)
        model.train()
        last_pg_loss = 0.0
        last_grad_norm = 0.0
        step_clipped_upper = 0
        step_clipped_lower = 0
        step_entropy_sum = 0.0
        step_entropy_toks = 0.0

        for _ in range(ppo_epochs):
            optimizer.zero_grad()
            epoch_loss_accum = 0.0

            for mb_idx in range(global_num_mbs):
                mb_start = mb_idx * policy_micro_batch_size
                mb = flat_samples[mb_start : mb_start + policy_micro_batch_size]
                max_l = max(len(s.input_ids or []) for s, _ in mb)
                pad_id = tokenizer.pad_token_id

                mb_ids = torch.full((len(mb), max_l), pad_id, dtype=torch.long, device=device)
                mb_attn = torch.zeros((len(mb), max_l), dtype=torch.long, device=device)
                mb_old_lp = torch.zeros((len(mb), max_l - 1), dtype=dtype, device=device)
                mb_mask = torch.zeros((len(mb), max_l - 1), dtype=dtype, device=device)
                mb_adv = torch.tensor([adv for _, adv in mb], dtype=dtype, device=device)

                for i, (s, _) in enumerate(mb):
                    seq = s.input_ids or []
                    sl = len(seq)
                    mb_ids[i, :sl] = torch.tensor(seq, dtype=torch.long, device=device)
                    mb_attn[i, :sl] = 1
                    mb_old_lp[i, : sl - 1] = torch.tensor(s.old_logprobs, dtype=dtype, device=device)
                    mb_mask[i, : sl - 1] = torch.tensor(s.token_loss_mask, dtype=dtype, device=device)

                logits = model(input_ids=mb_ids, attention_mask=mb_attn, use_cache=False).logits
                new_lp = compute_sequence_token_logprobs_torch(logits, mb_ids)

                with torch.no_grad():
                    shift_logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
                    tok_ent = -(shift_logp.exp() * shift_logp).sum(dim=-1)
                    m_float = mb_mask.float()
                    step_entropy_sum += float((tok_ent * m_float).sum().item())
                    step_entropy_toks += float(m_float.sum().item())

                mb_loss, mb_metrics = compute_dapo_token_level_pg_loss_torch(
                    new_lp,
                    mb_old_lp,
                    mb_adv,
                    mb_mask,
                    eps_low=eps_low,
                    eps_high=eps_high,
                )

                mb_weight = float(mb_metrics["total_active_tokens"]) / total_step_active_tokens
                scaled_loss = mb_loss * mb_weight
                scaled_loss.backward()

                epoch_loss_accum += float(mb_loss.item()) * mb_weight
                step_clipped_upper += int(mb_metrics["clipped_upper_tokens"])
                step_clipped_lower += int(mb_metrics["clipped_lower_tokens"])

            if use_fsdp:
                last_grad_norm = float(model.clip_grad_norm_(max_grad_norm).item())
            else:
                last_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
                )
            optimizer.step()
            optimizer.zero_grad()
            if ema is not None:
                ema.update(model)
            last_pg_loss = epoch_loss_accum

        actual_update_steps += 1
        steps_completed = actual_update_steps
        policy_entropy = round(step_entropy_sum / max(step_entropy_toks, 1.0), 6)

        # Sync updated weights to live vLLM rollout endpoints if enabled
        if vllm_urls and vllm_weight_sync_mode == "http_reload_ckpt":
            sync_dir = out_dir / "_vllm_live_sync_ckpt"
            _save_hf_checkpoint(
                model, tokenizer, sync_dir, use_fsdp=use_fsdp, rank=rank, is_distributed=is_distributed
            )
            if rank == 0:
                _sync_weights_to_vllm(vllm_urls, sync_dir, vllm_weight_sync_mode)
            if is_distributed and dist.is_initialized():
                dist.barrier()
            vllm_sync_count += 1

        # 5d. Periodic Probe Evaluation & Target-Threshold Token Tracking
        did_eval = (
            (actual_update_steps % eval_every == 0)
            or (actual_update_steps == steps)
            or (cumulative_rollout_tokens >= rollout_token_budget)
        )
        if did_eval:
            latest_eval_acc, _, _ = _evaluate_probe_accuracy(
                model,
                tokenizer,
                probe_prompts,
                max_response_length=eff_max_resp_len,
                device=device,
                use_fsdp=use_fsdp,
                is_distributed=is_distributed,
                rank=rank,
                world_size=world_size,
                math_verifier=math_verifier,
                graph_source=graph_source,
                auto_source=auto_source,
                vllm_api_cycle=vllm_api_cycle,
                vllm_model_name=vllm_model_name,
            )
            if cumulative_gen_tokens_to_target is None and latest_eval_acc >= target_accuracy:
                cumulative_gen_tokens_to_target = cumulative_rollout_tokens

        step_log = {
            "rollout_step": rollout_step,
            "step": actual_update_steps,
            "actual_update_steps": actual_update_steps,
            "arm": arm,
            "skipped": False,
            "skip_reason": None,
            "pg_loss": round(last_pg_loss, 6),
            "grad_norm": round(last_grad_norm, 6),
            "policy_entropy": policy_entropy,
            "lr": lr_now,
            "mean_shaped_reward": round(mean_shaped_reward, 6),
            "overlong_rate": round(overlong_rate, 4),
            "rollout_pass_rate": round(rollout_acc, 4),
            "probe_eval_accuracy": round(latest_eval_acc, 4) if did_eval else None,
            "step_rollout_tokens": global_step_tokens,
            "cumulative_rollout_tokens": cumulative_rollout_tokens,
            "clipped_upper_tokens": step_clipped_upper,
            "clipped_lower_tokens": step_clipped_lower,
            "dynamic_sampling_stats": dict(ds_buffer.stats),
            "step_elapsed_sec": round(time.perf_counter() - step_t0, 2),
        }
        if rank == 0:
            with step_logs_path.open("a", encoding="utf-8", newline="\n") as lf:
                lf.write(json.dumps(step_log, ensure_ascii=False) + "\n")
            print(
                f"  [DAPO update {actual_update_steps}/{steps} (round {rollout_step})] "
                f"pg_loss={last_pg_loss:.4f} | grad_norm={last_grad_norm:.4f} | ent={policy_entropy:.3f} | "
                f"lr={lr_now:.2e} | rollout_acc={rollout_acc:.3f} | "
                f"cum_tokens={cumulative_rollout_tokens:,}/{rollout_token_budget:,}",
                flush=True,
            )

        if save_every > 0 and actual_update_steps % save_every == 0 and actual_update_steps < steps:
            _save_dapo_full_checkpoint(
                out_dir / f"full_step_{actual_update_steps:04d}",
                model,
                optimizer,
                tokenizer,
                ema=ema,
                state_meta={
                    "arm": arm,
                    "actual_update_steps": actual_update_steps,
                    "rollout_step": rollout_step,
                    "prompt_cursor": prompt_cursor,
                    "prompt_epoch": prompt_epoch,
                    "cumulative_rollout_tokens": cumulative_rollout_tokens,
                    "zero_step_baseline_accuracy": zero_step_acc,
                    "latest_eval_acc": latest_eval_acc,
                    "cumulative_gen_tokens_to_target": cumulative_gen_tokens_to_target,
                    "ds_buffer_stats": dict(ds_buffer.stats),
                },
                use_fsdp=use_fsdp,
                rank=rank,
                is_distributed=is_distributed,
            )

        if cumulative_rollout_tokens >= rollout_token_budget:
            if rank == 0:
                print(
                    f"[DAPO] Reached rollout_token_budget ({cumulative_rollout_tokens:,} >= {rollout_token_budget:,}) at update {actual_update_steps}.",
                    flush=True,
                )
            break

    # 6. Save Final Resumable HuggingFace Checkpoint & Write 3-Field Efficiency Telemetry Ledger
    final_ckpt_dir = out_dir / "ckpt_final"
    _save_dapo_full_checkpoint(
        final_ckpt_dir,
        model,
        optimizer,
        tokenizer,
        ema=ema,
        state_meta={
            "arm": arm,
            "actual_update_steps": actual_update_steps,
            "rollout_step": rollout_step,
            "prompt_cursor": prompt_cursor,
            "prompt_epoch": prompt_epoch,
            "cumulative_rollout_tokens": cumulative_rollout_tokens,
            "zero_step_baseline_accuracy": zero_step_acc,
            "latest_eval_acc": latest_eval_acc,
            "cumulative_gen_tokens_to_target": cumulative_gen_tokens_to_target,
            "ds_buffer_stats": dict(ds_buffer.stats),
        },
        use_fsdp=use_fsdp,
        rank=rank,
        is_distributed=is_distributed,
    )

    telemetry = build_dapo_efficiency_telemetry(
        arm=arm,
        zero_step_baseline_accuracy=zero_step_acc,
        current_accuracy_at_budget=latest_eval_acc,
        fixed_rollout_token_budget=rollout_token_budget,
        cumulative_gen_tokens_to_target=cumulative_gen_tokens_to_target,
        target_accuracy_threshold=target_accuracy,
        extra_metrics={
            "steps_completed": steps_completed,
            "actual_update_steps": actual_update_steps,
            "rollout_steps_total": rollout_step,
            "cumulative_rollout_tokens_used": cumulative_rollout_tokens,
            "vllm_weight_sync_mode": vllm_weight_sync_mode if vllm_urls else "in_process_fsdp",
            "vllm_sync_count": vllm_sync_count,
            "ema_enabled": enable_ema,
            "ema_decay": ema_decay if enable_ema else None,
            "final_ckpt_dir": str(final_ckpt_dir),
            "step_logs_path": str(step_logs_path),
            "dynamic_sampling_stats": dict(ds_buffer.stats),
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
    )

    # 7. Optional Post-RL Frozen 8-Problem / 16-State Evaluation on Rank 0
    if eval_dev_states_after_rl and rank == 0:
        state_eval_out = out_dir / f"dev_states_16_{arm}.jsonl"
        eval_max_new = 384 if not tiny_smoke_model else 384
        # In tiny_smoke_model CPU mode, skip slow 32x384 CPU generation and run alignment check instead
        if tiny_smoke_model:
            se_rep = run_state_eval_alignment_dryrun()
            telemetry["post_rl_state_eval"] = {"mode": "alignment_dryrun", "pass": se_rep["pass"]}
        else:
            se_recs = evaluate_checkpoint_on_dev_states(
                arm=arm,
                model_or_path=final_ckpt_dir,
                max_new_tokens=eval_max_new,
                output_jsonl_path=state_eval_out,
            )
            telemetry["post_rl_state_eval"] = {
                "mode": "live_ckpt_greedy_384",
                "records_count": len(se_recs),
                "output_path": str(state_eval_out),
            }

    if rank == 0:
        tel_path = out_dir / f"dapo_telemetry_{arm}.json"
        tel_path.write_text(json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[DAPO Complete] Telemetry saved to: {tel_path}", flush=True)

    if is_distributed and dist.is_initialized():
        dist.barrier()

    return telemetry


def run_1step_dapo_pytorch_smoke(
    *,
    arm: str = "Ours",
    use_real_weights: bool = False,
) -> Dict[str, Any]:
    """Execute a real 1-step PyTorch Qwen3ForCausalLM DAPO policy gradient update smoke test."""
    t0 = time.perf_counter()
    cfg = load_dapo_config()
    eps_low = float(cfg["clip_higher"]["eps_low"])
    eps_high = float(cfg["clip_higher"]["eps_high"])
    max_len = int(cfg["overlong_reward_shaping"]["max_length"])
    buf_len = int(cfg["overlong_reward_shaping"]["soft_buffer_length"])

    base_model_dir = PROJECT_ROOT / "models" / "Qwen3-1.7B-Base"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    if use_real_weights:
        model = _load_causal_lm_compat(str(base_model_dir), dtype=dtype, attn_implementation="eager").to(device)
    else:
        qwen_cfg = AutoConfig.from_pretrained(str(base_model_dir))
        qwen_cfg.num_hidden_layers = 2
        if getattr(qwen_cfg, "layer_types", None):
            qwen_cfg.layer_types = list(qwen_cfg.layer_types)[:2]
        qwen_cfg.hidden_size = 128
        qwen_cfg.intermediate_size = 256
        qwen_cfg.num_attention_heads = 4
        qwen_cfg.num_key_value_heads = 2
        qwen_cfg.head_dim = 32
        qwen_cfg._attn_implementation = "eager"
        model = AutoModelForCausalLM.from_config(qwen_cfg).to(device=device, dtype=dtype)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01)

    rng = np.random.default_rng(42)
    seq_t = 32
    prompt_len = 8
    env_span = [14, 20]
    group_size = 4

    input_ids_batch = torch.randint(10, 5000, size=(group_size, seq_t + 1), device=device)
    with torch.no_grad():
        old_logits = model(input_ids=input_ids_batch, use_cache=False).logits
        old_lps_tensor = compute_sequence_token_logprobs_torch(old_logits, input_ids_batch)
        noise = torch.tensor(rng.uniform(-0.35, 0.35, size=old_lps_tensor.shape), device=device, dtype=dtype)
        old_lps_ref = (old_lps_tensor - noise).detach()

    ds_buffer = DynamicSamplingBuffer(target_effective_batch_groups=1)
    for tag, flag in (("all_corr", True), ("all_wrong", False)):
        dummy_grp = [
            RolloutSample(
                prompt_id=tag,
                rollout_idx=i,
                outcome_correct=flag,
                base_reward=1.0 if flag else 0.0,
                shaped_reward=1.0 if flag else 0.0,
                logprobs=np.zeros(seq_t),
                old_logprobs=np.zeros(seq_t),
                token_loss_mask=np.ones(seq_t),
            )
            for i in range(group_size)
        ]
        assert ds_buffer.push_group(dummy_grp) is False

    mixed_grp: List[RolloutSample] = []
    for i in range(group_size):
        is_corr = i < 2
        base_r = 1.0 if is_corr else 0.0
        shaped_r = apply_overlong_shaped_reward(base_r, seq_t, max_length=max_len, soft_buffer_length=buf_len)
        t_mask = np.ones(seq_t, dtype=np.float32)
        t_mask[:prompt_len] = 0.0
        t_mask[env_span[0] : env_span[1]] = 0.0
        mixed_grp.append(
            RolloutSample(
                prompt_id="smoke_mixed_0",
                rollout_idx=i,
                outcome_correct=is_corr,
                base_reward=base_r,
                shaped_reward=shaped_r,
                logprobs=old_lps_tensor[i].detach().cpu().float().numpy(),
                old_logprobs=old_lps_ref[i].detach().cpu().float().numpy(),
                token_loss_mask=t_mask,
                env_obs_spans=[env_span],
            )
        )
    assert ds_buffer.push_group(mixed_grp) is True
    eff_batch = ds_buffer.pop_effective_batch()
    _, group_advs = eff_batch[0]

    new_logits = model(input_ids=input_ids_batch, use_cache=False).logits
    new_lps = compute_sequence_token_logprobs_torch(new_logits, input_ids_batch)
    mask_tensor = torch.tensor(
        np.stack([s.token_loss_mask for s in mixed_grp]), device=device, dtype=dtype
    )
    adv_tensor = torch.tensor(group_advs, device=device, dtype=dtype)

    pg_loss, loss_metrics = compute_dapo_token_level_pg_loss_torch(
        new_lps, old_lps_ref, adv_tensor, mask_tensor, eps_low=eps_low, eps_high=eps_high
    )

    with torch.no_grad():
        perturbed_lps = new_lps.clone()
        perturbed_lps[:, env_span[0] : env_span[1]] += 500.0
        pg_loss_pert, _ = compute_dapo_token_level_pg_loss_torch(
            perturbed_lps, old_lps_ref, adv_tensor, mask_tensor, eps_low=eps_low, eps_high=eps_high
        )
        env_mask_diff = float(abs(pg_loss.item() - pg_loss_pert.item()))

    optimizer.zero_grad()
    pg_loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item())
    optimizer.step()

    telemetry = build_dapo_efficiency_telemetry(
        arm=arm,
        zero_step_baseline_accuracy=0.50,
        current_accuracy_at_budget=0.75,
        fixed_rollout_token_budget=50_000_000,
        cumulative_gen_tokens_to_target=12_500_000,
        target_accuracy_threshold=0.75,
    )

    is_ok = (
        loss_metrics["is_finite_no_nan"]
        and math.isfinite(grad_norm)
        and grad_norm > 0.0
        and env_mask_diff == 0.0
    )

    return {
        "arm": arm,
        "device": str(device),
        "use_real_weights": use_real_weights,
        "pg_loss": loss_metrics["token_level_pg_loss"],
        "grad_norm": round(grad_norm, 6),
        "clip_range": loss_metrics["clip_range"],
        "clipped_upper_tokens": loss_metrics["clipped_upper_tokens"],
        "clipped_lower_tokens": loss_metrics["clipped_lower_tokens"],
        "env_obs_mask_perturbation_diff": env_mask_diff,
        "dynamic_sampling_stats": ds_buffer.stats,
        "telemetry": telemetry,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "pass": is_ok,
    }


def verify_dapo_scaffold_cpu() -> Dict[str, Any]:
    """Run pure-CPU verification of DAPO Dynamic Sampling, Clip-Higher (0.20/0.28),
    Token-Level PG Loss, Overlong Reward Shaping, Env-Obs Loss Masking, Efficiency Telemetry,
    and 1-Step PyTorch Policy Gradient Update Smoke.
    """
    cfg = load_dapo_config()
    probe = probe_rl_frameworks()
    rng = np.random.default_rng(2026)

    group_size = int(cfg["rollout"]["group_size_G"])
    eps_low = float(cfg["clip_higher"]["eps_low"])
    eps_high = float(cfg["clip_higher"]["eps_high"])
    max_len = int(cfg["overlong_reward_shaping"]["max_length"])
    buf_len = int(cfg["overlong_reward_shaping"]["soft_buffer_length"])

    assert (eps_low, eps_high) == (0.20, 0.28)

    p_short = compute_overlong_reward_penalty(512, max_length=max_len, soft_buffer_length=buf_len)
    p_mid = compute_overlong_reward_penalty(max_len - buf_len // 2, max_length=max_len, soft_buffer_length=buf_len)
    p_over = compute_overlong_reward_penalty(max_len + 50, max_length=max_len, soft_buffer_length=buf_len)
    assert p_short == 0.0 and abs(p_mid - (-0.5)) < 1e-6 and p_over == -1.0

    target_groups = 4
    ds_buffer = DynamicSamplingBuffer(
        target_effective_batch_groups=target_groups,
        filter_all_correct=True,
        filter_all_wrong=True,
    )

    def _make_sample(pid: str, r_idx: int, correct: bool, seq_t: int = 64) -> RolloutSample:
        old_lp = rng.uniform(-2.5, -0.2, size=seq_t)
        delta = rng.uniform(-0.45, 0.45, size=seq_t)
        new_lp = old_lp + delta
        mask = np.ones(seq_t, dtype=np.int32)
        env_spans = [[16, 28]]
        mask[16:28] = 0
        base_r = 1.0 if correct else 0.0
        shaped_r = apply_overlong_shaped_reward(base_r, seq_t, max_length=max_len, soft_buffer_length=buf_len)
        return RolloutSample(
            prompt_id=pid,
            rollout_idx=r_idx,
            outcome_correct=correct,
            base_reward=base_r,
            shaped_reward=shaped_r,
            logprobs=new_lp,
            old_logprobs=old_lp,
            token_loss_mask=mask,
            env_obs_spans=env_spans,
        )

    kept_all_corr = ds_buffer.push_group([_make_sample("g_all_corr", i, True) for i in range(group_size)])
    kept_all_wrong = ds_buffer.push_group([_make_sample("g_all_wrong", i, False) for i in range(group_size)])
    assert not kept_all_corr and not kept_all_wrong

    g_counter = 0
    while not ds_buffer.is_batch_ready():
        g_counter += 1
        mixed = [
            _make_sample(f"g_mixed_{g_counter}", i, correct=(i < (g_counter % (group_size - 1) + 1)))
            for i in range(group_size)
        ]
        assert ds_buffer.push_group(mixed) is True

    eff_batch = ds_buffer.pop_effective_batch()
    loss_info = compute_dapo_token_level_pg_loss(eff_batch, eps_low=eps_low, eps_high=eps_high)

    for group, _ in eff_batch:
        for s in group:
            s.logprobs[16:28] += 100.0
    loss_info_perturbed = compute_dapo_token_level_pg_loss(eff_batch, eps_low=eps_low, eps_high=eps_high)
    env_mask_diff = abs(loss_info["token_level_pg_loss"] - loss_info_perturbed["token_level_pg_loss"])

    telemetry_sample = build_dapo_efficiency_telemetry(
        arm="Ours",
        zero_step_baseline_accuracy=0.7167,
        current_accuracy_at_budget=0.8333,
        fixed_rollout_token_budget=50_000_000,
        cumulative_gen_tokens_to_target=28_400_000,
        target_accuracy_threshold=0.8000,
    )

    smoke_1step = run_1step_dapo_pytorch_smoke(arm="Ours", use_real_weights=False)

    passed = (
        loss_info["is_finite_no_nan"]
        and loss_info["clipped_upper_tokens"] > 0
        and loss_info["clipped_lower_tokens"] > 0
        and env_mask_diff == 0.0
        and ds_buffer.stats["filtered_all_correct"] == 1
        and ds_buffer.stats["filtered_all_wrong"] == 1
        and smoke_1step["pass"]
    )

    return {
        "config_version": cfg["config_version"],
        "rl_framework_probe": probe,
        "dynamic_sampling_stats": ds_buffer.stats,
        "overlong_shaping_check": {"p_short": p_short, "p_mid": p_mid, "p_over": p_over},
        "token_level_pg_loss_check": loss_info,
        "env_obs_mask_perturbation_diff": env_mask_diff,
        "telemetry_ledger_sample": telemetry_sample,
        "pytorch_1step_dapo_smoke": smoke_1step,
        "pass": passed,
    }


def run_all_antigravity2_selfchecks() -> Dict[str, Any]:
    """Execute all 3 required Antigravity 2 pure-CPU self-checks + 1-step PyTorch smokes."""
    check1_midtrain = verify_all_arms_cpu(budget_tag="dryrun")
    check2_dapo = verify_dapo_scaffold_cpu()
    check3_state_eval = run_state_eval_alignment_dryrun()

    all_pass = bool(
        check1_midtrain["overall_pass"]
        and check2_dapo["pass"]
        and check3_state_eval["pass"]
    )
    report = {
        "owner": "Antigravity 2 (train_pipeline/ & rl_pipeline/)",
        "compute": "Pure CPU + PyTorch FSDP Real 300-Step Execution Backend",
        "overall_pass": all_pass,
        "check_1_midtrain_loader_and_mask": check1_midtrain,
        "check_2_dapo_scaffold_and_telemetry": check2_dapo,
        "check_3_strategy_free_state_eval_alignment": check3_state_eval,
    }
    out_path = RL_ROOT / "outputs" / "antigravity2_cpu_selfcheck_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TI-ONE 2x8 H20 Downstream DAPO Execution Backend.")
    parser.add_argument("--arm", type=str, default="Ours", choices=["B0", "B2", "Polya-adapted", "Ours"])
    parser.add_argument("--ckpt_path", type=str, default="models/Qwen3-1.7B-Base")
    parser.add_argument("--rl_prompts_path", type=Path, default=None)
    parser.add_argument("--vllm_api_base", type=str, default="", help="Optional vLLM rollout server URLs")
    parser.add_argument(
        "--vllm_weight_sync_mode",
        type=str,
        default="none",
        choices=["none", "http_reload_ckpt", "allow_stale_for_ablation"],
        help="Required when --vllm_api_base is set to prevent silent stale-weight rollouts",
    )
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--resume_from_checkpoint", type=Path, default=None, help="Resume full DAPO state from checkpoint dir")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "fsdp", "ddp"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rollout_token_budget", type=int, default=50_000_000)
    parser.add_argument("--target_accuracy", type=float, default=0.80)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--target_effective_batch_groups", type=int, default=None)
    parser.add_argument("--max_response_length", type=int, default=None)
    parser.add_argument("--policy_micro_batch_size", type=int, default=4)
    parser.add_argument("--rollout_prompt_batch_size", type=int, default=4, help="Prompts generated per FSDP summon")
    parser.add_argument("--ppo_epochs", type=int, default=1)
    parser.add_argument("--min_lr", type=float, default=1e-7)
    parser.add_argument("--warmup_updates", type=int, default=15)
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--no_ema", action="store_true", help="Disable CPU EMA tracking")
    parser.add_argument("--eval_every", type=int, default=25)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--zero_step_eval_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_dev_states_after_rl", action="store_true", default=True)
    parser.add_argument("--no_eval_dev_states_after_rl", dest="eval_dev_states_after_rl", action="store_false")
    parser.add_argument("--eval_dev_states_only", action="store_true", help="Only run 8-problem/16-state eval")
    parser.add_argument("--smoke_1step", action="store_true", help="Run 1-step PyTorch DAPO update smoke test")
    parser.add_argument("--smoke_train_loop", action="store_true", help="Run 2-step end-to-end DAPO train loop smoke")
    parser.add_argument("--use_real_weights", action="store_true", help="Load full 1.7B weights in --smoke_1step")
    parser.add_argument("--selfcheck_cpu", action="store_true", help="Run all 3 Antigravity 2 pure-CPU self-checks")
    args = parser.parse_args(argv)

    if args.smoke_1step:
        res = run_1step_dapo_pytorch_smoke(arm=args.arm, use_real_weights=args.use_real_weights)
        print("=" * 92)
        print(f"[DAPO 1-Step PyTorch Smoke] arm={res['arm']} | pass={res['pass']} | "
              f"pg_loss={res['pg_loss']} | grad_norm={res['grad_norm']} | "
              f"clip={res['clip_range']} | env_mask_diff={res['env_obs_mask_perturbation_diff']}")
        print("=" * 92)
        return 0 if res["pass"] else 1

    if args.smoke_train_loop:
        smoke_out = RL_ROOT / "outputs" / f"smoke_dapo_run_{args.arm}"
        tel = run_distributed_dapo(
            arm=args.arm,
            ckpt_path=args.ckpt_path,
            rl_prompts_path=args.rl_prompts_path,
            output_dir=smoke_out,
            steps=2,
            rollout_token_budget=100_000,
            target_accuracy=args.target_accuracy,
            group_size=4,
            target_effective_batch_groups=1,
            max_response_length=16,
            policy_micro_batch_size=2,
            ppo_epochs=1,
            eval_every=1,
            save_every=0,
            zero_step_eval_size=2,
            eval_dev_states_after_rl=True,
            seed=args.seed,
            tiny_smoke_model=True,
        )
        print("=" * 92)
        print(f"[DAPO 2-Step End-to-End Loop Smoke] steps={tel['steps_completed']} | "
              f"cum_tokens={tel['cumulative_rollout_tokens_used']} | "
              f"ckpt={tel['final_ckpt_dir']} | PASS")
        print("=" * 92)
        return 0

    if args.selfcheck_cpu:
        rep = run_all_antigravity2_selfchecks()
        c1 = rep["check_1_midtrain_loader_and_mask"]
        c2 = rep["check_2_dapo_scaffold_and_telemetry"]
        c3 = rep["check_3_strategy_free_state_eval_alignment"]
        sm1 = c1["pytorch_1step_causal_lm_smoke"]
        sm2 = c2["pytorch_1step_dapo_smoke"]
        print("=" * 92)
        print(f"Antigravity 2 Pure-CPU + 1-Step PyTorch Self-Check Suite | overall_pass={rep['overall_pass']}")
        print("=" * 92)
        print(
            f"[Check 1: train_pipeline Mid-Train + 1-Step PyTorch Smoke] "
            f"{'PASS' if c1['overall_pass'] else 'FAIL'} | "
            f"1step_loss={sm1['loss']}, grad_norm={sm1['grad_norm']}, masked_diff={sm1['masked_logit_perturbation_diff']}"
        )
        print(
            f"[Check 2: rl_pipeline DAPO + 1-Step PyTorch PG Smoke]      "
            f"{'PASS' if c2['pass'] else 'FAIL'} | "
            f"1step_pg_loss={sm2['pg_loss']}, grad_norm={sm2['grad_norm']}, clip={sm2['clip_range']}, env_mask_diff={sm2['env_obs_mask_perturbation_diff']}"
        )
        print(
            f"[Check 3: Strategy-Free 8-Prob/16-State Eval Alignment]    "
            f"{'PASS' if c3['pass'] else 'FAIL'} | "
            f"max_new_tokens={c3['contract']['max_new_tokens']} | "
            f"problems={c3['cluster_bootstrap_summary']['n_problems']}, states={c3['cluster_bootstrap_summary']['n_states']}"
        )
        print("=" * 92)
        return 0 if rep["overall_pass"] else 1

    if args.eval_dev_states_only:
        out_root = args.output_dir or (resolve_midtrain_data_root() / "outputs" / "state_eval")
        out_file = out_root / f"dev_states_16_{args.arm}.jsonl"
        recs = evaluate_checkpoint_on_dev_states(
            arm=args.arm,
            model_or_path=args.ckpt_path,
            max_new_tokens=384,
            output_jsonl_path=out_file,
        )
        print(f"[StateEval] Completed {len(recs)} probe generations (16 unguided + 16 guided) -> {out_file}")
        return 0

    # Real 300-Step Distributed PyTorch FSDP + DAPO Execution Entrypoint
    tel = run_distributed_dapo(
        arm=args.arm,
        ckpt_path=args.ckpt_path,
        rl_prompts_path=args.rl_prompts_path,
        output_dir=args.output_dir,
        steps=args.steps,
        rollout_token_budget=args.rollout_token_budget,
        target_accuracy=args.target_accuracy,
        group_size=args.group_size,
        target_effective_batch_groups=args.target_effective_batch_groups,
        max_response_length=args.max_response_length,
        policy_micro_batch_size=args.policy_micro_batch_size,
        rollout_prompt_batch_size=args.rollout_prompt_batch_size,
        ppo_epochs=args.ppo_epochs,
        eval_every=args.eval_every,
        save_every=args.save_every,
        zero_step_eval_size=args.zero_step_eval_size,
        vllm_api_base=args.vllm_api_base,
        vllm_weight_sync_mode=args.vllm_weight_sync_mode,
        min_lr=args.min_lr,
        warmup_updates=args.warmup_updates,
        ema_decay=args.ema_decay,
        enable_ema=not args.no_ema,
        resume_from_checkpoint=args.resume_from_checkpoint,
        backend=args.backend,
        eval_dev_states_after_rl=args.eval_dev_states_after_rl,
        seed=args.seed,
        tiny_smoke_model=False,
    )
    print(json.dumps(tel, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
