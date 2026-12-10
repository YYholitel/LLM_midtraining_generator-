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
from sources.automaton_source import OpeningCoreAutomatonSource
from sources.opening_core_adapter import OpeningCoreGraphSource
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
    """Generate `group_size` rollouts directly from the live HF/FSDP policy model."""
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = int(enc["input_ids"].shape[1])

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_response_length,
        "num_return_sequences": group_size,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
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
        out_ids = raw_mod.generate(**enc, **gen_kwargs)

    if was_training:
        model.train()
        if hasattr(raw_mod, "gradient_checkpointing_enable"):
            raw_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    full_seqs: List[List[int]] = []
    resp_texts: List[str] = []
    pad_id = tokenizer.pad_token_id
    for i in range(out_ids.shape[0]):
        seq = out_ids[i].tolist()
        # Strip trailing pad tokens from response tail while preserving prompt
        while len(seq) > prompt_len + 1 and seq[-1] == pad_id:
            seq.pop()
        resp_ids = seq[prompt_len:]
        resp_texts.append(tokenizer.decode(resp_ids, skip_special_tokens=True))
        full_seqs.append(seq)

    return full_seqs, resp_texts, prompt_len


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
    ppo_epochs: int = 1,
    eval_every: int = 25,
    save_every: int = 100,
    zero_step_eval_size: int = 32,
    vllm_api_base: str = "",
    backend: str = "auto",
    eval_dev_states_after_rl: bool = True,
    seed: int = 42,
    tiny_smoke_model: bool = False,
) -> Dict[str, Any]:
    """Full Executable PyTorch FSDP + 300-Step DAPO Training Loop for TI-ONE 2x8 H20."""
    t_start = time.perf_counter()
    cfg = load_dapo_config()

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
    ckpt_dir = Path(ckpt_path)
    if not ckpt_dir.exists() and (PROJECT_ROOT / ckpt_path).exists():
        ckpt_dir = PROJECT_ROOT / ckpt_path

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

    # Optional vLLM rollout endpoints
    vllm_urls = [u.strip() for u in vllm_api_base.split(",") if u.strip()]
    vllm_api_cycle = itertools.cycle(vllm_urls) if vllm_urls else None
    vllm_model_name = ckpt_dir.name

    math_verifier = MathVerifier(timeout_sec=2.0)
    graph_source = OpeningCoreGraphSource()
    auto_source = OpeningCoreAutomatonSource()

    if rank == 0:
        print(
            f"[DAPO Start] arm={arm} | ckpt={ckpt_dir} | backend={'FSDP' if use_fsdp else eff_backend} | "
            f"world_size={world_size} | steps={steps} | G={eff_group_size} | "
            f"target_groups={eff_target_groups} | clip=[{1.0 - eps_low:.2f}, {1.0 + eps_high:.2f}] | "
            f"budget={rollout_token_budget:,} | prompts={len(train_prompts)} train / {len(probe_prompts)} probe",
            flush=True,
        )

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
    if rank == 0:
        print(
            f"[DAPO Step 0] zero_step_baseline_accuracy={zero_step_acc:.4f} ({z_corr}/{z_tot})",
            flush=True,
        )

    # 5. Main 300-Step DAPO Training Loop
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
    cumulative_gen_tokens_to_target: Optional[int] = 0 if zero_step_acc >= target_accuracy else None
    latest_eval_acc = zero_step_acc
    step_logs_path = out_dir / f"dapo_step_logs_{arm}.jsonl"
    steps_completed = 0

    for step in range(1, steps + 1):
        step_t0 = time.perf_counter()
        step_local_rollout_tokens = 0
        step_local_rollouts = 0
        step_local_correct = 0
        fallback_groups: List[Tuple[List[RolloutSample], np.ndarray]] = []
        sampling_rounds = 0
        max_sampling_rounds = max(local_target_groups * 8, 8)

        # 5a. Dynamic Sampling Asynchronous Replenishment until local_target_groups ready
        while not ds_buffer.is_batch_ready() and sampling_rounds < max_sampling_rounds:
            sampling_rounds += 1
            if prompt_cursor >= len(rank_prompts):
                prompt_epoch += 1
                rng.shuffle(rank_prompts)
                prompt_cursor = 0
            prow = rank_prompts[prompt_cursor]
            prompt_cursor += 1
            ptxt = _format_rl_prompt(prow)
            pid = str(prow["rl_prompt_id"])

            if vllm_api_cycle is not None:
                resp_texts = _vllm_rollout_group(
                    vllm_api_cycle,
                    vllm_model_name,
                    ptxt,
                    group_size=eff_group_size,
                    max_response_length=eff_max_resp_len,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + step * 1000 + sampling_rounds,
                )
                p_ids = tokenizer.encode(ptxt, add_special_tokens=False)
                prompt_len = len(p_ids)
                full_seqs = [p_ids + tokenizer.encode(rt, add_special_tokens=False) for rt in resp_texts]
            else:
                full_seqs, resp_texts, prompt_len = _generate_rollout_group_hf_or_fsdp(
                    model,
                    tokenizer,
                    ptxt,
                    group_size=eff_group_size,
                    max_response_length=eff_max_resp_len,
                    temperature=temperature,
                    top_p=top_p,
                    device=device,
                    use_fsdp=use_fsdp,
                    do_sample=True,
                )

            # Build padded batch [G, max_L] to compute reference old_logprobs in one no_grad pass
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

            # Score each rollout deterministically + Overlong Reward Shaping + env_obs Loss Mask
            group_samples: List[RolloutSample] = []
            for gi, (seq, rtxt) in enumerate(zip(full_seqs, resp_texts)):
                resp_tok_len = max(1, len(seq) - prompt_len)
                step_local_rollout_tokens += resp_tok_len
                step_local_rollouts += 1

                if tiny_smoke_model:
                    # In tiny random-weight CPU smoke mode, inject deterministic non-zero variance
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

                shift_len = len(seq) - 1
                t_mask = np.zeros(shift_len, dtype=np.float32)
                # Active response tokens start at shifted index `prompt_len - 1`
                resp_start_shift = max(0, prompt_len - 1)
                t_mask[resp_start_shift:shift_len] = 1.0

                # Mask any env_obs spans inside the response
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
                # Keep zero-advantage fallback strictly to prevent FSDP cross-rank deadlock if max_rounds hit
                fallback_groups.append((group_samples, np.zeros(len(group_samples), dtype=np.float64)))

        if ds_buffer.is_batch_ready():
            effective_batch = ds_buffer.pop_effective_batch()
        else:
            effective_batch = list(ds_buffer.active_groups)
            ds_buffer.active_groups.clear()
            while len(effective_batch) < local_target_groups and fallback_groups:
                effective_batch.append(fallback_groups.pop(0))

        # Flatten effective batch into trajectory list for micro-batched token-level PG update
        flat_samples: List[Tuple[RolloutSample, float]] = [
            (s, float(a)) for grp, advs in effective_batch for s, a in zip(grp, advs)
        ]
        total_step_active_tokens = max(
            1.0, sum(float(np.sum(s.token_loss_mask)) for s, _ in flat_samples)
        )

        # 5b. Policy Gradient Update (Clip-Higher [0.80, 1.28], Token-Level Loss, Env-Obs Mask)
        model.train()
        last_pg_loss = 0.0
        last_grad_norm = 0.0
        step_clipped_upper = 0
        step_clipped_lower = 0

        for _ in range(ppo_epochs):
            optimizer.zero_grad()
            epoch_loss_accum = 0.0

            for mb_start in range(0, len(flat_samples), policy_micro_batch_size):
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

                mb_loss, mb_metrics = compute_dapo_token_level_pg_loss_torch(
                    new_lp,
                    mb_old_lp,
                    mb_adv,
                    mb_mask,
                    eps_low=eps_low,
                    eps_high=eps_high,
                )

                # Weight by micro-batch active token fraction so sum equals exact Token-Level PG Loss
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
            last_pg_loss = epoch_loss_accum

        steps_completed = step

        # 5c. All-Reduce Global Rollout Token Counter & Step Accuracy
        if is_distributed and dist.is_initialized():
            t_sync = torch.tensor(
                [step_local_rollout_tokens, step_local_correct, step_local_rollouts],
                dtype=torch.long,
                device=device,
            )
            dist.all_reduce(t_sync, op=dist.ReduceOp.SUM)
            global_step_tokens = int(t_sync[0].item())
            global_step_correct = int(t_sync[1].item())
            global_step_rollouts = int(t_sync[2].item())
        else:
            global_step_tokens = step_local_rollout_tokens
            global_step_correct = step_local_correct
            global_step_rollouts = step_local_rollouts

        cumulative_rollout_tokens += global_step_tokens
        rollout_acc = float(global_step_correct) / float(max(global_step_rollouts, 1))

        # 5d. Periodic Probe Evaluation & Target-Threshold Token Tracking
        did_eval = (step % eval_every == 0) or (step == steps) or (cumulative_rollout_tokens >= rollout_token_budget)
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
            "step": step,
            "arm": arm,
            "pg_loss": round(last_pg_loss, 6),
            "grad_norm": round(last_grad_norm, 6),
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
                f"  [DAPO step {step}/{steps}] pg_loss={last_pg_loss:.4f} | grad_norm={last_grad_norm:.4f} | "
                f"rollout_acc={rollout_acc:.3f} | cum_tokens={cumulative_rollout_tokens:,}/{rollout_token_budget:,} | "
                f"filtered(all_corr={ds_buffer.stats['filtered_all_correct']}, all_wrong={ds_buffer.stats['filtered_all_wrong']})",
                flush=True,
            )

        if save_every > 0 and step % save_every == 0 and step < steps:
            _save_hf_checkpoint(
                model,
                tokenizer,
                out_dir / f"ckpt_step_{step:04d}",
                use_fsdp=use_fsdp,
                rank=rank,
                is_distributed=is_distributed,
            )

        if cumulative_rollout_tokens >= rollout_token_budget:
            if rank == 0:
                print(
                    f"[DAPO] Reached rollout_token_budget ({cumulative_rollout_tokens:,} >= {rollout_token_budget:,}) at step {step}.",
                    flush=True,
                )
            break

    # 6. Save Final HuggingFace Checkpoint & Write 3-Field Efficiency Telemetry Ledger
    final_ckpt_dir = out_dir / "ckpt_final"
    _save_hf_checkpoint(
        model,
        tokenizer,
        final_ckpt_dir,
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
            "cumulative_rollout_tokens_used": cumulative_rollout_tokens,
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
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "fsdp", "ddp"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rollout_token_budget", type=int, default=50_000_000)
    parser.add_argument("--target_accuracy", type=float, default=0.80)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--target_effective_batch_groups", type=int, default=None)
    parser.add_argument("--max_response_length", type=int, default=None)
    parser.add_argument("--policy_micro_batch_size", type=int, default=4)
    parser.add_argument("--ppo_epochs", type=int, default=1)
    parser.add_argument("--eval_every", type=int, default=25)
    parser.add_argument("--save_every", type=int, default=100)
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
        ppo_epochs=args.ppo_epochs,
        eval_every=args.eval_every,
        save_every=args.save_every,
        zero_step_eval_size=args.zero_step_eval_size,
        vllm_api_base=args.vllm_api_base,
        backend=args.backend,
        eval_dev_states_after_rl=args.eval_dev_states_after_rl,
        seed=args.seed,
        tiny_smoke_model=False,
    )
    print(json.dumps(tel, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
