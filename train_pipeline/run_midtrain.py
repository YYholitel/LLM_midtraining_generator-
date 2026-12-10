"""TI-ONE 2x8 H20 Distributed Mid-Training Execution Backend (`train_pipeline/run_midtrain.py`).

Supports:
  - Auto-probing distributed training frameworks (PyTorch Native FSDP / DeepSpeed / DDP)
  - Real `Qwen3ForCausalLM` training loop (`bf16`, `seq_len=4096`, `lr=2e-5`, cosine warmup)
  - Strict 4D block-diagonal `cu_seqlens` intra-document attention mask + per-doc `position_ids`
  - Strict `-100` label masking on `loss_mask == 0` (`env_obs_spans` + doc-start tokens)
  - Saving full HuggingFace format checkpoints (`save_pretrained`)
  - `--smoke_1step` minimal 1-step forward + backward + optimizer step verification
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .checkpointing import (
    DEFAULT_CHECKPOINT_TOKENS,
    MidtrainCheckpoints,
    ResumableBatchSampler,
    global_token_counts,
    parquet_fingerprint,
    rank_zero,
    read_50m_continuation,
    restore_rng,
)
from .dataset_and_mask import (
    IGNORE_INDEX,
    PROJECT_ROOT,
    TRAIN_ROOT,
    LazyPackedParquetDataset,
    PackedParquetDataset,
    collate_packed_batch,
    load_and_validate_parquet_shards,
    load_midtrain_config,
    prepare_pytorch_packed_tensors,
    resolve_arm_shard_dir,
    resolve_midtrain_data_root,
    run_cpu_forward_and_masked_loss_dryrun,
)


def probe_cluster_frameworks() -> Dict[str, Any]:
    """Probe installed distributed training frameworks and hardware topology."""
    info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "nccl_available": dist.is_nccl_available() if hasattr(dist, "is_nccl_available") else False,
    }
    try:
        import transformers
        info["transformers_version"] = transformers.__version__
    except Exception:
        info["transformers_version"] = None

    try:
        import accelerate
        info["accelerate_version"] = accelerate.__version__
    except Exception:
        info["accelerate_version"] = None

    try:
        import torch.distributed.fsdp as fsdp  # noqa: F401
        info["pytorch_fsdp_available"] = True
    except Exception:
        info["pytorch_fsdp_available"] = False

    try:
        import deepspeed  # type: ignore
        info["deepspeed_version"] = deepspeed.__version__
    except Exception:
        info["deepspeed_version"] = None

    try:
        import flash_attn  # type: ignore
        info["flash_attn_version"] = flash_attn.__version__
    except Exception:
        info["flash_attn_version"] = None

    # Priority: PyTorch Native FSDP (zero external compiler drift on 2x8 H20) -> DeepSpeed -> DDP
    if info["pytorch_fsdp_available"]:
        info["selected_backend"] = "pytorch_fsdp"
    elif info["deepspeed_version"] is not None:
        info["selected_backend"] = "deepspeed"
    else:
        info["selected_backend"] = "pytorch_ddp"

    return info


def compute_shifted_masked_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Compute exact shifted causal LM cross-entropy where `labels == -100` (`loss_mask == 0`)
    contributes zero loss and zero backward gradient.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    active_tokens = int((shift_labels != IGNORE_INDEX).sum().item())
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
        reduction="mean",
    )
    return loss, active_tokens


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps - 1))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _load_causal_lm_compat(
    model_dir: str,
    dtype: torch.dtype,
    attn_implementation: str,
) -> Any:
    """Load AutoModelForCausalLM across both transformers 4.57 (`torch_dtype`) and 5.x (`dtype`)."""
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=dtype,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        )


def run_1step_pytorch_smoke(
    *,
    arm: str = "Ours",
    budget_tag: str = "dryrun",
    data_root: Optional[Path] = None,
    model_path: Optional[Path] = None,
    output_ckpt_dir: Optional[Path] = None,
    use_real_weights: bool = False,
    seq_len_smoke: int = 128,
) -> Dict[str, Any]:
    """Execute a real 1-step PyTorch Qwen3ForCausalLM forward + backward + AdamW update smoke test.

    Verifies:
      1. Real `Qwen3ForCausalLM` accepts the 4D block-diagonal `cu_seqlens` attention mask & per-doc `position_ids`.
      2. Perturbing logits on `labels == -100` (`env_obs_spans` + doc-start tokens) produces 0.0 gradient difference.
      3. Backward pass & `AdamW.step()` produce finite loss and finite gradient norm (`no NaN/Inf`).
      4. Saving HuggingFace checkpoint (`save_pretrained`) succeeds cleanly.
    """
    t0 = time.perf_counter()
    cfg = load_midtrain_config()
    resolved_root = resolve_midtrain_data_root(data_root)
    shard_dir = resolve_arm_shard_dir(arm, budget_tag=budget_tag, data_root=resolved_root, config=cfg)
    if shard_dir is None or not shard_dir.exists():
        raise FileNotFoundError(f"Cannot run 1-step smoke: missing shard_dir={shard_dir}")

    rows, _ = load_and_validate_parquet_shards(shard_dir, max_sequences=8)
    target_row = next((row for row in rows if row.get("loss_mask_spans")), None)
    if target_row is None and use_real_weights and arm != "B2":
        from pyarrow.parquet import ParquetFile

        shards = shard_dir / "shards" if (shard_dir / "shards").is_dir() else shard_dir
        for shard in sorted(shards.glob("*.parquet")):
            for batch in ParquetFile(shard).iter_batches(batch_size=32):
                target_row = next((row for row in batch.to_pylist() if row.get("loss_mask_spans")), None)
                if target_row is not None:
                    break
            if target_row is not None:
                break
        if target_row is None:
            raise ValueError(f"No environment-observation spans in formal smoke shards: {shard_dir}")
    target_row = target_row or rows[0]

    spans = target_row.get("loss_mask_spans") or []
    row_len = int(target_row["valid_token_len"])
    window_start = max(0, spans[0][0] - 32) if spans else 0
    window_end = min(row_len, window_start + 256)
    eff_seq_len = min(
        max(seq_len_smoke, (spans[0][1] - window_start + 16) if spans else seq_len_smoke),
        window_end - window_start,
    )
    if window_start:
        target_row = {
            **target_row,
            "input_ids": target_row["input_ids"][window_start:window_end],
            "valid_token_len": window_end - window_start,
            "cu_seqlens": [0] + [
                b - window_start for b in target_row["cu_seqlens"] if window_start < b < window_end
            ] + [window_end - window_start],
            "loss_mask_spans": [
                [max(s, window_start) - window_start, min(e, window_end) - window_start]
                for s, e in spans if s < window_end and e > window_start
            ],
        }

    base_model_dir = Path(model_path) if model_path else (PROJECT_ROOT / cfg["student_base"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    if use_real_weights:
        model = _load_causal_lm_compat(
            str(base_model_dir), dtype=dtype, attn_implementation="eager",
        ).to(device)
    else:
        # Build a structural replica using Qwen3Config from models/Qwen3-1.7B-Base/config.json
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.1)

    item = prepare_pytorch_packed_tensors(
        target_row,
        max_seq_len=eff_seq_len,
        attn_dtype=dtype,
    )
    batch = collate_packed_batch([item])
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    position_ids = batch["position_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    # Forward pass with 4D block-diagonal intra-doc causal mask
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    )
    loss, active_tokens = compute_shifted_masked_causal_lm_loss(outputs.logits, labels)
    env_targets = torch.zeros_like(labels[..., 1:], dtype=torch.bool)
    for start, end in target_row.get("loss_mask_spans") or []:
        env_targets[..., max(0, start - 1):max(0, end - 1)] = True
    env_target_count = int(env_targets.sum().item())
    if use_real_weights and arm != "B2" and env_target_count == 0:
        raise ValueError("Real-weight smoke window did not include an environment-observation target")
    outputs.logits.retain_grad()

    # Verify that perturbing logits on masked positions (labels == -100) has 0.0 effect on loss & gradients
    with torch.no_grad():
        perturbed_logits = outputs.logits.clone()
        shift_labels = labels[..., 1:]
        masked_pos = shift_labels == IGNORE_INDEX
        perturbed_logits[..., :-1, :][masked_pos] += 500.0
        loss_perturbed, _ = compute_shifted_masked_causal_lm_loss(perturbed_logits, labels)
        masked_logit_diff = float(abs(loss.item() - loss_perturbed.item()))

    optimizer.zero_grad()
    loss.backward()
    env_grad_max = (
        float(outputs.logits.grad[..., :-1, :][env_targets].abs().max().item())
        if env_target_count else None
    )
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item())
    optimizer.step()

    # Save smoke checkpoint in HuggingFace format
    smoke_ckpt_dir = output_ckpt_dir or (TRAIN_ROOT / "outputs" / f"smoke_1step_ckpt_{arm}")
    smoke_ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(smoke_ckpt_dir))

    is_ok = (
        math.isfinite(loss.item())
        and math.isfinite(grad_norm)
        and grad_norm > 0.0
        and masked_logit_diff == 0.0
        and (env_grad_max == 0.0 if env_target_count else (not use_real_weights or arm == "B2"))
        and (smoke_ckpt_dir / "config.json").exists()
    )

    report = {
        "arm": arm,
        "device": str(device),
        "dtype": str(dtype),
        "use_real_weights": use_real_weights,
        "seq_len_tested": eff_seq_len,
        "active_loss_tokens": active_tokens,
        "masked_ignored_tokens": int((labels[..., 1:] == IGNORE_INDEX).sum().item()),
        "loss": round(float(loss.item()), 6),
        "grad_norm": round(grad_norm, 6),
        "masked_logit_perturbation_diff": masked_logit_diff,
        "env_obs_target_tokens": env_target_count,
        "env_obs_max_abs_logit_grad": env_grad_max,
        "hf_ckpt_saved_path": str(smoke_ckpt_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "pass": is_ok,
    }
    return report


def run_distributed_midtrain(
    *,
    arm: str,
    budget_tag: str = "200M",
    data_root: Optional[Path] = None,
    model_path: Optional[Path] = None,
    output_ckpt_dir: Optional[Path] = None,
    backend: str = "auto",
    max_steps: Optional[int] = None,
    checkpoint_interval_tokens: int = DEFAULT_CHECKPOINT_TOKENS,
    resume_from_checkpoint: Optional[str] = None,
    stop_after_tokens: Optional[int] = None,
    continue_from_50m: Optional[Path] = None,
    ordered_shards: bool = False,
    shard_dir_override: Optional[Path] = None,
    config_path: Optional[Path] = None,
    seed: Optional[int] = None,
    lazy_dataset: bool = True,
    use_flash_varlen: bool = False,
) -> Dict[str, Any]:
    """Train and checkpoint at optimizer boundaries using global non-padding token counts."""
    for name, value in (
        ("checkpoint_interval_tokens", checkpoint_interval_tokens),
        ("max_steps", max_steps),
        ("stop_after_tokens", stop_after_tokens),
    ):
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive")
    if resume_from_checkpoint is not None and continue_from_50m is not None:
        raise ValueError("Use either resume_from_checkpoint or continue_from_50m")
    cfg = load_midtrain_config(config_path)
    if cfg["arms"][arm].get("skip_midtrain"):
        return {"arm": arm, "status": "SKIPPED_B0", "pass": True}

    hp = cfg["shared_hyperparameters"]
    resolved_root = resolve_midtrain_data_root(data_root)
    shard_dir = shard_dir_override or (
        resolved_root / "packed_shards" / cfg["arms"][arm]["shard_dir_template"].format(budget=budget_tag)
    )
    if shard_dir is None or not shard_dir.exists():
        raise FileNotFoundError(f"Shard directory not found for arm={arm}: {shard_dir}")

    # Initialize distributed process group if launched under torchrun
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
    if seed is not None:
        import numpy as np

        random.seed(seed + rank)
        np.random.seed(seed + rank)
        torch.manual_seed(seed + rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    base_model_dir = Path(model_path) if model_path else (PROJECT_ROOT / cfg["student_base"])
    ckpt_out = Path(output_ckpt_dir) if output_ckpt_dir else (resolved_root / "checkpoints" / f"midtrain_{budget_tag}" / arm)

    if rank == 0:
        print(
            f"[MidTrain] arm={arm} | budget={budget_tag} | world_size={world_size} | "
            f"device={device} | dtype={dtype} | shards={shard_dir}",
            flush=True,
        )

    probe = probe_cluster_frameworks()
    use_fa2 = bool(use_flash_varlen and device.type == "cuda" and probe.get("flash_attn_version") is not None)
    attn_impl = "flash_attention_2" if use_fa2 else ("sdpa" if device.type == "cuda" else "eager")
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
    model = _load_causal_lm_compat(
        str(base_model_dir),
        dtype=dtype,
        attn_implementation=attn_impl,
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Wrap with PyTorch FSDP on multi-GPU
    eff_backend = probe["selected_backend"] if backend == "auto" else backend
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
            device_id=device,
            use_orig_params=True,
        )
    elif is_distributed and world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    if lazy_dataset:
        dataset: Any = LazyPackedParquetDataset(
            shard_dir,
            max_seq_len=int(hp["seq_len"]),
            pad_token_id=int(hp["eos_token_id"]),
            attn_dtype=dtype,
            return_4d_mask=not use_fa2,
        )
    else:
        dataset = PackedParquetDataset(
            shard_dir,
            max_seq_len=int(hp["seq_len"]),
            pad_token_id=int(hp["eos_token_id"]),
            attn_dtype=dtype,
            return_4d_mask=not use_fa2,
        )
    micro_bs = int(hp["micro_batch_size_per_gpu"])
    grad_accum = int(hp["gradient_accumulation_steps"])
    if ordered_shards:
        # Whole Parquet shards are ordered chapters/slabs. Never repeat a row,
        # pull a row from a later shard early, or mix shards in an update.
        import pyarrow.parquet as pq

        shards = shard_dir / "shards" if (shard_dir / "shards").is_dir() else shard_dir
        update_rows = world_size * micro_bs * grad_accum
        max_row_len = (
            dataset.max_valid_token_len()
            if isinstance(dataset, LazyPackedParquetDataset)
            else max((row["valid_token_len"] for row in dataset.rows), default=0)
        )
        if max_row_len > int(hp["seq_len"]):
            raise ValueError("Ordered corpus contains rows longer than the configured sequence length")
        for path in sorted(shards.glob("*.parquet")):
            rows = pq.ParquetFile(path).metadata.num_rows
            if not rows or rows % update_rows:
                raise ValueError(f"{path} has {rows} rows, expected a positive multiple of {update_rows}")
    if is_distributed:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                     shuffle=not ordered_shards, seed=seed or 0)
    elif ordered_shards:
        sampler = SequentialSampler(dataset)
    else:
        sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed or 0))
    if continue_from_50m is not None:
        if len(dataset) % (world_size * micro_bs):
            raise ValueError("Continuation rows must divide evenly across ranks and micro-batches")
        total_toks = (
            dataset.total_valid_tokens()
            if isinstance(dataset, LazyPackedParquetDataset)
            else sum(row["valid_token_len"] for row in dataset.rows)
        )
        if total_toks != 150_000_000:
            raise ValueError("Continuation has to consume exactly 150M non-padding tokens")
    batch_sampler = ResumableBatchSampler(sampler, micro_bs, drop_last=False)
    total_batches = len(batch_sampler)
    if total_batches == 0:
        raise ValueError(f"No training batches in {shard_dir}")
    loader = DataLoader(
        dataset, batch_sampler=batch_sampler, collate_fn=collate_packed_batch,
        generator=torch.Generator().manual_seed(1),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(hp["learning_rate"]),
        betas=(float(hp["adam_beta1"]), float(hp["adam_beta2"])),
        weight_decay=float(hp["weight_decay"]),
    )

    total_optim_steps = (total_batches + grad_accum - 1) // grad_accum
    if max_steps is not None:
        total_optim_steps = min(total_optim_steps, max_steps)
    contract = {
        "arm": arm,
        "budget": budget_tag,
        "backend": "fsdp" if use_fsdp else "ddp" if world_size > 1 else "single",
        "model": str(base_model_dir.resolve()),
        "torch_version": str(torch.__version__),
        "dtype": str(dtype),
        "world_size": world_size,
        "corpus_sha256": parquet_fingerprint(shard_dir),
        "batches": total_batches,
        "gradient_accumulation": grad_accum,
        "optimizer_steps": total_optim_steps,
        "checkpoint_interval_tokens": checkpoint_interval_tokens,
        "hyperparameters": hp,
    }
    if ordered_shards:
        contract["sampler"] = "ordered_parquet_shards_v1"
    if seed is not None:
        contract["seed"] = seed
    continuation = None
    if continue_from_50m is not None:
        continuation = rank_zero(lambda: read_50m_continuation(continue_from_50m, contract))
        prior_progress = continuation["progress"]
        total_optim_steps += prior_progress["optimizer_steps"]
        contract.update(
            stage_offset_steps=prior_progress["optimizer_steps"],
            stage_offset_tokens=prior_progress["packed_tokens"],
            stage_source_sha256=continuation["source_sha256"],
            optimizer_steps=total_optim_steps,
        )
    warmup_steps = max(1, int(round(total_optim_steps * float(hp["warmup_ratio"]))))
    contract["warmup_steps"] = warmup_steps
    checkpoints = MidtrainCheckpoints(ckpt_out, contract, device)

    def export_hf(directory: Path) -> None:
        raw_model = model.module if hasattr(model, "module") else model
        save_kwargs = {}
        if use_fsdp:
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            # CPU parameters already reside on the export device.
            on_gpu = device.type == "cuda"
            save_policy = FullStateDictConfig(offload_to_cpu=on_gpu, rank0_only=on_gpu)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
                save_kwargs["state_dict"] = model.state_dict()

        def write() -> None:
            directory.mkdir(parents=True, exist_ok=True)
            raw_model.save_pretrained(str(directory), **save_kwargs)
            tokenizer.save_pretrained(str(directory))

        rank_zero(write)

    model.train()
    optimizer.zero_grad()
    progress = {"optimizer_steps": 0, "next_batch": 0, "packed_tokens": 0, "active_loss_tokens": 0}
    last_checkpoint = None
    if resume_from_checkpoint is not None:
        progress, random_state, last_checkpoint = checkpoints.load(resume_from_checkpoint, model, optimizer)
        batch_sampler.start_batch = progress["next_batch"]
        restore_rng(random_state, device)
        if rank == 0:
            print(f"[MidTrainResume] checkpoint={last_checkpoint} | progress={progress}", flush=True)
    elif continuation is not None:
        source = MidtrainCheckpoints(ckpt_out, continuation["source_contract"], device)
        progress, random_state, last_checkpoint = source.load(str(continue_from_50m), model, optimizer)
        if progress != continuation["progress"]:
            raise ValueError("50M checkpoint changed during continuation initialization")
        progress["next_batch"] = 0
        restore_rng(random_state, device)
        if rank == 0:
            upcoming_lr = _cosine_lr(
                progress["optimizer_steps"], total_optim_steps, float(hp["learning_rate"]),
                float(hp["min_learning_rate"]), warmup_steps,
            )
            print(f"[MidTrainContinue200M] checkpoint={last_checkpoint} | progress={progress} | "
                  f"prior_lr={optimizer.param_groups[0]['lr']:.3e} | next_lr={upcoming_lr:.3e} | "
                  f"schedule_steps={total_optim_steps}", flush=True)

    accum_loss = 0.0
    accum_packed = 0
    accum_active = 0
    paused = stop_after_tokens is not None and progress["packed_tokens"] >= stop_after_tokens

    if not paused and progress["optimizer_steps"] < total_optim_steps:
        for micro_idx, batch in enumerate(loader, start=batch_sampler.start_batch + 1):
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                position_ids=batch["position_ids"].to(device),
                use_cache=False,
            )
            loss, active_toks = compute_shifted_masked_causal_lm_loss(outputs.logits, batch["labels"].to(device))
            window_size = min(grad_accum, total_batches - progress["next_batch"])
            (loss / window_size).backward()
            accum_loss += float(loss.item()) / window_size
            accum_packed += int(batch["valid_token_len"].sum().item())
            accum_active += active_toks

            if micro_idx - progress["next_batch"] < window_size:
                continue

            lr_now = _cosine_lr(
                progress["optimizer_steps"],
                total_optim_steps,
                float(hp["learning_rate"]),
                float(hp["min_learning_rate"]),
                warmup_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            if use_fsdp:
                grad_norm = float(model.clip_grad_norm_(float(hp["max_grad_norm"])).item())
            else:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(hp["max_grad_norm"])).item()
                )
            optimizer.step()
            optimizer.zero_grad()

            packed, active = global_token_counts(accum_packed, accum_active, device)
            previous_tokens = progress["packed_tokens"]
            progress["optimizer_steps"] += 1
            progress["next_batch"] = micro_idx
            progress["packed_tokens"] += packed
            progress["active_loss_tokens"] += active
            if rank == 0:
                print(
                    f"  [step {progress['optimizer_steps']}/{total_optim_steps}] loss={accum_loss:.4f} | "
                    f"grad_norm={grad_norm:.4f} | lr={lr_now:.2e} | "
                    f"packed_tokens={progress['packed_tokens']:,} | "
                    f"active_loss_tokens={progress['active_loss_tokens']:,}",
                    flush=True,
                )
            accum_loss = 0.0
            accum_packed = accum_active = 0
            milestones = [
                bucket * checkpoint_interval_tokens
                for bucket in range(
                    previous_tokens // checkpoint_interval_tokens + 1,
                    progress["packed_tokens"] // checkpoint_interval_tokens + 1,
                )
            ]
            complete = progress["optimizer_steps"] >= total_optim_steps
            paused = stop_after_tokens is not None and progress["packed_tokens"] >= stop_after_tokens
            if milestones or paused or complete:
                last_checkpoint = checkpoints.save(model, optimizer, progress, milestones, export_hf)
                if rank == 0:
                    print(
                        f"[MidTrainCheckpoint] path={last_checkpoint} | milestones={milestones} | "
                        f"actual_packed_tokens={progress['packed_tokens']}",
                        flush=True,
                    )
            if paused or complete:
                break

    if not paused:
        export_hf(ckpt_out)
    elif last_checkpoint is None:
        raise RuntimeError("Paused training has no committed checkpoint")
    return {
        "arm": arm,
        "budget": budget_tag,
        "backend": eff_backend,
        "world_size": world_size,
        "status": "PAUSED_AT_TOKENS" if paused else "COMPLETED",
        "steps_completed": progress["optimizer_steps"],
        "total_packed_tokens": progress["packed_tokens"],
        "total_active_loss_tokens": progress["active_loss_tokens"],
        "output_ckpt_dir": str(last_checkpoint if paused else ckpt_out),
        "resume_checkpoint_dir": str(last_checkpoint),
        "pass": True,
    }


def verify_all_arms_cpu(
    data_root: Optional[Path] = None,
    budget_tag: str = "dryrun",
) -> Dict[str, Any]:
    """Verify all 4 arms (B0 skip, B2, Polya-adapted, Ours) on pure CPU + 1-step PyTorch smoke."""
    cfg = load_midtrain_config()
    resolved_root = resolve_midtrain_data_root(data_root)
    probe = probe_cluster_frameworks()
    arm_results: Dict[str, Any] = {}
    all_pass = True

    for arm_name, arm_cfg in cfg["arms"].items():
        if arm_cfg.get("skip_midtrain"):
            arm_results[arm_name] = {
                "skip_midtrain": True,
                "token_budget": 0,
                "status": "SKIPPED_AS_CONFIGURED_B0",
                "pass": True,
            }
            continue

        shard_dir = resolve_arm_shard_dir(arm_name, budget_tag=budget_tag, data_root=resolved_root, config=cfg)
        assert shard_dir is not None and shard_dir.exists(), f"Shard dir missing for {arm_name}: {shard_dir}"

        rows, schema_report = load_and_validate_parquet_shards(shard_dir, max_sequences=8)
        target_row = next((r for r in rows if r.get("loss_mask_spans")), rows[0])
        fwd_report = run_cpu_forward_and_masked_loss_dryrun(target_row)

        arm_ok = bool(schema_report["schema_100pct_aligned"] and fwd_report["pass"])
        all_pass = all_pass and arm_ok
        arm_results[arm_name] = {
            "skip_midtrain": False,
            "shard_dir": str(shard_dir),
            "schema_validation": schema_report,
            "cpu_forward_and_mask_dryrun": fwd_report,
            "pass": arm_ok,
        }

    # Also run 1-step real PyTorch Qwen3ForCausalLM forward + backward + AdamW + save_pretrained smoke on Ours
    smoke_1step = run_1step_pytorch_smoke(arm="Ours", budget_tag=budget_tag, data_root=resolved_root)
    all_pass = all_pass and smoke_1step["pass"]

    hp = cfg["shared_hyperparameters"]
    hp_aligned = (
        hp["seq_len"] == 4096
        and hp["intra_doc_attention_mask"] is True
        and hp["mask_doc_start_tokens"] is True
        and hp["mask_env_obs_spans"] is True
    )
    all_pass = all_pass and hp_aligned

    report = {
        "pipeline": "train_pipeline",
        "config_version": cfg["config_version"],
        "framework_probe": probe,
        "data_root": str(resolved_root),
        "budget_tag_tested": budget_tag,
        "hyperparameters_4arm_aligned": hp_aligned,
        "shared_hyperparameters": hp,
        "arms": arm_results,
        "pytorch_1step_causal_lm_smoke": smoke_1step,
        "overall_pass": all_pass,
    }
    out_path = TRAIN_ROOT / "outputs" / "midtrain_cpu_dryrun_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TI-ONE 2x8 H20 Mid-Training Execution Backend.")
    parser.add_argument("--arm", type=str, default="Ours", choices=["B0", "B2", "Polya-adapted", "Ours"])
    parser.add_argument("--budget", type=str, default="200M")
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--model_path", type=Path, default=None)
    parser.add_argument("--output_ckpt_dir", type=Path, default=None)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "fsdp", "deepspeed", "ddp"])
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--checkpoint_interval_tokens", type=int, default=DEFAULT_CHECKPOINT_TOKENS,
                        help="Save a resumable checkpoint after crossing each global non-padding token milestone")
    parser.add_argument("--stop_after_tokens", type=int, default=None,
                        help="Checkpoint and exit at the first optimizer boundary at or beyond this token count")
    parser.add_argument("--resume_from_checkpoint", default=None, metavar="latest|DIRECTORY",
                        help="Resume optimizer, data cursor, token counts and RNG from a committed checkpoint")
    parser.add_argument("--continue_from_50m", type=Path, help="Resume a 50M optimizer checkpoint on a distinct 150M tail")
    parser.add_argument("--ordered_shards", action="store_true", help="Consume lexicographically sorted Parquet slabs in order")
    parser.add_argument("--shard_dir", type=Path, help="Explicit packed shard directory for training")
    parser.add_argument("--config", type=Path, help="Mid-training YAML override for the training loop")
    parser.add_argument("--seed", type=int, help="Set sampler and training RNG seeds")
    parser.add_argument("--eager_dataset", action="store_true", help="Disable lazy Parquet loading and preload all rows in RAM")
    parser.add_argument("--use_flash_varlen", action="store_true", help="Use FlashAttention-2 cu_seqlens varlen path when flash_attn is installed")
    parser.add_argument("--smoke_1step", action="store_true", help="Run 1-step PyTorch CausalLM smoke test")
    parser.add_argument("--use_real_weights", action="store_true", help="Load full 1.7B weights in --smoke_1step")
    parser.add_argument("--dryrun_cpu", action="store_true", help="Run pure-CPU forward/mask dry-run")
    parser.add_argument("--verify_all_arms_cpu", action="store_true", help="Verify all 4 arms + 1-step PyTorch smoke")
    args = parser.parse_args(argv)

    if args.smoke_1step:
        res = run_1step_pytorch_smoke(
            arm=args.arm,
            budget_tag=args.budget,
            data_root=args.data_root,
            model_path=args.model_path,
            output_ckpt_dir=args.output_ckpt_dir,
            use_real_weights=args.use_real_weights,
        )
        print("=" * 88)
        print(f"[MidTrain 1-Step PyTorch Smoke] arm={res['arm']} | pass={res['pass']} | loss={res['loss']} | "
              f"grad_norm={res['grad_norm']} | masked_diff={res['masked_logit_perturbation_diff']} | "
              f"env_obs_tokens={res['env_obs_target_tokens']} | env_obs_max_grad={res['env_obs_max_abs_logit_grad']} | "
              f"ckpt={res['hf_ckpt_saved_path']}")
        print("=" * 88)
        return 0 if res["pass"] else 1

    if args.verify_all_arms_cpu or args.dryrun_cpu:
        rep = verify_all_arms_cpu(data_root=args.data_root, budget_tag=args.budget)
        sm = rep["pytorch_1step_causal_lm_smoke"]
        print("=" * 88)
        print(f"[TrainPipeline CPU Dry-Run + 1-Step PyTorch Smoke] overall_pass={rep['overall_pass']}")
        print(f"  Framework Probe: {rep['framework_probe']}")
        print(f"  1-Step PyTorch Qwen3ForCausalLM Smoke: loss={sm['loss']} | grad_norm={sm['grad_norm']} | "
              f"masked_diff={sm['masked_logit_perturbation_diff']} | pass={sm['pass']}")
        print("=" * 88)
        return 0 if rep["overall_pass"] else 1

    res = run_distributed_midtrain(
        arm=args.arm,
        budget_tag=args.budget,
        data_root=args.data_root,
        model_path=args.model_path,
        output_ckpt_dir=args.output_ckpt_dir,
        backend=args.backend,
        max_steps=args.max_steps,
        checkpoint_interval_tokens=args.checkpoint_interval_tokens,
        stop_after_tokens=args.stop_after_tokens,
        resume_from_checkpoint=args.resume_from_checkpoint,
        continue_from_50m=args.continue_from_50m,
        ordered_shards=args.ordered_shards,
        shard_dir_override=args.shard_dir,
        config_path=args.config,
        seed=args.seed,
        lazy_dataset=not args.eager_dataset,
        use_flash_varlen=args.use_flash_varlen,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
