"""Optimizer-boundary checkpoints for the native mid-training loop."""

from __future__ import annotations

import hashlib
from itertools import islice
import json
from pathlib import Path
import random
from typing import Any, Callable, Optional
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import BatchSampler


DEFAULT_CHECKPOINT_TOKENS = 50_000_000
FORMAT_VERSION = 1


class ResumableBatchSampler(BatchSampler):
    """Skip batches of indices before any Parquet row is materialized."""

    start_batch = 0

    def __iter__(self):
        return islice(super().__iter__(), self.start_batch, None)

    def __len__(self) -> int:
        return super().__len__() - self.start_batch


def rank_zero(action: Callable[[], Any]) -> Any:
    """Run a shared-filesystem operation once and propagate its result or error."""
    if not dist.is_initialized():
        return action()
    payload = [None]
    if dist.get_rank() == 0:
        try:
            payload[0] = (True, action())
        except Exception as exc:
            payload[0] = (False, f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(payload, src=0)
    ok, result = payload[0]
    if not ok:
        raise RuntimeError(result)
    return result


def parquet_fingerprint(arm_dir: Path) -> str:
    def fingerprint() -> str:
        shards_dir = arm_dir / "shards" if (arm_dir / "shards").is_dir() else arm_dir
        shards = sorted(shards_dir.glob("*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No Parquet shards found in {shards_dir}")
        result = hashlib.sha256()
        for shard in shards:
            checksum = hashlib.sha256()
            with shard.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    checksum.update(block)
            result.update(shard.name.encode("utf-8") + b"\0" + checksum.digest())
        return result.hexdigest()

    return rank_zero(fingerprint)


def global_token_counts(packed: int, active: int, device: torch.device) -> tuple[int, int]:
    if not dist.is_initialized():
        return packed, active
    counts = torch.tensor([packed, active], dtype=torch.int64, device=device)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    return tuple(counts.tolist())


def _capture_rng(device: torch.device) -> dict[str, Any]:
    np_kind, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (np_kind, np_keys.tolist(), np_pos, np_has_gauss, np_cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_50m_continuation(source: Path, target_contract: dict[str, Any]) -> dict[str, Any]:
    """Check stage metadata and require a different corpus fingerprint for the tail."""
    filename = source / "training_state.json"
    contents = filename.read_bytes()
    snapshot = json.loads(contents)
    prior = snapshot["contract"]
    progress = snapshot["progress"]
    if (
        snapshot["format_version"] != FORMAT_VERSION
        or prior["budget"] != "50M"
        or target_contract["budget"] != "200M"
        or progress["packed_tokens"] != 50_000_000
        or progress["optimizer_steps"] != prior["optimizer_steps"]
        or progress["next_batch"] != prior["batches"]
        or prior["corpus_sha256"] == target_contract["corpus_sha256"]
    ):
        raise ValueError(f"Expected a committed 50M checkpoint and a distinct 150M tail: {source}")
    unchanged = (
        "arm", "backend", "model", "torch_version", "dtype", "world_size",
        "gradient_accumulation", "checkpoint_interval_tokens", "hyperparameters", "seed", "sampler",
    )
    changed = [field for field in unchanged if prior.get(field) != target_contract.get(field)]
    if changed:
        raise ValueError(f"50M checkpoint execution contract changed: {', '.join(changed)}")
    return {
        "source_contract": prior,
        "source_sha256": hashlib.sha256(contents).hexdigest(),
        "progress": progress,
    }


class MidtrainCheckpoints:
    def __init__(
        self, output_dir: Path, contract: dict[str, Any], device: torch.device,
    ) -> None:
        self.root = output_dir / "training_checkpoints"
        self.contract = contract
        self.device = device
        self.rank = dist.get_rank() if dist.is_initialized() else 0

    def save(
        self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
        progress: dict[str, int], milestones: list[int],
        export_hf: Callable[[Path], None],
    ) -> Path:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

        name = f"step-{progress['optimizer_steps']:08d}-tokens-{progress['packed_tokens']:012d}"
        final = self.root / name

        def prepare() -> str:
            self.root.mkdir(parents=True, exist_ok=True)
            if final.exists():
                raise FileExistsError(f"Complete checkpoint already exists: {final}. Resume from latest.")
            pending = self.root / f".{name}.{uuid4().hex}.pending"
            pending.mkdir()
            return str(pending)

        pending = Path(rank_zero(prepare))
        state = _capture_rng(self.device)
        try:
            model_state, optim_state = get_state_dict(
                model, optimizer, options=StateDictOptions(cpu_offload=True),
            )
            dcp.save({"model": model_state, "optimizer": optim_state}, checkpoint_id=pending / "dcp")
            del model_state, optim_state
            torch.save(state, pending / f"rng-rank-{self.rank:05d}.pt")
            if dist.is_initialized():
                dist.barrier()
            export_hf(pending)

            def publish() -> None:
                for rank in range(self.contract["world_size"]):
                    if not (pending / f"rng-rank-{rank:05d}.pt").is_file():
                        raise ValueError(f"Missing RNG state for rank {rank} in {pending}")
                _atomic_json(pending / "training_state.json", {
                    "format_version": FORMAT_VERSION,
                    "contract": self.contract,
                    "progress": progress,
                    "checkpoint_token_milestones": milestones,
                })
                pending.rename(final)

            rank_zero(publish)
        finally:
            restore_rng(state, self.device)
        return final

    def load(
        self, source: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
    ) -> tuple[dict[str, int], dict[str, Any], Path]:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

        def locate() -> tuple[str, dict[str, int]]:
            if source == "latest":
                entries = [
                    entry for entry in self.root.glob("step-*-tokens-*")
                    if (entry / "training_state.json").is_file()
                ]
                if not entries:
                    raise FileNotFoundError(f"No committed training checkpoints in {self.root}")
                directory = max(entries, key=lambda entry: entry.name)
            else:
                directory = Path(source)
            state = json.loads((directory / "training_state.json").read_text(encoding="utf-8"))
            if state.get("format_version") != FORMAT_VERSION:
                raise ValueError(f"Unsupported checkpoint format: {directory}")
            if state.get("contract") != self.contract:
                actual = state.get("contract") or {}
                keys = sorted(k for k in self.contract.keys() | actual.keys() if actual.get(k) != self.contract.get(k))
                raise ValueError(f"Checkpoint training configuration or corpus changed: {', '.join(keys)}")
            progress = state["progress"]
            batch = progress["next_batch"]
            steps = progress["optimizer_steps"]
            accum = self.contract["gradient_accumulation"]
            total_batches = self.contract["batches"]
            if (
                not 0 < batch <= total_batches
                or (batch % accum and batch != total_batches)
                or steps != self.contract.get("stage_offset_steps", 0) + (batch + accum - 1) // accum
                or not 0 < steps <= self.contract["optimizer_steps"]
                or not 0 <= progress["active_loss_tokens"] <= progress["packed_tokens"]
                or progress["packed_tokens"] <= 0
            ):
                raise ValueError(f"Checkpoint is not at a valid optimizer boundary: {directory}")
            for rank in range(self.contract["world_size"]):
                if not (directory / f"rng-rank-{rank:05d}.pt").is_file():
                    raise ValueError(f"Incomplete checkpoint: missing RNG for rank {rank}")
            return str(directory.resolve()), progress

        directory_text, progress = rank_zero(locate)
        directory = Path(directory_text)
        options = StateDictOptions(cpu_offload=True)
        model_state, optim_state = get_state_dict(model, optimizer, options=options)
        state = {"model": model_state, "optimizer": optim_state}
        dcp.load(state, checkpoint_id=directory / "dcp")
        set_state_dict(
            model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"],
            options=options,
        )
        random_state = torch.load(
            directory / f"rng-rank-{self.rank:05d}.pt", map_location="cpu", weights_only=True,
        )
        return progress, random_state, directory
