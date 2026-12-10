"""Core DAPO Mechanisms (NumPy + Differentiable PyTorch Tensors):
Dynamic Sampling, Clip-Higher (0.20/0.28), Token-Level PG Loss, Overlong Shaping & Env-Obs Mask.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import yaml

RL_ROOT = Path(__file__).resolve().parent
DEFAULT_DAPO_CONFIG_PATH = RL_ROOT / "configs" / "dapo_v1.yaml"

REQUIRED_TELEMETRY_KEYS = (
    "zero_step_baseline_accuracy",
    "gain_within_fixed_rollout_token_budget",
    "cumulative_gen_tokens_to_target",
)


def load_dapo_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_DAPO_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def probe_rl_frameworks() -> Dict[str, Any]:
    """Probe installed RL & rollout frameworks on cluster/host."""
    info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "pytorch_fsdp_available": hasattr(torch.distributed, "fsdp"),
    }
    for pkg in ("vllm", "verl", "openrlhf", "trl", "transformers", "accelerate"):
        try:
            m = __import__(pkg)
            info[f"{pkg}_version"] = getattr(m, "__version__", "installed")
        except Exception:
            info[f"{pkg}_version"] = None

    # Default to native_fsdp_vllm (zero external wrapper version drift, direct vLLM + PyTorch FSDP)
    info["selected_rl_backend"] = "native_fsdp_vllm"
    return info


def compute_overlong_reward_penalty(
    gen_token_len: int,
    max_length: int = 1024,
    soft_buffer_length: int = 256,
    max_penalty: float = -1.0,
) -> float:
    """DAPO Overlong Reward Shaping: soft linear penalty in `(max_len - buffer, max_len]`, `-1.0` above `max_len`."""
    if soft_buffer_length <= 0 or max_length <= soft_buffer_length:
        raise ValueError(f"Invalid overlong thresholds: max_length={max_length}, buffer={soft_buffer_length}")
    free_threshold = max_length - soft_buffer_length
    if gen_token_len <= free_threshold:
        return 0.0
    if gen_token_len <= max_length:
        frac = (gen_token_len - free_threshold) / float(soft_buffer_length)
        return float(max_penalty * frac)
    return float(max_penalty)


def apply_overlong_shaped_reward(
    outcome_reward: float,
    gen_token_len: int,
    max_length: int = 1024,
    soft_buffer_length: int = 256,
    max_penalty: float = -1.0,
) -> float:
    return float(
        outcome_reward
        + compute_overlong_reward_penalty(
            gen_token_len,
            max_length=max_length,
            soft_buffer_length=soft_buffer_length,
            max_penalty=max_penalty,
        )
    )


@dataclass
class RolloutSample:
    """A single trajectory rollout within a prompt group of size G."""

    prompt_id: str
    rollout_idx: int
    outcome_correct: bool
    base_reward: float
    shaped_reward: float
    logprobs: np.ndarray        # shape [T]
    old_logprobs: np.ndarray    # shape [T]
    token_loss_mask: np.ndarray # shape [T], 1 for model tokens, 0 for env_obs_spans / padding
    env_obs_spans: List[List[int]] = field(default_factory=list)
    input_ids: Optional[List[int]] = None
    prompt_len: int = 0


class DynamicSamplingBuffer:
    """DAPO Dynamic Sampling: filters out all-correct / all-wrong zero-variance groups
    and asynchronously buffers valid groups until `target_effective_batch_groups` is reached.
    """

    def __init__(
        self,
        target_effective_batch_groups: int = 32,
        min_group_reward_std: float = 1e-6,
        filter_all_correct: bool = True,
        filter_all_wrong: bool = True,
    ) -> None:
        self.target_effective_batch_groups = int(target_effective_batch_groups)
        self.min_group_reward_std = float(min_group_reward_std)
        self.filter_all_correct = bool(filter_all_correct)
        self.filter_all_wrong = bool(filter_all_wrong)
        self.active_groups: List[Tuple[List[RolloutSample], np.ndarray]] = []
        self.stats: Dict[str, int] = {
            "total_groups_seen": 0,
            "filtered_all_correct": 0,
            "filtered_all_wrong": 0,
            "filtered_zero_variance": 0,
            "accepted_effective_groups": 0,
            "total_rollout_tokens_consumed": 0,
        }

    def push_group(self, group: Sequence[RolloutSample]) -> bool:
        """Evaluate a group of G rollouts. Return True if kept, False if filtered out."""
        if not group:
            return False
        self.stats["total_groups_seen"] += 1
        self.stats["total_rollout_tokens_consumed"] += sum(len(s.logprobs) for s in group)

        outcomes = [bool(s.outcome_correct) for s in group]
        if self.filter_all_correct and all(outcomes):
            self.stats["filtered_all_correct"] += 1
            return False
        if self.filter_all_wrong and not any(outcomes):
            self.stats["filtered_all_wrong"] += 1
            return False

        rewards = np.array([s.shaped_reward for s in group], dtype=np.float64)
        std = float(np.std(rewards))
        if std < self.min_group_reward_std:
            self.stats["filtered_zero_variance"] += 1
            return False

        mean = float(np.mean(rewards))
        advantages = (rewards - mean) / (std + 1e-8)
        self.active_groups.append((list(group), advantages))
        self.stats["accepted_effective_groups"] += 1
        return True

    def is_batch_ready(self) -> bool:
        return len(self.active_groups) >= self.target_effective_batch_groups

    def pop_effective_batch(self) -> List[Tuple[List[RolloutSample], np.ndarray]]:
        if not self.is_batch_ready():
            raise RuntimeError(
                f"Async buffer has only {len(self.active_groups)}/{self.target_effective_batch_groups} groups"
            )
        batch = self.active_groups[: self.target_effective_batch_groups]
        self.active_groups = self.active_groups[self.target_effective_batch_groups :]
        return batch


def compute_sequence_token_logprobs_torch(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log-probabilities `[B, T-1]` of `input_ids[:, 1:]` from causal LM `logits`."""
    shift_logits = logits[:, :-1, :]
    shift_targets = input_ids[:, 1:].unsqueeze(-1)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = torch.gather(log_probs, dim=-1, index=shift_targets).squeeze(-1)
    return token_log_probs


def compute_dapo_token_level_pg_loss_torch(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    token_loss_mask: torch.Tensor,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Differentiable PyTorch DAPO Token-Level Policy Gradient Loss with Clip-Higher `[1-eps_low, 1+eps_high]`
    and `env_obs` loss masking (`token_loss_mask == 0` excluded from gradient).

    Shapes:
      - `new_logprobs`: `[N, T]` (requires_grad=True)
      - `old_logprobs`: `[N, T]` (detached)
      - `advantages`: `[N]` or `[N, 1]`
      - `token_loss_mask`: `[N, T]` (`1.0` on valid model response tokens, `0.0` on prompt, padding, and `env_obs_spans`)
    """
    if not (0.0 < eps_low < eps_high < 1.0):
        raise ValueError(f"Clip-Higher requires 0 < eps_low < eps_high < 1, got ({eps_low}, {eps_high})")

    low_bound = 1.0 - eps_low
    high_bound = 1.0 + eps_high

    mask = token_loss_mask.to(dtype=new_logprobs.dtype)
    adv = advantages.view(-1, 1).to(dtype=new_logprobs.dtype)

    log_ratio = torch.clamp(new_logprobs - old_logprobs.detach(), min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, min=low_bound, max=high_bound)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    token_obj = torch.minimum(surr1, surr2)

    active_tokens = torch.clamp(mask.sum(), min=1.0)
    pg_loss = -(token_obj * mask).sum() / active_tokens

    with torch.no_grad():
        active_bool = mask > 0.5
        clipped_upper = int(((ratio > high_bound) & active_bool).sum().item())
        clipped_lower = int(((ratio < low_bound) & active_bool).sum().item())
        total_active = int(active_bool.sum().item())
        total_masked = int((~active_bool).sum().item())

    metrics = {
        "token_level_pg_loss": round(float(pg_loss.item()), 6),
        "is_finite_no_nan": bool(torch.isfinite(pg_loss).item()),
        "eps_low": eps_low,
        "eps_high": eps_high,
        "clip_range": [round(low_bound, 4), round(high_bound, 4)],
        "total_active_tokens": total_active,
        "total_masked_env_or_pad_tokens": total_masked,
        "clipped_upper_tokens": clipped_upper,
        "clipped_lower_tokens": clipped_lower,
    }
    return pg_loss, metrics


def compute_dapo_token_level_pg_loss(
    effective_batch: Sequence[Tuple[Sequence[RolloutSample], np.ndarray]],
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> Dict[str, Any]:
    """NumPy / CPU verification wrapper around `compute_dapo_token_level_pg_loss_torch`."""
    new_lps: List[np.ndarray] = []
    old_lps: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    advs: List[float] = []

    max_t = max(len(s.logprobs) for grp, _ in effective_batch for s in grp)
    for group, group_advs in effective_batch:
        for sample, adv_scalar in zip(group, group_advs):
            t_len = len(sample.logprobs)
            nlp = np.zeros(max_t, dtype=np.float32)
            olp = np.zeros(max_t, dtype=np.float32)
            msk = np.zeros(max_t, dtype=np.float32)
            nlp[:t_len] = sample.logprobs
            olp[:t_len] = sample.old_logprobs
            msk[:t_len] = sample.token_loss_mask
            for sp_s, sp_e in sample.env_obs_spans:
                msk[sp_s:sp_e] = 0.0
            new_lps.append(nlp)
            old_lps.append(olp)
            masks.append(msk)
            advs.append(float(adv_scalar))

    t_new = torch.tensor(np.stack(new_lps), dtype=torch.float32, requires_grad=True)
    t_old = torch.tensor(np.stack(old_lps), dtype=torch.float32)
    t_msk = torch.tensor(np.stack(masks), dtype=torch.float32)
    t_adv = torch.tensor(advs, dtype=torch.float32)

    loss_tensor, metrics = compute_dapo_token_level_pg_loss_torch(
        t_new, t_old, t_adv, t_msk, eps_low=eps_low, eps_high=eps_high
    )
    loss_tensor.backward()
    metrics["total_masked_env_tokens"] = metrics["total_masked_env_or_pad_tokens"]
    return metrics


def build_dapo_efficiency_telemetry(
    *,
    arm: str,
    zero_step_baseline_accuracy: float,
    current_accuracy_at_budget: float,
    fixed_rollout_token_budget: int,
    cumulative_gen_tokens_to_target: Optional[int],
    target_accuracy_threshold: float,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct and validate the required DAPO trajectory efficiency telemetry record."""
    gain = round(float(current_accuracy_at_budget) - float(zero_step_baseline_accuracy), 6)
    record: Dict[str, Any] = {
        "arm": arm,
        "zero_step_baseline_accuracy": round(float(zero_step_baseline_accuracy), 6),
        "current_accuracy_at_budget": round(float(current_accuracy_at_budget), 6),
        "gain_within_fixed_rollout_token_budget": gain,
        "fixed_rollout_token_budget": int(fixed_rollout_token_budget),
        "target_accuracy_threshold": round(float(target_accuracy_threshold), 6),
        "cumulative_gen_tokens_to_target": (
            int(cumulative_gen_tokens_to_target)
            if cumulative_gen_tokens_to_target is not None
            else None
        ),
    }
    if extra_metrics:
        record.update(extra_metrics)
    for req_k in REQUIRED_TELEMETRY_KEYS:
        if req_k not in record:
            raise KeyError(f"Missing required telemetry key {req_k!r}")
    return record
