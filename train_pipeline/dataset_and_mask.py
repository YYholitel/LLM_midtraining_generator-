"""Parquet Shard Dataset, PyTorch 4D Intra-Doc Attention Mask, Per-Doc Position IDs & `-100` Env-Obs Loss Mask."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
import yaml

TRAIN_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = TRAIN_ROOT.parent
DEFAULT_CONFIG_PATH = TRAIN_ROOT / "configs" / "midtrain_200m_v1.yaml"
DEFAULT_MOCK_DATA_ROOT = PROJECT_ROOT / "corpus_v1" / "outputs" / "mock_data_root"
IGNORE_INDEX = -100

REQUIRED_PARQUET_COLUMNS = (
    "seq_id",
    "seq_len_capacity",
    "valid_token_len",
    "num_docs",
    "input_ids",
    "cu_seqlens",
    "doc_boundaries",
    "doc_ids",
    "branches",
    "loss_mask_spans",
)


def resolve_midtrain_data_root(cli_root: Optional[Union[str, Path]] = None) -> Path:
    if cli_root is not None:
        return Path(cli_root).resolve()
    env_val = os.environ.get("MIDTRAIN_DATA_ROOT", "").strip()
    if env_val:
        return Path(env_val).resolve()
    return DEFAULT_MOCK_DATA_ROOT.resolve()


def load_midtrain_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_arm_shard_dir(
    arm: str,
    budget_tag: str = "200M",
    data_root: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """Resolve the packed Parquet shard directory for a given arm (`B0` returns None)."""
    cfg = config or load_midtrain_config()
    arms_cfg = cfg["arms"]
    if arm not in arms_cfg:
        raise ValueError(f"Unknown arm={arm!r}; expected one of {list(arms_cfg)}")
    arm_entry = arms_cfg[arm]
    if arm_entry.get("skip_midtrain"):
        return None
    root = resolve_midtrain_data_root(data_root)
    subdir_name = arm_entry["shard_dir_template"].format(budget=budget_tag)
    candidate = root / "packed_shards" / subdir_name
    if not candidate.exists() and budget_tag != "dryrun":
        dryrun_fallback = root / "packed_shards" / arm_entry["shard_dir_template"].format(budget="dryrun")
        if dryrun_fallback.exists():
            return dryrun_fallback
    return candidate


def load_and_validate_parquet_shards(
    arm_dir: Union[str, Path],
    max_sequences: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read Parquet shards from `arm_dir/shards/*.parquet` and validate schema alignment with `corpus_v1/`."""
    base_dir = Path(arm_dir)
    shards_dir = base_dir / "shards" if (base_dir / "shards").exists() else base_dir
    files = sorted(shards_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet shards found in {shards_dir}")

    rows: List[Dict[str, Any]] = []
    schema_columns: List[str] = []
    out_of_bounds_errors: List[str] = []

    for pf in files:
        table = pq.read_table(pf)
        if not schema_columns:
            schema_columns = list(table.column_names)
            missing = [c for c in REQUIRED_PARQUET_COLUMNS if c not in schema_columns]
            if missing:
                raise ValueError(f"Parquet shard {pf} missing required columns: {missing}")

        for row in table.to_pylist():
            vlen = int(row["valid_token_len"])
            cap = int(row["seq_len_capacity"])
            ids = row["input_ids"]
            cu = row["cu_seqlens"]
            bounds = row["doc_boundaries"]
            spans = row.get("loss_mask_spans") or []

            if not (0 < vlen == len(ids) <= cap):
                out_of_bounds_errors.append(f"{row['seq_id']}: valid_token_len={vlen}, len(ids)={len(ids)}, cap={cap}")
            if cu[0] != 0 or cu[-1] != vlen or len(cu) != len(bounds) + 1:
                out_of_bounds_errors.append(f"{row['seq_id']}: invalid cu_seqlens={cu}")
            for i in range(len(bounds)):
                if bounds[i] != [cu[i], cu[i + 1]] or not (0 <= cu[i] < cu[i + 1] <= vlen):
                    out_of_bounds_errors.append(f"{row['seq_id']}: boundary mismatch at doc {i}")
            for sp_s, sp_e in spans:
                if not (0 <= sp_s < sp_e <= vlen):
                    out_of_bounds_errors.append(f"{row['seq_id']}: loss_mask_span [{sp_s}, {sp_e}] out of [0, {vlen}]")

            rows.append(row)
            if max_sequences is not None and len(rows) >= max_sequences:
                break
        if max_sequences is not None and len(rows) >= max_sequences:
            break

    return rows, {
        "shard_files_count": len(files),
        "sequences_loaded": len(rows),
        "schema_columns": schema_columns,
        "schema_100pct_aligned": len(out_of_bounds_errors) == 0,
        "out_of_bounds_error_count": len(out_of_bounds_errors),
        "out_of_bounds_errors": out_of_bounds_errors[:10],
    }


def build_intra_doc_causal_attention_mask(
    cu_seqlens: Sequence[int],
    total_len: int,
) -> np.ndarray:
    """Build 2D block-diagonal causal boolean attention mask `[total_len, total_len]` from `cu_seqlens`."""
    if cu_seqlens[0] != 0 or cu_seqlens[-1] > total_len:
        raise ValueError(f"cu_seqlens {cu_seqlens} out of bounds for total_len={total_len}")

    mask = np.zeros((total_len, total_len), dtype=np.bool_)
    for idx in range(len(cu_seqlens) - 1):
        start = int(cu_seqlens[idx])
        end = int(cu_seqlens[idx + 1])
        if not (0 <= start < end <= total_len):
            raise ValueError(f"Invalid doc span [{start}, {end}) in cu_seqlens")
        doc_len = end - start
        mask[start:end, start:end] = np.tril(np.ones((doc_len, doc_len), dtype=np.bool_))
    return mask


def build_per_doc_position_ids(
    cu_seqlens: Sequence[int],
    total_len: int,
) -> np.ndarray:
    """Build 1D `position_ids` `[total_len]` resetting to `0, 1, ...` at every `cu_seqlens` document start."""
    pos_ids = np.zeros(total_len, dtype=np.int64)
    for idx in range(len(cu_seqlens) - 1):
        start = int(cu_seqlens[idx])
        end = int(cu_seqlens[idx + 1])
        pos_ids[start:end] = np.arange(end - start, dtype=np.int64)
    return pos_ids


def build_token_causal_loss_mask(
    valid_token_len: int,
    cu_seqlens: Sequence[int],
    loss_mask_spans: Sequence[Sequence[int]],
    *,
    mask_doc_starts: bool = True,
) -> np.ndarray:
    """Build 1D token loss mask `[valid_token_len]` where `1` = active loss target, `0` = masked."""
    loss_mask = np.ones(valid_token_len, dtype=np.int32)
    if mask_doc_starts:
        for d_start in cu_seqlens[:-1]:
            if 0 <= int(d_start) < valid_token_len:
                loss_mask[int(d_start)] = 0

    for sp in loss_mask_spans:
        s, e = int(sp[0]), int(sp[1])
        if not (0 <= s < e <= valid_token_len):
            raise ValueError(f"loss_mask_span [{s}, {e}) out of bounds for valid_token_len={valid_token_len}")
        loss_mask[s:e] = 0

    return loss_mask


def prepare_pytorch_packed_tensors(
    row: Dict[str, Any],
    *,
    max_seq_len: int = 4096,
    pad_token_id: int = 151643,
    attn_dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Convert a single packed Parquet row into PyTorch tensors with 4D block-diagonal
    intra-doc attention mask, per-doc reset `position_ids`, and `-100` masked `labels`.
    """
    raw_ids = list(row["input_ids"])
    vlen = min(int(row["valid_token_len"]), len(raw_ids), max_seq_len)
    cu_raw = list(row["cu_seqlens"])
    spans_raw = list(row.get("loss_mask_spans") or [])

    # Clip cu_seqlens and loss_mask_spans to vlen
    cu: List[int] = [0]
    for b in cu_raw[1:]:
        if int(b) < vlen:
            cu.append(int(b))
        else:
            cu.append(vlen)
            break

    spans = [[max(0, int(s)), min(vlen, int(e))] for s, e in spans_raw if int(s) < vlen and min(vlen, int(e)) > max(0, int(s))]

    # Pad input_ids to max_seq_len
    padded_ids = np.full(max_seq_len, pad_token_id, dtype=np.int64)
    padded_ids[:vlen] = np.array(raw_ids[:vlen], dtype=np.int64)

    # 1D loss mask -> labels with -100 on masked positions (doc starts, env_obs_spans, and padding)
    valid_loss_mask = build_token_causal_loss_mask(vlen, cu, spans, mask_doc_starts=True)
    full_loss_mask = np.zeros(max_seq_len, dtype=np.int32)
    full_loss_mask[:vlen] = valid_loss_mask

    labels = np.full(max_seq_len, IGNORE_INDEX, dtype=np.int64)
    active_idx = full_loss_mask == 1
    labels[active_idx] = padded_ids[active_idx]

    # Per-document reset position_ids
    pos_ids = build_per_doc_position_ids(cu, max_seq_len)

    # 2D boolean intra-doc causal mask -> 4D additive float mask [1, max_seq_len, max_seq_len]
    bool_mask_2d = build_intra_doc_causal_attention_mask(cu, max_seq_len)
    # For padded tail tokens [vlen:max_seq_len], allow self-attention on diagonal to avoid softmax all-inf NaN
    for p_idx in range(vlen, max_seq_len):
        bool_mask_2d[p_idx, p_idx] = True

    min_val = -1e4 if attn_dtype in (torch.float16, torch.bfloat16) else -1e9
    additive_mask = np.where(bool_mask_2d, 0.0, min_val).astype(np.float32)

    return {
        "input_ids": torch.from_numpy(padded_ids),
        "valid_token_len": torch.tensor(vlen, dtype=torch.int64),
        "labels": torch.from_numpy(labels),
        "loss_mask": torch.from_numpy(full_loss_mask),
        "position_ids": torch.from_numpy(pos_ids),
        "attention_mask_4d": torch.from_numpy(additive_mask).to(dtype=attn_dtype).unsqueeze(0),  # [1, T, T]
    }


class PackedParquetDataset(Dataset):
    """PyTorch Dataset wrapping `corpus_v1/` packed Parquet shards with 4D intra-doc mask & `-100` labels."""

    def __init__(
        self,
        arm_dir: Union[str, Path],
        *,
        max_seq_len: int = 4096,
        pad_token_id: int = 151643,
        attn_dtype: torch.dtype = torch.bfloat16,
        max_sequences: Optional[int] = None,
    ) -> None:
        self.rows, self.schema_report = load_and_validate_parquet_shards(
            arm_dir, max_sequences=max_sequences
        )
        self.max_seq_len = int(max_seq_len)
        self.pad_token_id = int(pad_token_id)
        self.attn_dtype = attn_dtype

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return prepare_pytorch_packed_tensors(
            self.rows[idx],
            max_seq_len=self.max_seq_len,
            pad_token_id=self.pad_token_id,
            attn_dtype=self.attn_dtype,
        )


def collate_packed_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Collate packed items into `[B, T]` and `[B, 1, T, T]` batch tensors."""
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "valid_token_len": torch.stack([b["valid_token_len"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch], dim=0),
        "loss_mask": torch.stack([b["loss_mask"] for b in batch], dim=0),
        "position_ids": torch.stack([b["position_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b["attention_mask_4d"] for b in batch], dim=0),
    }


def run_cpu_forward_and_masked_loss_dryrun(
    row: Dict[str, Any],
    *,
    window_tokens: int = 256,
    hidden_dim: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pure-CPU forward & causal cross-entropy loss dry-run verifying `cu_seqlens` & `loss_mask_spans`."""
    vlen = int(row["valid_token_len"])
    ids = np.array(row["input_ids"], dtype=np.int64)
    cu = list(row["cu_seqlens"])
    spans = list(row.get("loss_mask_spans") or [])

    full_loss_mask = build_token_causal_loss_mask(vlen, cu, spans, mask_doc_starts=True)
    w_end = min(vlen, max(window_tokens, (spans[0][1] + 16) if spans else window_tokens))
    w_end = min(vlen, w_end)

    w_cu = [0]
    for boundary in cu[1:]:
        if boundary < w_end:
            w_cu.append(int(boundary))
        else:
            w_cu.append(w_end)
            break

    attn_mask_2d = build_intra_doc_causal_attention_mask(w_cu, w_end)
    w_loss_mask = full_loss_mask[:w_end]

    cross_doc_leaks = 0
    for d_idx in range(len(w_cu) - 1):
        s_i, e_i = w_cu[d_idx], w_cu[d_idx + 1]
        if s_i > 0 and attn_mask_2d[s_i:e_i, :s_i].any():
            cross_doc_leaks += 1
        if e_i < w_end and attn_mask_2d[s_i:e_i, e_i:].any():
            cross_doc_leaks += 1

    rng = np.random.default_rng(seed)
    w_ids = ids[:w_end]
    emb = np.sin(np.outer(w_ids + 1, np.arange(1, hidden_dim + 1, dtype=np.float64)) * 0.01)
    q = emb @ rng.normal(0.0, 0.2, size=(hidden_dim, hidden_dim))
    k = emb @ rng.normal(0.0, 0.2, size=(hidden_dim, hidden_dim))
    v = emb @ rng.normal(0.0, 0.2, size=(hidden_dim, hidden_dim))

    scores = (q @ k.T) / math.sqrt(hidden_dim)
    scores_masked = np.where(attn_mask_2d, scores, -1e9)
    scores_max = np.max(scores_masked, axis=-1, keepdims=True)
    exp_scores = np.exp(scores_masked - scores_max) * attn_mask_2d
    attn_weights = exp_scores / np.maximum(np.sum(exp_scores, axis=-1, keepdims=True), 1e-12)
    context = attn_weights @ v

    num_classes = 64
    proj_w = rng.normal(0.0, 0.2, size=(hidden_dim, num_classes))
    logits = context[:-1] @ proj_w
    targets = (w_ids[1:] % num_classes).astype(np.int64)
    target_loss_mask = w_loss_mask[1:].astype(np.float64)

    def _masked_ce(lgt: np.ndarray, tgt: np.ndarray, msk: np.ndarray) -> float:
        lmax = np.max(lgt, axis=-1, keepdims=True)
        log_probs = lgt - lmax - np.log(np.sum(np.exp(lgt - lmax), axis=-1, keepdims=True))
        token_nll = -log_probs[np.arange(len(tgt)), tgt]
        denom = max(float(np.sum(msk)), 1.0)
        return float(np.sum(token_nll * msk) / denom)

    loss_val = _masked_ce(logits, targets, target_loss_mask)

    logits_perturbed = logits.copy()
    masked_positions = target_loss_mask == 0.0
    if np.any(masked_positions):
        logits_perturbed[masked_positions] += 500.0
    loss_perturbed = _masked_ce(logits_perturbed, targets, target_loss_mask)
    perturbation_diff = abs(loss_val - loss_perturbed)

    is_finite = math.isfinite(loss_val) and not math.isnan(loss_val) and loss_val > 0.0
    return {
        "seq_id": row["seq_id"],
        "valid_token_len": vlen,
        "window_tested": w_end,
        "num_docs_in_seq": int(row["num_docs"]),
        "total_active_loss_tokens": int(np.sum(full_loss_mask)),
        "total_masked_zero_tokens": int(vlen - np.sum(full_loss_mask)),
        "env_obs_spans_count": len(spans),
        "cross_doc_attention_leaks": cross_doc_leaks,
        "loss_value": round(loss_val, 6),
        "is_finite_no_nan": is_finite,
        "masked_position_perturbation_diff": perturbation_diff,
        "zero_env_obs_loss_leak": perturbation_diff == 0.0,
        "pass": bool(is_finite and cross_doc_leaks == 0 and perturbation_diff == 0.0),
    }
