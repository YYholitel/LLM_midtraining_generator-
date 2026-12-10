"""Stage 5: Pre-tokenization, Equal-Token Budget Mixing & Best-Fit Sequence Packing (`corpus_v1/pack_shards.py`).

Includes Step 3D Hard Checks:
  - Hard Check 3: Character-level `env_obs_spans` -> 4096/8192 window global token-level `loss_mask_spans`
    with Parquet reverse-decoding verification (`verify_parquet_env_obs_loss_mask`) asserting 100%
    exact match on environment output and 0% false masking of reasoning prose.
  - Hard Check 4: Explicit `effective_epochs` per branch in `manifest.json` with hard production gate
    (`EpochOverfitGateError`: synthetic core `<= 2.0`, general replay `<= 1.0`).
"""

from __future__ import annotations

import bisect
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .schema import CorpusRecord, resolve_branch_ratios

DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "Qwen3-1.7B-Base" / "tokenizer.json"
)
DEFAULT_EOS_TOKEN_ID = 151643  # Qwen3 <|endoftext|>

MAX_SYNTHETIC_EFFECTIVE_EPOCHS = 2.0
MAX_REPLAY_EFFECTIVE_EPOCHS = 1.0


class EpochOverfitGateError(RuntimeError):
    """Raised in production mode when any branch exceeds its maximum allowed effective_epochs."""


class Qwen3CpuTokenizer:
    """Lightweight pure-CPU wrapper around HuggingFace Rust `tokenizers.Tokenizer`."""

    def __init__(
        self,
        tokenizer_path: Union[str, Path] = DEFAULT_TOKENIZER_PATH,
        eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
    ) -> None:
        tpath = Path(tokenizer_path)
        if not tpath.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tpath}")
        self.tokenizer = Tokenizer.from_file(str(tpath))
        self.eos_token_id = int(eos_token_id)

    def tokenize_records(
        self,
        records: Sequence[CorpusRecord],
        batch_size: int = 256,
    ) -> Tuple[List[List[int]], List[List[List[int]]], float]:
        """Batch-tokenize records on CPU, updating `rec.token_len` (including trailing EOS).

        Maps character-level `rec.env_obs_spans` strictly to token-level spans `[t_start, t_end]`
        contained within `[char_s, char_e]`.
        """
        t0 = time.perf_counter()
        all_token_ids: List[List[int]] = []
        all_obs_tok_spans: List[List[List[int]]] = []

        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            texts = [r.text for r in batch]
            encodings = self.tokenizer.encode_batch(texts, add_special_tokens=False)

            for rec, enc in zip(batch, encodings):
                ids = list(enc.ids) + [self.eos_token_id]
                rec.token_len = len(ids)
                all_token_ids.append(ids)

                # Convert character env_obs_spans -> strict interior token spans
                tok_spans: List[List[int]] = []
                if rec.env_obs_spans:
                    offsets = enc.offsets
                    for char_s, char_e in rec.env_obs_spans:
                        t_start: Optional[int] = None
                        t_end: Optional[int] = None
                        for tidx, (os_s, os_e) in enumerate(offsets):
                            if os_e <= os_s:
                                continue
                            # Strictly inside [char_s, char_e] so surrounding prose tokens are never masked
                            if os_s >= char_s and os_e <= char_e:
                                if t_start is None:
                                    t_start = tidx
                                t_end = tidx + 1
                        if t_start is not None and t_end is not None and t_end > t_start:
                            tok_spans.append([t_start, t_end])
                all_obs_tok_spans.append(tok_spans)

        elapsed = time.perf_counter() - t0
        return all_token_ids, all_obs_tok_spans, elapsed


def sample_by_token_budget(
    records: Sequence[CorpusRecord],
    token_ids_list: Sequence[List[int]],
    obs_spans_list: Sequence[List[List[int]]],
    *,
    total_token_budget: int,
    branch_ratios: Dict[str, float],
    seed: int = 42,
    enforce_epoch_gate: bool = True,
    max_synthetic_epochs: float = MAX_SYNTHETIC_EFFECTIVE_EPOCHS,
    max_replay_epochs: float = MAX_REPLAY_EFFECTIVE_EPOCHS,
) -> Tuple[List[Tuple[CorpusRecord, List[int], List[List[int]]]], Dict[str, Any]]:
    """Sample documents from each branch strictly by token budget share and check Hard Check 4."""
    rng = random.Random(seed)

    by_branch: Dict[str, List[Tuple[CorpusRecord, List[int], List[List[int]]]]] = defaultdict(list)
    for rec, tids, ospans in zip(records, token_ids_list, obs_spans_list):
        if rec.token_len > 0:
            by_branch[rec.branch].append((rec, tids, ospans))

    sampled_items: List[Tuple[CorpusRecord, List[int], List[List[int]]]] = []
    branch_budget_report: Dict[str, Dict[str, Any]] = {}
    epoch_violations: List[Dict[str, Any]] = []

    for branch, ratio in branch_ratios.items():
        if ratio <= 0.0:
            continue
        pool = list(by_branch.get(branch, []))
        if not pool:
            raise ValueError(
                f"Branch {branch!r} has target ratio {ratio} but 0 available documents!"
            )

        pool_total_tokens = sum(len(x[1]) for x in pool)
        target_tokens = int(round(total_token_budget * ratio))
        req_epochs = target_tokens / max(pool_total_tokens, 1)
        max_allowed_ep = (
            max_replay_epochs if branch == "branch_replay" else max_synthetic_epochs
        )

        if req_epochs > max_allowed_ep:
            v_info = {
                "branch": branch,
                "target_tokens": target_tokens,
                "pool_total_tokens": pool_total_tokens,
                "effective_epochs": round(req_epochs, 4),
                "max_allowed_epochs": max_allowed_ep,
            }
            epoch_violations.append(v_info)
            if enforce_epoch_gate:
                raise EpochOverfitGateError(
                    f"[Hard Check 4 FAIL] Branch {branch!r} requires effective_epochs="
                    f"{req_epochs:.4f} > max_allowed={max_allowed_ep:.1f} "
                    f"(target_tokens={target_tokens}, pool_total_tokens={pool_total_tokens}). "
                    f"Silent multi-epoch oversampling is forbidden in production mode."
                )

        accum_tokens = 0
        branch_sampled: List[Tuple[CorpusRecord, List[int], List[List[int]]]] = []

        # Sample epoch by epoch (shuffled) until target_tokens is reached
        epoch = 0
        reached_budget = False
        while accum_tokens < target_tokens and not reached_budget:
            epoch_pool = list(pool)
            rng.shuffle(epoch_pool)
            epoch += 1
            for item in epoch_pool:
                rec, tids, ospans = item
                tlen = len(tids)
                if accum_tokens + tlen <= target_tokens:
                    branch_sampled.append(item)
                    accum_tokens += tlen
                else:
                    rem = target_tokens - accum_tokens
                    best_item = min(epoch_pool, key=lambda x: abs(len(x[1]) - rem))
                    if abs((accum_tokens + len(best_item[1])) - target_tokens) < abs(
                        accum_tokens - target_tokens
                    ):
                        branch_sampled.append(best_item)
                        accum_tokens += len(best_item[1])
                    reached_budget = True
                    break

        eff_epochs = round(accum_tokens / max(pool_total_tokens, 1), 4)
        sampled_items.extend(branch_sampled)
        branch_budget_report[branch] = {
            "target_ratio": ratio,
            "target_tokens": target_tokens,
            "actual_tokens": accum_tokens,
            "pool_total_tokens": pool_total_tokens,
            "pool_unique_docs": len(pool),
            "sampled_docs": len(branch_sampled),
            "effective_epochs": eff_epochs,
            "max_allowed_epochs": max_allowed_ep,
            "epoch_gate_pass": eff_epochs <= max_allowed_ep,
        }

    # Global shuffle at batch/corpus level
    rng.shuffle(sampled_items)

    actual_total = sum(v["actual_tokens"] for v in branch_budget_report.values())
    max_abs_err = 0.0
    for branch, stats in branch_budget_report.items():
        act_ratio = stats["actual_tokens"] / actual_total if actual_total > 0 else 0.0
        err = abs(act_ratio - stats["target_ratio"])
        stats["actual_ratio"] = round(act_ratio, 6)
        stats["abs_ratio_error"] = round(err, 6)
        max_abs_err = max(max_abs_err, err)

    return sampled_items, {
        "requested_total_token_budget": total_token_budget,
        "actual_total_tokens": actual_total,
        "total_sampled_docs": len(sampled_items),
        "max_branch_ratio_abs_error": round(max_abs_err, 6),
        "enforce_epoch_gate": enforce_epoch_gate,
        "epoch_gate_all_pass": len(epoch_violations) == 0,
        "epoch_violations": epoch_violations,
        "effective_epochs_by_branch": {
            b: st["effective_epochs"] for b, st in branch_budget_report.items()
        },
        "per_branch": branch_budget_report,
    }


def _split_oversized_item(
    rec: CorpusRecord,
    tids: List[int],
    ospans: List[List[int]],
    seq_len: int,
    eos_token_id: int,
) -> List[Tuple[CorpusRecord, List[int], List[List[int]]]]:
    """If a single document exceeds `seq_len`, split it into `<= seq_len` chunks ending with EOS."""
    if len(tids) <= seq_len:
        return [(rec, tids, ospans)]

    chunks: List[Tuple[CorpusRecord, List[int], List[List[int]]]] = []
    step = seq_len - 1
    raw_ids = tids[:-1] if tids and tids[-1] == eos_token_id else tids
    for c_idx, start in enumerate(range(0, len(raw_ids), step)):
        end = start + step
        sub_ids = raw_ids[start:end] + [eos_token_id]
        sub_ospans: List[List[int]] = []
        for sp_s, sp_e in ospans:
            cs = max(sp_s, start) - start
            ce = min(sp_e, end) - start
            if ce > cs:
                sub_ospans.append([cs, ce])
        sub_rec = CorpusRecord(
            doc_id=f"{rec.doc_id}#chunk{c_idx}",
            source=rec.source,
            domain=rec.domain,
            branch=rec.branch,
            difficulty=rec.difficulty,
            template_hash=rec.template_hash,
            sha256=rec.sha256,
            token_len=len(sub_ids),
            text=rec.text,
            env_obs_spans=None,
            meta=dict(rec.meta),
        )
        chunks.append((sub_rec, sub_ids, sub_ospans))
    return chunks


def pack_sequences_best_fit(
    sampled_items: Sequence[Tuple[CorpusRecord, List[int], List[List[int]]]],
    *,
    seq_len: int = 4096,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Best-Fit sequence packing with `cu_seqlens`, `doc_boundaries`, and global `loss_mask_spans`."""
    normalized_items: List[Tuple[CorpusRecord, List[int], List[List[int]]]] = []
    for rec, tids, ospans in sampled_items:
        normalized_items.extend(
            _split_oversized_item(rec, tids, ospans, seq_len=seq_len, eos_token_id=eos_token_id)
        )

    window_size = 512
    ordered_items: List[Tuple[CorpusRecord, List[int], List[List[int]]]] = []
    for w_start in range(0, len(normalized_items), window_size):
        win = list(normalized_items[w_start : w_start + window_size])
        win.sort(key=lambda x: len(x[1]), reverse=True)
        ordered_items.extend(win)

    bins: List[Dict[str, Any]] = []
    # O(N log(min(S, B))) capacity-bucketed Best-Fit index:
    # Maps remaining capacity `rem` -> list of bin indices with exactly `rem` free tokens.
    # Because `rem` is bounded by [1, seq_len], `active_rems` has at most `seq_len` entries!
    rem_buckets: Dict[int, List[int]] = defaultdict(list)
    active_rems: List[int] = []

    for rec, tids, ospans in ordered_items:
        dlen = len(tids)
        pos = bisect.bisect_left(active_rems, dlen)
        if pos < len(active_rems):
            best_rem = active_rems[pos]
            bucket = rem_buckets[best_rem]
            best_bin_idx = bucket.pop()
            if not bucket:
                del rem_buckets[best_rem]
                active_rems.pop(pos)
            target_bin = bins[best_bin_idx]
        else:
            best_bin_idx = len(bins)
            new_bin: Dict[str, Any] = {
                "input_ids": [],
                "cu_seqlens": [0],
                "doc_boundaries": [],
                "doc_ids": [],
                "branches": [],
                "loss_mask_spans": [],
                "valid_token_len": 0,
            }
            bins.append(new_bin)
            target_bin = new_bin

        offset = target_bin["valid_token_len"]
        new_end = offset + dlen
        target_bin["input_ids"].extend(tids)
        target_bin["cu_seqlens"].append(new_end)
        target_bin["doc_boundaries"].append([offset, new_end])
        target_bin["doc_ids"].append(rec.doc_id)
        target_bin["branches"].append(rec.branch)
        for sp_s, sp_e in ospans:
            target_bin["loss_mask_spans"].append([offset + sp_s, offset + sp_e])
        target_bin["valid_token_len"] = new_end

        new_rem = seq_len - new_end
        if new_rem > 0:
            if new_rem not in rem_buckets:
                bisect.insort(active_rems, new_rem)
            rem_buckets[new_rem].append(best_bin_idx)

    packed_rows: List[Dict[str, Any]] = []
    consistent_count = 0
    total_packed_tokens = 0

    for seq_idx, b in enumerate(bins):
        cu = b["cu_seqlens"]
        bounds = b["doc_boundaries"]
        ids = b["input_ids"]
        vlen = b["valid_token_len"]
        total_packed_tokens += vlen

        is_consistent = (
            cu[0] == 0
            and cu[-1] == vlen
            and vlen == len(ids)
            and vlen <= seq_len
            and len(cu) == len(bounds) + 1
            and all(cu[i] < cu[i + 1] for i in range(len(cu) - 1))
            and all(bounds[i] == [cu[i], cu[i + 1]] for i in range(len(bounds)))
            and all(ids[cu[i + 1] - 1] == eos_token_id for i in range(len(bounds)))
        )
        if is_consistent:
            consistent_count += 1

        packed_rows.append(
            {
                "seq_id": f"seq_{seq_idx:06d}",
                "seq_len_capacity": seq_len,
                "valid_token_len": vlen,
                "num_docs": len(bounds),
                "input_ids": ids,
                "cu_seqlens": cu,
                "doc_boundaries": bounds,
                "doc_ids": b["doc_ids"],
                "branches": b["branches"],
                "loss_mask_spans": b["loss_mask_spans"],
            }
        )

    num_bins = len(packed_rows)
    overall_utilization = (
        total_packed_tokens / (num_bins * seq_len) if num_bins > 0 else 0.0
    )
    if num_bins > 1:
        full_bins = sorted(packed_rows, key=lambda r: r["valid_token_len"], reverse=True)[:-1]
        full_bin_util = sum(r["valid_token_len"] for r in full_bins) / (len(full_bins) * seq_len)
    else:
        full_bin_util = overall_utilization

    total_masked_env_tokens = sum(
        (sp_e - sp_s) for row in packed_rows for sp_s, sp_e in row.get("loss_mask_spans", [])
    )
    effective_loss_tokens = max(0, total_packed_tokens - total_masked_env_tokens)

    stats = {
        "seq_len": seq_len,
        "num_packed_sequences": num_bins,
        "total_packed_tokens": total_packed_tokens,
        "env_obs_masked_tokens": total_masked_env_tokens,
        "effective_loss_tokens_excluding_env_obs": effective_loss_tokens,
        "overall_packing_utilization": round(overall_utilization, 4),
        "non_tail_packing_utilization": round(full_bin_util, 4),
        "cu_seqlens_consistent_sequences": consistent_count,
        "cu_seqlens_self_consistent_rate": round(consistent_count / num_bins, 4) if num_bins > 0 else 1.0,
    }
    return packed_rows, stats


def write_parquet_shards(
    packed_rows: Sequence[Dict[str, Any]],
    shards_dir: Union[str, Path],
    max_seqs_per_shard: int = 1024,
) -> List[Dict[str, Any]]:
    """Write packed sequences into Parquet shards using PyArrow."""
    out_dir = Path(shards_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_infos: List[Dict[str, Any]] = []

    for shard_idx, start in enumerate(range(0, len(packed_rows), max_seqs_per_shard)):
        chunk = list(packed_rows[start : start + max_seqs_per_shard])
        shard_path = out_dir / f"shard_{shard_idx:05d}.parquet"
        table = pa.Table.from_pylist(chunk)
        pq.write_table(table, shard_path, compression="zstd")
        shard_tokens = sum(r["valid_token_len"] for r in chunk)
        shard_infos.append(
            {
                "shard_id": f"shard_{shard_idx:05d}",
                "path": str(shard_path),
                "num_sequences": len(chunk),
                "total_tokens": shard_tokens,
                "size_bytes": shard_path.stat().st_size,
            }
        )
    return shard_infos


def verify_parquet_env_obs_loss_mask(
    shards_dir: Union[str, Path],
    tokenizer_path: Union[str, Path] = DEFAULT_TOKENIZER_PATH,
) -> Dict[str, Any]:
    """Hard Check 3: Reverse-decode `loss_mask == 0` spans from disk Parquet shards.

    Asserts 100% of masked spans hit environment output (`output` / `[OBS]` / `Observation:`)
    and 0% hit surrounding reasoning prose (`Reasoning:`, `Correction:`, `Final Answer:`, `Problem:`).
    """
    sdir = Path(shards_dir)
    parquet_files = sorted(sdir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet shards found in {sdir}")

    tok = Tokenizer.from_file(str(tokenizer_path))

    total_spans = 0
    exact_env_hits = 0
    prose_contamination_hits = 0
    bad_spans: List[Dict[str, Any]] = []
    sample_decoded: List[str] = []

    forbidden_prose_markers = ("Reasoning:", "Correction:", "Final Answer:", "Problem:", "\\boxed{")
    valid_env_markers = ("output", "[OBS]", "Observation:", "sympy_", "domain_checked_", "interval_simplified_", "eval_at_")

    for pf in parquet_files:
        table = pq.read_table(pf)
        for row in table.to_pylist():
            ids: List[int] = row["input_ids"]
            spans: List[List[int]] = row.get("loss_mask_spans") or []
            for sp_s, sp_e in spans:
                total_spans += 1
                if not (0 <= sp_s < sp_e <= len(ids)):
                    bad_spans.append({"seq_id": row["seq_id"], "span": [sp_s, sp_e], "reason": "out_of_bounds"})
                    continue
                decoded = tok.decode(ids[sp_s:sp_e], skip_special_tokens=False)
                if len(sample_decoded) < 3:
                    sample_decoded.append(decoded.strip())

                has_env_marker = any(m in decoded for m in valid_env_markers)
                has_prose_leak = any(m in decoded for m in forbidden_prose_markers)

                if has_env_marker and not has_prose_leak:
                    exact_env_hits += 1
                else:
                    if has_prose_leak:
                        prose_contamination_hits += 1
                    bad_spans.append(
                        {
                            "seq_id": row["seq_id"],
                            "span": [sp_s, sp_e],
                            "has_env_marker": has_env_marker,
                            "has_prose_leak": has_prose_leak,
                            "decoded_preview": decoded[:160],
                        }
                    )

    precision = exact_env_hits / total_spans if total_spans > 0 else 1.0
    passed = (total_spans > 0 and exact_env_hits == total_spans and prose_contamination_hits == 0)

    return {
        "total_loss_mask_spans_checked": total_spans,
        "exact_env_hits": exact_env_hits,
        "prose_contamination_hits": prose_contamination_hits,
        "precision": round(precision, 6),
        "zero_prose_damage": prose_contamination_hits == 0,
        "pass": passed,
        "sample_decoded_spans": sample_decoded,
        "bad_spans": bad_spans,
    }


def build_packed_corpus(
    records: Sequence[CorpusRecord],
    *,
    output_dir: Union[str, Path],
    total_token_budget: int = 250_000,
    replay_ratio: float = 0.30,
    enabled_branches: Optional[Sequence[str]] = None,
    custom_branch_ratios: Optional[Dict[str, float]] = None,
    seq_len: int = 4096,
    tokenizer_path: Union[str, Path] = DEFAULT_TOKENIZER_PATH,
    seed: int = 42,
    enforce_epoch_gate: bool = False,
) -> Dict[str, Any]:
    """Execute full Stage 5: Tokenize -> Budget Sample (with Hard Check 4) -> Best-Fit Pack -> Parquet & Manifest."""
    t_start = time.perf_counter()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tokenizer = Qwen3CpuTokenizer(tokenizer_path=tokenizer_path)
    token_ids_list, obs_spans_list, tok_elapsed = tokenizer.tokenize_records(records)

    if custom_branch_ratios is not None:
        branch_ratios = dict(custom_branch_ratios)
    else:
        branch_ratios = resolve_branch_ratios(
            replay_ratio=replay_ratio,
            enabled_branches=enabled_branches,
        )

    sampled_items, budget_report = sample_by_token_budget(
        records,
        token_ids_list,
        obs_spans_list,
        total_token_budget=total_token_budget,
        branch_ratios=branch_ratios,
        seed=seed,
        enforce_epoch_gate=enforce_epoch_gate,
    )

    packed_rows, pack_stats = pack_sequences_best_fit(
        sampled_items,
        seq_len=seq_len,
        eos_token_id=tokenizer.eos_token_id,
    )

    shards_dir = out_root / "shards"
    shard_infos = write_parquet_shards(packed_rows, shards_dir=shards_dir)
    total_elapsed = time.perf_counter() - t_start

    raw_pool_tokens = sum(r.token_len for r in records)
    packed_tokens = pack_stats["total_packed_tokens"]
    effective_tps = max(raw_pool_tokens, packed_tokens) / max(total_elapsed, 1e-6)

    manifest = {
        "manifest_version": "corpus_v1_manifest_1.1",
        "seq_len": seq_len,
        "eos_token_id": tokenizer.eos_token_id,
        "replay_ratio": replay_ratio,
        "effective_epochs_by_branch": budget_report["effective_epochs_by_branch"],
        "epoch_gate_all_pass": budget_report["epoch_gate_all_pass"],
        "branch_budget_report": budget_report,
        "packing_stats": pack_stats,
        "num_shards": len(shard_infos),
        "shards": shard_infos,
        "cpu_throughput": {
            "raw_pool_docs": len(records),
            "raw_pool_tokens": raw_pool_tokens,
            "tokenize_elapsed_sec": round(tok_elapsed, 4),
            "total_stage5_elapsed_sec": round(total_elapsed, 4),
            "tokens_per_sec": round(effective_tps, 1),
        },
    }

    manifest_path = out_root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest
