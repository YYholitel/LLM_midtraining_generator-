"""Step 3D.1: Streaming Open-Source General Replay Ingester (`corpus_v1/ingest_replay.py`).

Streams `FineWeb-Edu` / `Dolmino` from HuggingFace/Mirror (`HF_ENDPOINT` configurable)
or local Parquet/JSONL directories, counts exact Qwen3 tokens in real time, and writes
standardized `CorpusRecord` shards to `$MIDTRAIN_DATA_ROOT/raw_pools/branch_replay/`.

Supports `--mock` pure-CPU dry-run mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import pyarrow.parquet as pq

from .pack_shards import DEFAULT_TOKENIZER_PATH, Qwen3CpuTokenizer
from .schema import CorpusRecord, compute_normalized_sha256, write_corpus_jsonl

CORPUS_ROOT = Path(__file__).resolve().parent
DEFAULT_MOCK_DATA_ROOT = CORPUS_ROOT / "outputs" / "mock_data_root"


def resolve_data_root(cli_data_root: Optional[Union[str, Path]] = None) -> Path:
    """Resolve `$MIDTRAIN_DATA_ROOT` with fallback to local `mock_data_root`."""
    if cli_data_root is not None:
        return Path(cli_data_root).resolve()
    env_val = os.environ.get("MIDTRAIN_DATA_ROOT", "").strip()
    if env_val:
        return Path(env_val).resolve()
    return DEFAULT_MOCK_DATA_ROOT.resolve()


def _iter_local_files(local_dir: Path) -> Iterator[Tuple[str, str, str]]:
    """Yield `(doc_id, source, text)` from local `.jsonl` or `.parquet` files."""
    files = sorted(
        p for p in local_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jsonl", ".parquet"}
    )
    if not files:
        raise FileNotFoundError(f"No .jsonl or .parquet files found under {local_dir}")

    for fpath in files:
        src_tag = fpath.stem
        if fpath.suffix.lower() == ".jsonl":
            with fpath.open("r", encoding="utf-8") as f:
                for idx, raw in enumerate(f):
                    line = raw.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    txt = str(row.get("text") or row.get("content") or "").strip()
                    if txt:
                        did = str(row.get("id") or row.get("doc_id") or f"{src_tag}_{idx:07d}")
                        yield did, str(row.get("source") or src_tag), txt
        else:
            pf = pq.ParquetFile(fpath)
            row_counter = 0
            for batch in pf.iter_batches(batch_size=512):
                rows = batch.to_pylist()
                for row in rows:
                    row_counter += 1
                    txt = str(row.get("text") or row.get("content") or "").strip()
                    if txt:
                        did = str(row.get("id") or row.get("doc_id") or f"{src_tag}_{row_counter:07d}")
                        yield did, str(row.get("source") or src_tag), txt


def _iter_hf_streaming(
    hf_dataset: str,
    hf_subset: Optional[str],
    split: str = "train",
    hf_endpoint: Optional[str] = None,
) -> Iterator[Tuple[str, str, str]]:
    """Stream documents from HuggingFace / HF Mirror without downloading full dataset to disk."""
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` package is required for remote streaming; "
            "use --local_dir for pre-downloaded Parquet/JSONL or --mock for CPU dryrun."
        ) from exc

    ds = load_dataset(hf_dataset, name=hf_subset, split=split, streaming=True)
    src_label = f"{hf_dataset}:{hf_subset}" if hf_subset else hf_dataset
    for idx, row in enumerate(ds):
        txt = str(row.get("text") or row.get("content") or "").strip()
        if txt:
            did = str(row.get("id") or f"hf_replay_{idx:08d}")
            yield did, src_label, txt


def _iter_mock_replay(seed: int = 2026) -> Iterator[Tuple[str, str, str]]:
    """Generate diverse, unique pure-CPU general replay documents (FineWeb-Edu & Dolmino mock)."""
    domains = [
        (
            "fineweb_edu_algorithms",
            "Amortized Analysis and Graph Theory",
            "Fibonacci heap potential functions, Tarjan strongly connected components, and minimum-cut Dinic blocking flows",
        ),
        (
            "fineweb_edu_physics",
            "Hamiltonian Mechanics and Symplectic Integrators",
            "Liouville phase-space volume conservation, Poisson bracket invariants, and leapfrog Verlet step stability bounds",
        ),
        (
            "dolmino_systems",
            "Distributed Consensus and MVCC Storage Engines",
            "Raft quorum log replication, Serializable Snapshot Isolation write-skew prevention, and LSM-tree compaction write amplification",
        ),
        (
            "dolmino_formal_logic",
            "Constructive Type Theory and Automated Theorem Proving",
            "Curry-Howard isomorphism, sequent calculus cut-elimination, and DPLL(T) congruence closure decision procedures",
        ),
        (
            "fineweb_edu_numerical",
            "Krylov Subspace Methods and Spectral Preconditioning",
            "Conjugate gradient convergence under condition number kappa, GMRES Arnoldi orthogonalization, and Chebyshev polynomial bounds",
        ),
        (
            "dolmino_compilers",
            "Static Single Assignment and Register Allocation",
            "Dominator tree frontier phi-node placement, Chaitin-Briggs graph coloring interference, and polyhedral loop tiling transformations",
        ),
    ]
    idx = 0
    while True:
        src, title, concepts = domains[idx % len(domains)]
        p1 = 101 + idx * 13
        p2 = 47 + idx * 7
        p3 = (p1 * p2 + seed) % 9973
        text = (
            f"# {title} — Technical Reference Module #{idx + 1}\n\n"
            f"In this educational monograph covering {concepts}, we examine a parameterized system "
            f"with state dimension N={p1}, coupling coefficient gamma={p2}, and invariant modulus M={p3}.\n\n"
            f"## 1. Theoretical Formulation\n"
            f"Let the operator T_{idx} act on a finite-dimensional normed vector space V of dimension {p1}. "
            f"When the spectral radius rho(T_{idx}) satisfies rho <= {p2}/({p1} + {p2}), the Neumann series "
            f"converges monotonically with residual bound epsilon_{idx} = {p3} * 10^(-6).\n\n"
            f"## 2. Algorithmic Verification & Complexity\n"
            f"By partitioning the workload across {max(2, idx % 16 + 2)} independent execution lanes, "
            f"the total arithmetic cost is reduced from O(N^3) = {p1**3} operations to "
            f"O(N * log(N) * gamma) = {p1 * p2} operations while maintaining bit-exact reproducibility "
            f"under IEEE-754 double precision.\n"
        )
        yield f"mock_replay_{idx:07d}", src, text
        idx += 1


def ingest_replay_stream(
    *,
    data_root: Optional[Union[str, Path]] = None,
    target_tokens: int = 600_000_000,
    local_dir: Optional[Union[str, Path]] = None,
    hf_dataset: str = "HuggingFaceFW/fineweb-edu",
    hf_subset: Optional[str] = "sample-10BT",
    hf_endpoint: Optional[str] = None,
    tokenizer_path: Union[str, Path] = DEFAULT_TOKENIZER_PATH,
    docs_per_shard: int = 5000,
    batch_size: int = 128,
    mock: bool = False,
) -> Dict[str, Any]:
    """Stream general replay documents, count exact Qwen3 tokens, and save raw pool shards."""
    t0 = time.perf_counter()
    resolved_root = resolve_data_root(data_root)
    out_dir = resolved_root / "raw_pools" / "branch_replay"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Qwen3CpuTokenizer(tokenizer_path=tokenizer_path)

    if mock:
        doc_stream = _iter_mock_replay()
        mode_used = "mock_cpu"
    elif local_dir is not None:
        doc_stream = _iter_local_files(Path(local_dir))
        mode_used = f"local_dir:{local_dir}"
    else:
        doc_stream = _iter_hf_streaming(
            hf_dataset=hf_dataset,
            hf_subset=hf_subset,
            hf_endpoint=hf_endpoint,
        )
        mode_used = f"hf_stream:{hf_dataset}"

    accum_tokens = 0
    total_docs = 0
    shard_idx = 0
    current_shard_recs: List[CorpusRecord] = []
    shard_files: List[Dict[str, Any]] = []
    batch_buf: List[Tuple[str, str, str]] = []
    seen_sha: set[str] = set()

    def _flush_batch(buf: List[Tuple[str, str, str]]) -> None:
        nonlocal accum_tokens, total_docs, shard_idx, current_shard_recs
        if not buf:
            return
        texts = [item[2] for item in buf]
        encs = tokenizer.tokenizer.encode_batch(texts, add_special_tokens=False)
        for (did, src, txt), enc in zip(buf, encs):
            if accum_tokens >= target_tokens:
                break
            sha = compute_normalized_sha256(txt)
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            tlen = len(enc.ids) + 1  # +1 for EOS
            thash = hashlib.sha256(f"replay_thash_{did}_{sha[:12]}".encode("utf-8")).hexdigest()[:16]
            rec = CorpusRecord(
                doc_id=did,
                source=src,
                domain=f"replay_{src}",
                branch="branch_replay",
                difficulty=0.4,
                template_hash=thash,
                sha256=sha,
                token_len=tlen,
                text=txt,
            )
            current_shard_recs.append(rec)
            accum_tokens += tlen
            total_docs += 1

            if len(current_shard_recs) >= docs_per_shard:
                spath = out_dir / f"replay_part_{shard_idx:05d}.jsonl"
                write_corpus_jsonl(current_shard_recs, spath)
                shard_files.append(
                    {
                        "shard_id": f"replay_part_{shard_idx:05d}",
                        "path": str(spath),
                        "num_docs": len(current_shard_recs),
                        "tokens": sum(r.token_len for r in current_shard_recs),
                    }
                )
                shard_idx += 1
                current_shard_recs = []

    for item in doc_stream:
        batch_buf.append(item)
        if len(batch_buf) >= batch_size:
            _flush_batch(batch_buf)
            batch_buf = []
            if accum_tokens >= target_tokens:
                break

    if batch_buf and accum_tokens < target_tokens:
        _flush_batch(batch_buf)

    if current_shard_recs:
        spath = out_dir / f"replay_part_{shard_idx:05d}.jsonl"
        write_corpus_jsonl(current_shard_recs, spath)
        shard_files.append(
            {
                "shard_id": f"replay_part_{shard_idx:05d}",
                "path": str(spath),
                "num_docs": len(current_shard_recs),
                "tokens": sum(r.token_len for r in current_shard_recs),
            }
        )

    elapsed = time.perf_counter() - t0
    manifest = {
        "stage": "ingest_replay",
        "mode": mode_used,
        "data_root": str(resolved_root),
        "output_dir": str(out_dir),
        "target_tokens": target_tokens,
        "actual_tokens": accum_tokens,
        "total_docs": total_docs,
        "num_shards": len(shard_files),
        "shards": shard_files,
        "elapsed_sec": round(elapsed, 3),
        "tokens_per_sec": round(accum_tokens / max(elapsed, 1e-6), 1),
    }
    manifest_path = out_dir / "replay_ingest_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stream FineWeb-Edu / Dolmino into branch_replay.")
    parser.add_argument("--data_root", type=Path, default=None, help="Override $MIDTRAIN_DATA_ROOT")
    parser.add_argument("--target_tokens", type=int, default=600_000_000, help="Target Replay token budget")
    parser.add_argument("--local_dir", type=Path, default=None, help="Local directory of Parquet/JSONL")
    parser.add_argument("--hf_dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--hf_subset", type=str, default="sample-10BT")
    parser.add_argument("--hf_endpoint", type=str, default=None, help="Optional HF_ENDPOINT mirror URL")
    parser.add_argument("--docs_per_shard", type=int, default=5000)
    parser.add_argument("--mock", action="store_true", help="Pure-CPU mock dry-run mode")
    args = parser.parse_args(argv)

    manifest = ingest_replay_stream(
        data_root=args.data_root,
        target_tokens=args.target_tokens,
        local_dir=args.local_dir,
        hf_dataset=args.hf_dataset,
        hf_subset=args.hf_subset,
        hf_endpoint=args.hf_endpoint,
        docs_per_shard=args.docs_per_shard,
        mock=args.mock,
    )
    print(
        f"[IngestReplay] mode={manifest['mode']} | docs={manifest['total_docs']} | "
        f"tokens={manifest['actual_tokens']:,}/{manifest['target_tokens']:,} | "
        f"out={manifest['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
