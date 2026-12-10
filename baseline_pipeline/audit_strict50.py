"""Inspect the authenticated 50M input archive without unpacking or modifying it."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from corpus_v1.clean_and_dedup import detect_ngram_infinite_loop


MATH_ID = re.compile(r"(menv2_[ABC]_\d+_[a-f0-9]+)")
CODE = re.compile(r"```|\bsympy\b|\bTimeoutError\b", re.IGNORECASE)
NOISE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|(?mi:^\s*(?:Question|Answer|问题|回答)\s*[:：])")
ARMS = {"B2": "b2_native_50M", "Ours-Raw": "ours_raw_50M"}


def audit(archive, manifest, tokenizer, export_dir=None, replay_output=None):
    expected = json.loads(manifest.read_text(encoding="utf-8-sig"))
    tok = Tokenizer.from_file(str(tokenizer))
    seen_files, arms, shared, coverage = set(), {}, {}, {}
    with tarfile.open(archive, mode="r") as bundle:
        for arm, subdir in ARMS.items():
            counts = defaultdict(Counter)
            substrate = Counter()
            mothers = set()
            unique = set()
            coverage[arm] = mothers
            math_prompts = {}
            for member in bundle.getmembers():
                if not member.isfile() or not member.name.startswith(f"packed_shards/{subdir}/"):
                    continue
                if member.name in seen_files or not member.name.endswith(".parquet"):
                    raise ValueError(f"Unexpected archive member: {member.name}")
                data = bundle.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != expected[member.name]:
                    raise ValueError(f"SHA-256 mismatch for {member.name}")
                seen_files.add(member.name)
                for batch in pq.ParquetFile(pa.BufferReader(data)).iter_batches(batch_size=64):
                    for row in batch.to_pylist():
                        spans, ids, offsets = row["loss_mask_spans"], row["input_ids"], row["cu_seqlens"]
                        for index, (doc, branch) in enumerate(zip(row["doc_ids"], row["branches"], strict=True)):
                            start, end = offsets[index:index + 2]
                            tokens = ids[start:end]
                            label = counts[branch]
                            label.update(documents=1, packed_tokens=len(tokens))
                            label["env_mask_tokens"] += sum(max(0, min(end, b) - max(start, a)) for a, b in spans)
                            problem_id = MATH_ID.search(doc)
                            if problem_id is None:
                                if branch == "branch_replay":
                                    stratum = "replay"
                                elif "graph_pathfinding_" in doc:
                                    stratum = "graph_pathfinding"
                                elif "finite_automaton_execution_" in doc:
                                    stratum = "finite_automaton_execution"
                                else:
                                    raise ValueError(f"Unrecognized document origin: {doc}")
                                signature = hashlib.sha256(np.asarray(tokens, dtype="<u4").tobytes()).digest()
                                substrate[stratum, doc, branch, signature] += 1
                                if stratum == "replay" and arm == "B2" and replay_output is not None:
                                    replay_output.write(json.dumps({"document_id": doc, "text": tok.decode(tokens)},
                                                                  ensure_ascii=False) + "\n")
                                continue
                            mothers.add(problem_id[1])
                            label.update(math_documents=1, math_document_tokens=len(tokens))
                            text = tok.decode(tokens)
                            prompt, separator, response = text.partition("\n\nSolution:\n")
                            if not prompt.startswith("Problem:\n") or not separator:
                                label["unparsed_math_docs"] += 1
                                continue
                            math_prompts.setdefault((problem_id[1], prompt.removeprefix("Problem:\n")), None)
                            if CODE.search(response) or NOISE.search(response) or detect_ngram_infinite_loop(response):
                                continue
                            key = (problem_id[1], " ".join(response.split()))
                            if key in unique:
                                continue
                            unique.add(key)
                            answer_tokens = len(tok.encode(response, add_special_tokens=False).ids)
                            for limit in (640, 768):
                                if answer_tokens <= limit:
                                    label.update({f"clean_docs_le_{limit}": 1, f"clean_document_tokens_le_{limit}": len(tokens)})
            arms[arm] = {"by_branch": counts, "unique_math_problems": len(mothers),
                         "packed_tokens": sum(branch["packed_tokens"] for branch in counts.values())}
            shared[arm] = substrate
            if export_dir is not None:
                with (export_dir / f"{subdir}_math_prompts.jsonl").open("x", encoding="utf-8", newline="\n") as f:
                    for key, value in sorted(math_prompts):
                        f.write(json.dumps({"problem_id": key, "prompt": value}, ensure_ascii=False) + "\n")
        data = bundle.extractfile("ready.json").read()
        if hashlib.sha256(data).hexdigest() != expected["ready.json"] or seen_files != expected.keys() - {"ready.json"}:
            raise ValueError("Unexpected or incomplete strict50 checksum coverage")
    shared_differences = {}
    for stratum in ("replay", "graph_pathfinding", "finite_automaton_execution"):
        shared_differences[stratum] = sum(
            abs(shared["B2"][key] - shared["Ours-Raw"][key])
            for key in shared["B2"].keys() | shared["Ours-Raw"].keys() if key[0] == stratum
        )
    return {"verified_members": len(expected), "source_manifest": json.loads(data), "arms": arms,
            "shared_document_multiset_symmetric_difference": shared_differences,
            "math_problems_shared": len(coverage["B2"] & coverage["Ours-Raw"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--export-replay", type=Path, help="Export one copy of the shared B2 Replay for overlap audit")
    args = parser.parse_args()
    if args.export_dir is not None:
        args.export_dir.mkdir(parents=True, exist_ok=True)
    if args.export_replay is None:
        result = audit(args.archive, args.manifest, args.tokenizer, args.export_dir)
    else:
        with args.export_replay.open("x", encoding="utf-8", newline="\n") as replay:
            result = audit(args.archive, args.manifest, args.tokenizer, args.export_dir, replay)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
