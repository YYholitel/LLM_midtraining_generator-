"""Compute exact Qwen3-1.7B-Base conditional NLL, Perplexity, and Token Policy Entropy
over a stratified sample of backflow trajectories (`scripts/score_backflow_nll_entropy.py`).

Designed to run on a single GPU (e.g. `CUDA_VISIBLE_DEVICES=6` on `lihy` RTX 3090) or CPU.
For each trajectory `(prompt, solution)`, computes over solution tokens ONLY:
  - `ref_mean_nll`: mean token negative log-likelihood (nats)
  - `ref_perplexity`: exp(ref_mean_nll)
  - `ref_mean_entropy`: mean token Shannon entropy H_t = -sum p log p (nats)
  - `ref_p90_entropy`: 90th-percentile token entropy (tail exploration spikes)
  - `ref_high_entropy_frac`: fraction of solution tokens with H_t > 1.0 nat (bifurcation points)
  - `ref_low_nll_frac`: fraction of solution tokens with NLL < 0.1 nat (memorized/boilerplate tokens)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def score_file(
    input_jsonl: Path,
    output_jsonl: Path,
    model_dir: Path,
    *,
    max_seq_len: int = 2048,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=dtype, attn_implementation="sdpa" if device.type == "cuda" else "eager"
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=dtype, attn_implementation="sdpa" if device.type == "cuda" else "eager"
        ).to(device)
    model.eval()

    rows = [json.loads(ln) for ln in input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scored_rows: List[Dict[str, Any]] = []
    total_sol_tokens_scored = 0

    with torch.inference_mode():
        for idx, row in enumerate(rows):
            prompt_txt = f"Problem:\n{row['prompt'].strip()}\n\nSolution:\n"
            sol_txt = row["solution"].strip()
            p_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
            s_ids = tokenizer.encode(sol_txt, add_special_tokens=False)

            if len(p_ids) >= max_seq_len - 16:
                p_ids = p_ids[: max_seq_len // 2]
            max_sol = max(1, max_seq_len - len(p_ids))
            s_ids_trunc = s_ids[:max_sol]
            full_ids = p_ids + s_ids_trunc
            p_len = len(p_ids)

            if len(s_ids_trunc) < 2:
                scored_rows.append({**row, "nll_metrics": None})
                continue

            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits[0]  # [T, V]
            # Shifted positions predicting solution tokens: logits[p_len-1 : T-1] -> targets[p_len : T]
            sol_logits = logits[p_len - 1 : len(full_ids) - 1, :].float()
            sol_targets = inp[0, p_len : len(full_ids)]

            log_probs = F.log_softmax(sol_logits, dim=-1)
            tok_nll = -log_probs.gather(dim=-1, index=sol_targets.unsqueeze(-1)).squeeze(-1)
            probs = log_probs.exp()
            tok_ent = -(probs * log_probs).sum(dim=-1)

            nll_np = tok_nll.cpu().numpy()
            ent_np = tok_ent.cpu().numpy()
            mean_nll = float(np.mean(nll_np))
            total_sol_tokens_scored += len(nll_np)

            nll_metrics = {
                "scored_sol_tokens": int(len(nll_np)),
                "ref_mean_nll": round(mean_nll, 5),
                "ref_perplexity": round(math.exp(min(mean_nll, 20.0)), 4),
                "ref_mean_entropy": round(float(np.mean(ent_np)), 5),
                "ref_p90_entropy": round(float(np.percentile(ent_np, 90)), 5),
                "ref_high_entropy_frac": round(float(np.mean(ent_np > 1.0)), 5),
                "ref_low_nll_frac": round(float(np.mean(nll_np < 0.1)), 5),
            }
            scored_rows.append(
                {
                    "doc_id": row["doc_id"],
                    "pool": row["pool"],
                    "source": row["source"],
                    "sub_source": row["sub_source"],
                    "nll_metrics": nll_metrics,
                }
            )
            if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
                print(
                    f"[NLL/Entropy] {idx + 1}/{len(rows)} scored | elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for r in scored_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "scored_rows": len(scored_rows),
        "total_sol_tokens_scored": total_sol_tokens_scored,
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    args = parser.parse_args()
    res = score_file(args.input_jsonl, args.output_jsonl, args.model_dir, max_seq_len=args.max_seq_len)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
