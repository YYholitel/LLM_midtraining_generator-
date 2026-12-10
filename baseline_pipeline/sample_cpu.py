"""Run a small real Qwen CPU development sample with the public state prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from .choice_eval import development, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--state-index", type=int, choices=(0, 1))
    parser.add_argument("--condition", choices=("unguided", "guided"))
    cfg = parser.parse_args()
    if cfg.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(min(6, torch.get_num_threads()))
    model_path = cfg.model.resolve(strict=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
        attn_implementation="sdpa",
    ).to("cpu").eval()
    cases, rubric = development()
    state_indices = (cfg.state_index,) if cfg.state_index is not None else (0, 1)
    modes = (cfg.condition,) if cfg.condition else ("unguided", "guided")
    jobs = [(cases[i], rubric[i], mode) for i in state_indices for mode in modes]
    with cfg.output.open("x", encoding="utf-8") as handle, torch.inference_mode():
        for case, label, condition in jobs:
            prompt = render(case, label["reference_operation"] if condition == "guided" else None)
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            start = perf_counter()
            generated = model.generate(**encoded, do_sample=False, max_new_tokens=cfg.max_new_tokens,
                                       pad_token_id=tokenizer.eos_token_id)
            continuation = generated[0, encoded.input_ids.shape[1]:]
            row = {
                "arm": "B0", "scope": "two-state CPU development probe",
                "state_id": case["state_id"], "condition": condition, "prompt": prompt,
                "raw_output": tokenizer.decode(continuation, skip_special_tokens=True),
                "generated_tokens": int(continuation.numel()),
                "hit_token_cap": int(continuation.numel()) == cfg.max_new_tokens,
                "wall_seconds": perf_counter() - start,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{case['state_id']} {condition}: {row['generated_tokens']} tokens", flush=True)


if __name__ == "__main__":
    main()
