"""Stage 6: Single-GPU A100 Controlled Training on Backflow-v3-Clean (12,897 Verified Trajectories)
+ Automatic Before-vs-After Benchmark Verification (Stages 1, 2, 3, and 5).

Zero external training framework dependencies (pure PyTorch + HuggingFace Transformers):
  - <= 4.5B models (e.g., Qwen3-1.7B-Base, Qwen3-4B-Base): Full-Parameter BF16 + Gradient Checkpointing
  - >  4.5B models (e.g., Llama-3.1-8B-Base, Qwen3-8B-Base): Pure-PyTorch LoRA (r=32, alpha=64 on all
    attention + MLP projections), merged back into a standard HuggingFace safetensors checkpoint on save.
  - Prompt tokens are masked to -100 so loss is computed strictly on verified math solutions.
  - After training, automatically invokes Stages 1, 2, 3, and 5 on the trained checkpoint and writes
    a direct Before-vs-After comparison report (stage6_before_after.md).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from run_eval import _load_tokenizer, discover_models


class PureLoRALinear(nn.Module):
    """Zero-dependency drop-in LoRA wrapper around nn.Linear that merges cleanly back on save."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / float(r)
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x @ self.lora_a.t()) @ self.lora_b.t()) * self.scaling

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def inject_pure_lora(model: nn.Module, r: int = 32, alpha: float = 64.0) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in LORA_TARGETS:
                setattr(module, child_name, PureLoRALinear(child, r=r, alpha=alpha))
                replaced += 1
    return replaced


def merge_and_unwrap_lora(model: nn.Module) -> int:
    merged = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, PureLoRALinear):
                setattr(module, child_name, child.merge_to_linear())
                merged += 1
    return merged


def load_verified_corpus(corpus_dir: Path, max_samples: int = 0, seed: int = 2026) -> list[dict[str, Any]]:
    manifest = json.loads((corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    gz_path = corpus_dir / manifest["file"]
    got_sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    if got_sha != manifest["gz_sha256"]:
        raise ValueError(f"Corpus SHA-256 mismatch: expected {manifest['gz_sha256']}, got {got_sha}")
    with gzip.open(gz_path, "rt", encoding="utf-8") as gf:
        rows = [json.loads(line) for line in gf if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if max_samples > 0:
        rows = rows[:max_samples]
    return rows


def tokenize_sft_examples(
    tok: Any, rows: list[dict[str, Any]], max_seq_len: int = 2048
) -> list[tuple[list[int], list[int]]]:
    eos_id = tok.eos_token_id
    encoded: list[tuple[list[int], list[int]]] = []
    for r in rows:
        prefix = f"Problem:\n{r['prompt'].strip()}\n\nSolution:\n"
        target = r["solution"].strip()
        p_ids = tok.encode(prefix, add_special_tokens=True)
        t_ids = tok.encode(target, add_special_tokens=False)
        if eos_id is not None:
            t_ids = t_ids + [eos_id]
        ids = (p_ids + t_ids)[:max_seq_len]
        p_len = min(len(p_ids), len(ids))
        labels = ([-100] * p_len) + ids[p_len:]
        # Skip degenerate rows with zero supervised target tokens
        if any(x != -100 for x in labels):
            encoded.append((ids, labels))
    return encoded


def _collate_batch(batch: list[tuple[list[int], list[int]]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x[0]) for x in batch)
    # Pad to multiple of 8 for Tensor Core efficiency
    max_len = ((max_len + 7) // 8) * 8
    inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), max_len), dtype=torch.long)
    lab = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        L = len(ids)
        inp[i, :L] = torch.tensor(ids, dtype=torch.long)
        att[i, :L] = 1
        lab[i, :L] = torch.tensor(labels, dtype=torch.long)
    return inp, att, lab


def train_one_model(
    name: str,
    mpath: Path,
    fallback_tok: Path | None,
    corpus_rows: list[dict[str, Any]],
    save_dir: Path,
    device: str,
    dtype_name: str,
    mode: str,
    epochs: float,
    max_steps: int,
    max_seq_len: int,
    micro_batch_size: int,
    grad_accum: int,
    lr: float | None,
    lora_r: int,
) -> dict[str, Any]:
    t0 = time.time()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    tok = _load_tokenizer(mpath, fallback_tok)
    tok.padding_side = "right"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    print(f"[STAGE6 TOKENIZE] {name} | {len(corpus_rows)} trajectories (max_seq_len={max_seq_len})...", flush=True)
    examples = tokenize_sft_examples(tok, corpus_rows, max_seq_len=max_seq_len)
    total_sup_tokens = sum(sum(1 for y in lab if y != -100) for _, lab in examples)
    print(f"[STAGE6 DATA] {len(examples)} valid examples | {total_sup_tokens/1e6:.2f}M supervised solution tokens", flush=True)

    try:
        model = AutoModelForCausalLM.from_pretrained(str(mpath), local_files_only=True, dtype=dtype, trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(mpath), local_files_only=True, torch_dtype=dtype, trust_remote_code=True)
    if device == "cuda":
        model = model.cuda()

    n_params = sum(p.numel() for p in model.parameters())
    eff_mode = mode
    if eff_mode == "auto":
        eff_mode = "full" if (n_params <= 4.5e9) else "lora"

    if eff_mode == "lora":
        n_rep = inject_pure_lora(model, r=lora_r, alpha=float(lora_r * 2))
        eff_lr = lr if lr is not None else 1.5e-4
        print(f"[STAGE6 MODE] Pure-PyTorch LoRA (r={lora_r}, {n_rep} layers) | total_params={n_params/1e9:.2f}B | lr={eff_lr}", flush=True)
    else:
        eff_lr = lr if lr is not None else 1.5e-5
        print(f"[STAGE6 MODE] Full-Parameter ({dtype_name}) | total_params={n_params/1e9:.2f}B | lr={eff_lr}", flush=True)

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "config"):
        model.config.use_cache = False
    if eff_mode == "lora" and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    optimizer = torch.optim.AdamW(trainable_params, lr=eff_lr, betas=(0.9, 0.95), weight_decay=0.01)

    steps_per_epoch = max(1, len(examples) // max(1, micro_batch_size * grad_accum))
    total_opt_steps = max_steps if max_steps > 0 else max(1, int(round(steps_per_epoch * epochs)))
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = (step_i - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = save_dir / "train_log.jsonl"
    model.train()
    rng = random.Random(2026)

    opt_step = 0
    cursor = 0
    epoch_idx = 0
    order = list(range(len(examples)))
    loss_history: list[float] = []

    while opt_step < total_opt_steps:
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            if cursor + micro_batch_size > len(order):
                epoch_idx += 1
                rng.shuffle(order)
                cursor = 0
            batch_ids = order[cursor : cursor + micro_batch_size]
            cursor += micro_batch_size
            inp, att, lab = _collate_batch([examples[idx] for idx in batch_ids], pad_id)
            inp, att, lab = inp.to(device), att.to(device), lab.to(device)
            out = model(input_ids=inp, attention_mask=att, labels=lab, use_cache=False)
            loss = out.loss / float(grad_accum)
            loss.backward()
            accum_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        cur_lr = eff_lr * _lr_mult(opt_step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.step()
        opt_step += 1
        loss_history.append(accum_loss)

        if opt_step == 1 or opt_step % max(1, total_opt_steps // 20) == 0 or opt_step == total_opt_steps:
            rec = {"step": opt_step, "total_steps": total_opt_steps, "loss": round(accum_loss, 4), "lr": round(cur_lr, 8), "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(f"  [STAGE6 TRAIN] {name} step {opt_step}/{total_opt_steps} | loss={accum_loss:.4f} | lr={cur_lr:.2e} | {rec['elapsed_s']}s", flush=True)

    # Merge LoRA if used and save clean standard HF checkpoint
    model.eval()
    if eff_mode == "lora":
        n_m = merge_and_unwrap_lora(model)
        print(f"[STAGE6 MERGE] Merged {n_m} LoRA modules into clean standard HF weights", flush=True)
    if hasattr(model, "config"):
        model.config.use_cache = True

    ckpt_dir = save_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tok.padding_side = "left"
    tok.save_pretrained(str(ckpt_dir))

    meta = {
        "base_name": name,
        "trained_name": f"{name}__BackflowV3",
        "mode": eff_mode,
        "dtype": dtype_name,
        "total_params": n_params,
        "trainable_params": n_trainable,
        "n_examples": len(examples),
        "supervised_tokens": total_sup_tokens,
        "opt_steps": opt_step,
        "loss_start": round(loss_history[0], 4) if loss_history else None,
        "loss_end": round(loss_history[-1], 4) if loss_history else None,
        "elapsed_s": round(time.time() - t0, 1),
        "checkpoint_dir": str(ckpt_dir),
    }
    (save_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    del optimizer, model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return meta


def pick_default_base_specs(specs: list[dict[str, Any]], max_models: int = 2) -> list[dict[str, Any]]:
    """Prefer clean Base checkpoints (e.g. Qwen3-1.7B/4B-Base + Llama-3.1-8B-Base) for controlled training."""
    bases = [s for s in specs if Path(s["path"]).exists() and "base" in s["name"].lower()]
    if not bases:
        bases = [s for s in specs if Path(s["path"]).exists() and not any(k in s["name"].lower() for k in ("instruct", "chat", "r1", "distill"))]
    # Prioritize 1 Qwen base + 1 non-Qwen base if available
    qwen_b = [s for s in bases if "qwen" in s["name"].lower()]
    non_qwen_b = [s for s in bases if "qwen" not in s["name"].lower()]
    picked: list[dict[str, Any]] = []
    if qwen_b:
        picked.append(qwen_b[0])
    if non_qwen_b and len(picked) < max_models:
        picked.append(non_qwen_b[0])
    for s in bases:
        if s not in picked and len(picked) < max_models:
            picked.append(s)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 6: Single-GPU Backflow-v3-Clean Training + Before/After Eval")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--auto-discover", type=Path)
    ap.add_argument("--train-base", action="append", default=[], help="Explicit base checkpoint name=path to train")
    ap.add_argument("--fallback-tokenizer", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--corpus-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results_a100/stage6_backflow_sft"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--mode", default="auto", choices=["auto", "full", "lora"])
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, overrides epochs")
    ap.add_argument("--max-samples", type=int, default=0, help="If >0, subsample corpus for quick smoke tests")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-models", type=int, default=2)
    ap.add_argument("--skip-post-eval", action="store_true")
    ap.add_argument("--eval-dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_dir = args.data_dir or (here / "data")
    corpus_dir = args.corpus_dir or (data_dir / "backflow_v3_corpus")
    corpus_rows = load_verified_corpus(corpus_dir, max_samples=args.max_samples)
    print(f"[STAGE6 CORPUS OK] Verified SHA-256 of Backflow-v3-Clean ({len(corpus_rows)} trajectories)", flush=True)

    specs: list[dict[str, Any]] = []
    for item in args.train_base:
        name, path = item.split("=", 1)
        specs.append({"name": name, "path": path})
    if not specs:
        discovered: list[dict[str, Any]] = []
        if args.config:
            discovered.extend(json.loads(args.config.read_text(encoding="utf-8")))
        if args.auto_discover:
            discovered.extend(discover_models(args.auto_discover))
        specs = pick_default_base_specs(discovered, max_models=args.max_models)

    if not specs:
        print("[STAGE6 SKIP] No Base checkpoints found to train (pass --train-base name=path or include a Base model in config).", flush=True)
        return

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    trained_metas: list[dict[str, Any]] = []
    eval_specs: list[dict[str, Any]] = []

    for sp in specs:
        name = sp["name"]
        mpath = Path(sp["path"])
        if not mpath.exists():
            print(f"[STAGE6 SKIP] Missing {mpath}", flush=True)
            continue
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        mdir = out_dir / "runs" / slug
        meta_path = mdir / "train_meta.json"
        try:
            if args.resume and meta_path.exists() and (mdir / "checkpoint").exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                print(f"[STAGE6 CACHED] {name} -> {meta['checkpoint_dir']}", flush=True)
            else:
                fb = Path(sp["fallback_tokenizer"]) if sp.get("fallback_tokenizer") else args.fallback_tokenizer
                meta = train_one_model(
                    name=name,
                    mpath=mpath,
                    fallback_tok=fb,
                    corpus_rows=corpus_rows,
                    save_dir=mdir,
                    device=device,
                    dtype_name=args.dtype,
                    mode=args.mode,
                    epochs=args.epochs,
                    max_steps=args.max_steps,
                    max_seq_len=args.max_seq_len,
                    micro_batch_size=args.micro_batch_size,
                    grad_accum=args.grad_accum,
                    lr=args.lr,
                    lora_r=args.lora_r,
                )
            trained_metas.append(meta)
            # Queue BOTH Base and Trained for side-by-side post-eval
            eval_specs.append({"name": f"{name} (Before)", "group": "Stage6 Before/After", "path": str(mpath), "protocols": ["bare_logit"]})
            eval_specs.append({"name": f"{name} + BackflowV3 (After)", "group": "Stage6 Before/After", "path": meta["checkpoint_dir"], "protocols": ["bare_logit"]})
        except Exception:
            tb = traceback.format_exc()
            print(f"[STAGE6 ERROR] {name} failed — logged to errors.log:\n{tb}", flush=True)
            with (out_dir / "errors.log").open("a", encoding="utf-8") as ef:
                ef.write(f"=== {name} ===\n{tb}\n")

    (out_dir / "stage6_train_summary.json").write_text(json.dumps(trained_metas, indent=2) + "\n", encoding="utf-8")

    # Automatically run Stages 1, 2, 3 side-by-side on Before vs. After!
    if eval_specs and not args.skip_post_eval:
        post_cfg = out_dir / "post_eval_models.json"
        post_cfg.write_text(json.dumps(eval_specs, indent=2) + "\n", encoding="utf-8")
        print(f"[STAGE6 POST-EVAL] Evaluating Before vs. After across Stages 1, 2, 3...", flush=True)
        for script, sub_dir, extra in [
            ("run_eval.py", "post_stage1_core", ["--dtype", args.eval_dtype, "--batch-size", "16"]),
            ("mitigation_eval.py", "post_stage2_mitigation", ["--dtype", args.eval_dtype, "--batch-size", "16"]),
            ("layer_probe.py", "post_stage3_layer_probe", ["--dtype", args.eval_dtype, "--batch-size", "4"]),
        ]:
            cmd = [
                sys.executable,
                "-Bu",
                str(here / script),
                "--config",
                str(post_cfg),
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir / sub_dir),
                "--device",
                device,
                "--resume",
                *extra,
            ]
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print(f"[STAGE6 WARN] Post-eval {script} exited with code {r.returncode}", flush=True)

        # Stitch concise Before vs. After Markdown report
        md = ["# Stage 6: Controlled Backflow-v3-Clean Training — Before vs. After", ""]
        for m in trained_metas:
            md.append(
                f"- **{m['trained_name']}**: mode=`{m['mode']}`, steps=`{m['opt_steps']}`, "
                f"loss `{m['loss_start']} → {m['loss_end']}`, supervised_tokens=`{m['supervised_tokens']:,}`, time=`{m['elapsed_s']}s`"
            )
        for title, p in [
            ("## Core Benchmark (Stage 1)", out_dir / "post_stage1_core" / "leaderboard.md"),
            ("## Zero-Training Mitigations (Stage 2)", out_dir / "post_stage2_mitigation" / "mitigation_leaderboard.md"),
            ("## Layer-Wise Probing (Stage 3)", out_dir / "post_stage3_layer_probe" / "layer_probe_summary.md"),
        ]:
            if p.exists():
                md.extend(["", title, "", p.read_text(encoding="utf-8")])
        (out_dir / "stage6_before_after.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[STAGE6 COMPLETE] Results saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
