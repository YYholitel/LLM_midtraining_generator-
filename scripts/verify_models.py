"""Verify downloaded Qwen3 models (files, config, tokenizer, and optional weight load)."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import (
    DEFAULT_CONFIG_PATH,
    get_model_entry,
    load_model,
    load_model_config,
    load_registry,
    load_tokenizer,
)


def verify_single_model(
    model_key: str,
    config_path: Path,
    load_weights: bool,
    device: str,
) -> None:
    entry = get_model_entry(model_key, config_path)
    local_path: Path = entry["local_path"]

    print(f"\n=== Verifying {model_key} ({local_path}) ===")
    if not local_path.exists():
        raise FileNotFoundError(f"Directory does not exist: {local_path}")

    safetensors = sorted(local_path.glob("*.safetensors"))
    total_gb = sum(f.stat().st_size for f in safetensors) / (1024**3)
    print(f"Weight shards : {len(safetensors)} safetensors ({total_gb:.2f} GB)")
    if not safetensors:
        raise FileNotFoundError(f"No .safetensors files found in {local_path}")

    cfg = load_model_config(model_key, config_path)
    print(
        f"Architecture  : {cfg.model_type} | layers={cfg.num_hidden_layers} | "
        f"hidden={cfg.hidden_size} | heads={cfg.num_attention_heads} "
        f"(kv={cfg.num_key_value_heads}) | vocab={cfg.vocab_size}"
    )

    tokenizer = load_tokenizer(model_key, config_path)
    sample_text = "Mid-training Qwen3 base models for domain adaptation."
    encoded = tokenizer(sample_text, return_tensors="pt")
    decoded = tokenizer.decode(encoded["input_ids"][0], skip_special_tokens=True)
    print(f"Tokenizer OK  : {encoded['input_ids'].shape[-1]} tokens | roundtrip='{decoded}'")

    if load_weights:
        device_map = None if device == "cpu" else device
        model = load_model(
            model_key,
            config_path=config_path,
            device_map=device_map,
            low_cpu_mem_usage=True,
        )
        n_params = sum(p.numel() for p in model.parameters())
        first_param = next(model.parameters())
        print(
            f"Weights OK    : {n_params / 1e9:.2f}B params | "
            f"dtype={first_param.dtype} | device={first_param.device}"
        )
        with torch.no_grad():
            inputs = {k: v.to(first_param.device) for k, v in encoded.items()}
            logits = model(**inputs).logits
            print(f"Forward OK    : logits shape={tuple(logits.shape)}")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify configured Qwen3 models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to models.yaml",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model keys to verify (defaults to all models in config).",
    )
    parser.add_argument(
        "--load-weights",
        action="store_true",
        help="Also load full model weights and run a forward pass.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device or device_map when --load-weights is set (e.g. cpu, auto, cuda:0).",
    )
    args = parser.parse_args()

    registry = load_registry(args.config)
    target_keys = args.models or list(registry.get("models", {}).keys())

    print(
        f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}"
    )
    for key in target_keys:
        verify_single_model(
            model_key=key,
            config_path=args.config,
            load_weights=args.load_weights,
            device=args.device,
        )
    print("\nAll requested models verified successfully.")


if __name__ == "__main__":
    main()
