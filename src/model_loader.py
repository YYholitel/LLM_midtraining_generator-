"""Reusable model and tokenizer loader for Qwen3 mid-training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "models.yaml"

DTYPE_MAP: dict[str, torch.dtype | str] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "auto": "auto",
}


def load_registry(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML model registry."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_model_entry(
    model_key: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Return a single model entry with resolved absolute local_dir."""
    registry = load_registry(config_path)
    models = registry.get("models", {})
    if model_key not in models:
        available = ", ".join(models.keys())
        raise KeyError(f"Unknown model key '{model_key}'. Available: {available}")

    entry = dict(models[model_key])
    local_dir = Path(entry["local_dir"])
    if not local_dir.is_absolute():
        local_dir = PROJECT_ROOT / local_dir
    entry["local_path"] = local_dir
    return entry


def resolve_dtype(dtype_name: str | torch.dtype | None) -> torch.dtype | str:
    if isinstance(dtype_name, torch.dtype):
        return dtype_name
    if dtype_name is None:
        return "auto"
    key = dtype_name.lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unsupported torch_dtype '{dtype_name}'.")
    return DTYPE_MAP[key]


def load_tokenizer(
    model_key: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    **kwargs: Any,
):
    """Load AutoTokenizer from the configured local model directory."""
    entry = get_model_entry(model_key, config_path)
    local_path = entry["local_path"]
    if not local_path.exists():
        raise FileNotFoundError(
            f"Model directory not found: {local_path}. "
            f"Run scripts/download_models.py --models {model_key} first."
        )
    return AutoTokenizer.from_pretrained(
        str(local_path),
        trust_remote_code=entry.get("trust_remote_code", False),
        **kwargs,
    )


def load_model_config(
    model_key: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    **kwargs: Any,
):
    """Load AutoConfig from the configured local model directory."""
    entry = get_model_entry(model_key, config_path)
    local_path = entry["local_path"]
    return AutoConfig.from_pretrained(
        str(local_path),
        trust_remote_code=entry.get("trust_remote_code", False),
        **kwargs,
    )


def load_model(
    model_key: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    device_map: str | dict[str, Any] | None = "auto",
    torch_dtype: str | torch.dtype | None = None,
    attn_implementation: str | None = None,
    **kwargs: Any,
):
    """Load AutoModelForCausalLM from the configured local model directory."""
    entry = get_model_entry(model_key, config_path)
    local_path = entry["local_path"]
    if not local_path.exists():
        raise FileNotFoundError(
            f"Model directory not found: {local_path}. "
            f"Run scripts/download_models.py --models {model_key} first."
        )

    dtype = resolve_dtype(torch_dtype or entry.get("torch_dtype", "bfloat16"))
    attn_impl = attn_implementation or entry.get("attn_implementation", "sdpa")

    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "attn_implementation": attn_impl,
        "trust_remote_code": entry.get("trust_remote_code", False),
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    load_kwargs.update(kwargs)

    return AutoModelForCausalLM.from_pretrained(str(local_path), **load_kwargs)
