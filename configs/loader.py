"""Lightweight loader for frozen experiment configuration (`configs/exp_config_v1.yaml`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "exp_config_v1.yaml"
CUE_CANDIDATES = ("Alright,", "Let's", "Wait,", "First,")
STRUCTURED_CUE = "Step 1 (Check domain constraints / substitution setup):"

REQUIRED_TOP_KEYS = (
    "config_version",
    "models",
    "verifier",
    "inference",
    "eval_suites",
    "dedup",
    "audit",
)


def load_exp_config(path: Optional[Union[str, Path]] = None, *, require_frozen_cue: bool = False) -> Dict[str, Any]:
    """Load and validate the frozen experiment YAML config."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(data).__name__}")

    missing = [k for k in REQUIRED_TOP_KEYS if k not in data]
    if missing:
        raise ValueError(f"Missing required keys in {cfg_path}: {missing}")

    if data.get("compute", {}).get("max_gpus") != 4 or "reward_mapping" in data:
        raise ValueError(f"Expected compute.max_gpus=4 and binary admission in {cfg_path}")
    if "prefix_cue_frozen" in data or require_frozen_cue:
        cue = data.get("prefix_cue_frozen")
        if (not isinstance(cue, dict) or cue.get("frozen") is not True
            or cue.get("auto_best_cue") not in CUE_CANDIDATES
            or cue.get("structured_cue") != STRUCTURED_CUE):
            raise ValueError(f"Invalid or absent frozen cue in {cfg_path}")

    return data


def get_model_path(cfg: Dict[str, Any], role: str = "pilot_base", project_root: Optional[Path] = None) -> Path:
    """Resolve local model directory for `pilot_base` or `scaling_base`."""
    models_cfg = cfg["models"]
    if role not in models_cfg:
        raise KeyError(f"Unknown model role={role!r}; available: {list(models_cfg)}")
    root = project_root if project_root is not None else DEFAULT_CONFIG_PATH.parent.parent
    return root / models_cfg.get("local_root", "models") / models_cfg[role]


if __name__ == "__main__":
    cfg = load_exp_config()
    print(f"Loaded {cfg['config_version']} | verifier={cfg['verifier']['version']} | "
          f"pilot={cfg['models']['pilot_base']} | scaling={cfg['models']['scaling_base']}")
    if "prefix_cue_frozen" in cfg:
        print(f"Frozen cue: {cfg['prefix_cue_frozen']['auto_best_cue']!r}")
