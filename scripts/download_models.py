"""Download configured Qwen3 models from ModelScope or HuggingFace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import DEFAULT_CONFIG_PATH, get_model_entry, load_registry


def download_from_modelscope(repo_id: str, local_dir: Path) -> Path:
    from modelscope.hub.snapshot_download import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = snapshot_download(
        model_id=repo_id,
        local_dir=str(local_dir),
    )
    return Path(downloaded_path)


def download_from_huggingface(repo_id: str, local_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
    )
    return Path(downloaded_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download configured Qwen3 models.")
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
        help="Model keys to download (defaults to all models in config).",
    )
    parser.add_argument(
        "--source",
        choices=["modelscope", "huggingface"],
        default=None,
        help="Override download source (defaults to config default_source).",
    )
    args = parser.parse_args()

    registry = load_registry(args.config)
    source = args.source or registry.get("default_source", "modelscope")
    target_keys = args.models or list(registry.get("models", {}).keys())

    for key in target_keys:
        entry = get_model_entry(key, args.config)
        local_path: Path = entry["local_path"]
        repo_id = (
            entry["modelscope_id"]
            if source == "modelscope"
            else entry["huggingface_id"]
        )
        print(f"\n[download] {key} ({repo_id}) -> {local_path} via {source}")
        if source == "modelscope":
            out = download_from_modelscope(repo_id, local_path)
        else:
            out = download_from_huggingface(repo_id, local_path)
        print(f"[done] {key} saved to {out}")


if __name__ == "__main__":
    main()
