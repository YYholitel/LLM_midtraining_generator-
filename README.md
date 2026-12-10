# Mid-training Project (Qwen3-1.7B-Base & Qwen3-4B-Base)

## Directory Structure

```text
Midtraining(current)/
├── configs/
│   └── models.yaml          # Model registry (ModelScope/HF IDs, local paths, dtype, attn)
├── models/                  # Downloaded model weights (Qwen3-1.7B-Base, Qwen3-4B-Base)
├── scripts/
│   ├── download_models.py   # Download models via ModelScope or HuggingFace
│   └── verify_models.py     # Verify weight shards, config, tokenizer, and forward pass
└── src/
    └── model_loader.py      # Reusable loader helpers for training/evaluation scripts
```

## Quick Start

### 1. Download Models (ModelScope)

```bash
python scripts/download_models.py
# Or download a single model:
python scripts/download_models.py --models qwen3-1.7b-base
```

### 2. Verify Models

```bash
# Fast check (shards, config, tokenizer):
python scripts/verify_models.py

# Full weight load + forward pass on CPU:
python scripts/verify_models.py --load-weights --device cpu
```

### 3. Load in Training Scripts

```python
from src.model_loader import load_model, load_tokenizer

tokenizer = load_tokenizer("qwen3-1.7b-base")
model = load_model("qwen3-1.7b-base", device_map="auto")
```
