"""Text-only keep/prune interface for the frozen-backbone classification head."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock


NODES = (256, 512)
SLOTS = ("full", *NODES)
MATH_THRESHOLD = 0.264474
DEFAULT_MAX_TOKENS = 640
DOMAIN_MAX_TOKENS = {"graph_pathfinding": 640, "finite_automaton_execution": 512}
MIN_LOOP_TOKENS = 16
MIN_LOOP_REPEATS = 4
MAX_LOOP_NGRAM = 64
ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent / "models" / "Qwen3-1.7B-Base"
DEFAULT_HEAD = ROOT / "outputs" / "pruning_head_v1.npz"
MULTIDOMAIN_HEAD = DEFAULT_HEAD.parent / "ablation_multidomain_probe" / "pruning_head_v1_multidomain.npz"


@lru_cache(maxsize=4)
def _cpu_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def _repeated_ngram(ids, tokenizer):
    for width in range(1, min(MAX_LOOP_NGRAM, len(ids) // MIN_LOOP_REPEATS) + 1):
        floor = max(MIN_LOOP_TOKENS, width * MIN_LOOP_REPEATS)
        matched = 0
        for i in range(width, len(ids)):
            matched = matched + 1 if ids[i] == ids[i - width] else 0
            if matched + width == floor:
                motif = tokenizer.decode(ids[i - width + 1:i + 1], skip_special_tokens=False)
                if motif.strip():
                    return width
    return None


def check_circuit_breaker(
    text: str, domain: str, max_tokens: int | None = None, *, tokenizer_path=DEFAULT_MODEL / "tokenizer.json",
) -> dict:
    """Check Qwen-token length and contiguous repetition using only CPU tokenization.

    Use the domain limit when max_tokens is omitted. Override tokenizer_path
    when the Qwen tokenizer is stored outside the workspace's model directory.
    """
    if not isinstance(text, str) or not isinstance(domain, str) or not domain:
        raise TypeError("Circuit breaker requires text and a nonempty domain name")
    limit = DOMAIN_MAX_TOKENS.get(domain, DEFAULT_MAX_TOKENS) if max_tokens is None else max_tokens
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_tokens must be a positive integer")
    tokenizer = _cpu_tokenizer(Path(tokenizer_path).resolve())
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    result = {"decision": "keep", "score": None, "reason": None, "tokens": len(ids), "max_tokens": limit}
    if len(ids) > limit:
        return {**result, "decision": "prune", "reason": "token_limit"}
    width = _repeated_ngram(ids, tokenizer)
    if width is not None:
        return {**result, "decision": "prune", "reason": "repeated_ngram", "ngram_tokens": width}
    return result


def load_backbone(model_path, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
        attn_implementation="sdpa",
    ).to(device).eval()
    model.requires_grad_(False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


def encode_text(tokenizer, prompt: str, text: str):
    stem = tokenizer.encode(f"Problem:\n{prompt}\n\nSolution:\n", add_special_tokens=False)
    solution = tokenizer.encode(text, add_special_tokens=False)
    if not stem:
        raise ValueError("The tokenizer produced an empty prompt")
    return stem, solution


def pool_batch(model, tokenizer, encodings, slots=SLOTS):
    """Read causal features at each requested endpoint in a single model forward pass."""
    import torch

    device = model.device
    tails = [len(solution) for _, solution in encodings]
    stem_lens = [len(stem) for stem, _ in encodings]
    width = max(a + b for a, b in zip(stem_lens, tails, strict=True))
    ids = torch.full((len(encodings), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, (stem, solution) in enumerate(encodings):
        packed = stem + solution
        ids[i, :len(packed)] = torch.tensor(packed)
        mask[i, :len(packed)] = 1
    with torch.inference_mode():
        hidden = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
        prefix_sums = hidden.cumsum(dim=1, dtype=torch.float32)
        batch = torch.arange(ids.size(0), device=device)
        stem_end = torch.tensor(stem_lens, device=device) - 1
        total_tail = torch.tensor(tails, device=device)
        head_of_solution = prefix_sums[batch, stem_end]
        features = []
        for slot in slots:
            used = total_tail if slot == "full" else total_tail.clamp(max=slot)
            end = stem_end + used
            mean = (prefix_sums[batch, end] - head_of_solution) / used.clamp(min=1).unsqueeze(1)
            features.append(torch.cat((hidden[batch, end].float(), mean), dim=1))
    return torch.stack(features, dim=1).cpu().numpy()


def linear_probabilities(vectors, mean, scale, weights, bias):
    """Apply the archived scaler and one linear logit to pooled text features."""
    import numpy as np

    logits = ((vectors - mean) / scale) @ weights + bias
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))


class Pruner:
    """Run frozen math inference or a CPU text circuit breaker on symbolic domains.

    Apply math prune decisions at prune_node. Explicit multidomain weights
    stay available for ablation replay.
    """

    def __init__(self, model_path=DEFAULT_MODEL, head_path=DEFAULT_HEAD, *, device="cpu", threshold=None):
        import numpy as np

        head_path = Path(head_path).resolve()
        locked_math = head_path == DEFAULT_HEAD.resolve()
        if locked_math and threshold not in (None, MATH_THRESHOLD):
            raise ValueError(f"The frozen mathematical head requires threshold {MATH_THRESHOLD}")
        self.head_path = head_path
        self.model_path = Path(model_path)
        self.device = device
        self._backbone = None
        self._backbone_lock = Lock()

        with np.load(head_path, allow_pickle=False) as data:
            self.mean = data["mean"]
            self.scale = data["scale"]
            self.weights = data["weights"]
            self.bias = data["bias"].item()
            stored_threshold = data["prune_threshold"].item()
            self.threshold = MATH_THRESHOLD if locked_math else stored_threshold if threshold is None else float(threshold)
            self.prune_node = data["prune_node"].item()
            if locked_math and self.prune_node != 256:
                raise ValueError("The frozen mathematical head requires a 256-token checkpoint")
            self.full_threshold = data["full_threshold"].item()
            self.domain_prune_thresholds = {}
            self.domain_full_thresholds = {}
            self._multidomain_probe = not locked_math and "domains" in data
            if self._multidomain_probe:
                domains = data["domains"].tolist()
                if len(domains) != len(set(domains)):
                    raise ValueError("Duplicate threshold domain")
                if threshold is None:
                    self.domain_prune_thresholds = dict(zip(domains, data["domain_prune_thresholds"], strict=True))
                self.domain_full_thresholds = dict(zip(domains, data["domain_full_thresholds"], strict=True))
        thresholds = (self.threshold, self.full_threshold, *self.domain_prune_thresholds.values(),
                      *self.domain_full_thresholds.values())
        if not all(0 <= value <= 1 for value in thresholds):
            raise ValueError("thresholds must be in [0, 1]")
        if (self.mean.ndim != 1 or self.mean.shape != self.scale.shape or self.mean.shape != self.weights.shape
                or not all(np.isfinite(vector).all() for vector in (self.mean, self.scale, self.weights))
                or (self.scale <= 0).any() or not np.isfinite(self.bias)):
            raise ValueError("Invalid linear head array shapes or values")
    def _get_backbone(self):
        with self._backbone_lock:
            if self._backbone is None:
                self._backbone = load_backbone(self.model_path, self.device)
            return self._backbone

    @property
    def tokenizer(self):
        return self._get_backbone()[0]

    @property
    def model(self):
        return self._get_backbone()[1]

    def threshold_for(self, domain: str | None = None, *, full: bool = False) -> float:
        if full:
            return float(self.domain_full_thresholds.get(domain, self.full_threshold))
        return float(self.domain_prune_thresholds.get(domain, self.threshold))

    def score(self, prompt: str, partial_or_full_text: str) -> float:
        tokenizer, model = self._get_backbone()
        encoded = encode_text(tokenizer, prompt, partial_or_full_text)
        vector = pool_batch(model, tokenizer, [encoded], slots=("full",))[0, 0]
        # Training stores the same float16 feature representation.
        vector = vector.astype("float16").astype("float32")
        return float(linear_probabilities(vector, self.mean, self.scale, self.weights, self.bias))

    def __call__(self, prompt: str, partial_or_full_text: str, *, domain: str | None = None) -> dict:
        if domain not in (None, "math") and not self._multidomain_probe:
            return check_circuit_breaker(
                partial_or_full_text, domain, tokenizer_path=self.model_path / "tokenizer.json",
            )
        score = self.score(prompt, partial_or_full_text)
        return {"decision": "prune" if score < self.threshold_for(domain) else "keep", "score": score}
