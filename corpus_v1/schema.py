"""Stage 1: Unified Lineage Schema and 5-Branch Physical Isolation for Corpus v1."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import yaml

DEFAULT_5_BRANCHES: Tuple[str, ...] = (
    "branch_decomp",
    "branch_env",
    "branch_solve",
    "branch_self_verify",
    "branch_replay",
)

VALID_BRANCHES: Tuple[str, ...] = (
    "branch_decomp",
    "branch_env",
    "branch_solve",
    "branch_self_verify",
    "branch_backflow_clean",
    "branch_rewrite_verified",
    "branch_replay",
)

VALID_STEP_ORIGINS: Tuple[str, ...] = (
    "model_initiated",
    "prompt_guided",
    "env_triggered",
)

# Synthetic core relative shares (default 5-branch core sums to 1.00;
# backflow/rewrite branches carry relative weights used when enabled)
SYNTHETIC_CORE_WEIGHTS: Dict[str, float] = {
    "branch_decomp": 0.25,           # 25% of synthetic core -> 17.5% at 30% replay
    "branch_env": 0.21,              # 21% of synthetic core -> 14.7% at 30% replay
    "branch_solve": 0.34,            # 34% of synthetic core -> 23.8% at 30% replay
    "branch_self_verify": 0.20,      # 20% of synthetic core -> 14.0% at 30% replay
    "branch_backflow_clean": 0.25,   # Track A: denoised/verified RL backflow trajectories
    "branch_rewrite_verified": 0.21, # Track B: mutated hard RL seeds verified via SymPy
}

# Default total token shares (synthetic core = 70%, replay = 30%)
BRANCH_DEFAULT_RATIOS: Dict[str, float] = {
    "branch_decomp": 0.175,
    "branch_env": 0.147,
    "branch_solve": 0.238,
    "branch_self_verify": 0.140,
    "branch_replay": 0.300,
}

DEFAULT_MIX_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "mix_v1.yaml"


def normalize_text_for_hash(text: str) -> str:
    """Canonical whitespace normalization for deterministic SHA-256 hashing."""
    return re.sub(r"\s+", " ", text.strip())


def compute_normalized_sha256(text: str) -> str:
    """Compute SHA-256 hex digest over whitespace-normalized text."""
    norm = normalize_text_for_hash(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


@dataclass
class CorpusRecord:
    """Standard record schema across all 5 physical branches of Corpus v1."""

    doc_id: str
    source: str
    domain: str
    branch: str
    difficulty: float
    template_hash: str
    sha256: str
    token_len: int
    text: str
    step_origin: str = "model_initiated"
    env_obs_spans: Optional[List[List[int]]] = None
    env_feedback_events: Optional[List[Dict[str, Any]]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.branch not in VALID_BRANCHES:
            raise ValueError(
                f"Invalid branch={self.branch!r}; expected one of {VALID_BRANCHES}"
            )
        if self.step_origin not in VALID_STEP_ORIGINS:
            raise ValueError(
                f"Invalid step_origin={self.step_origin!r}; expected one of {VALID_STEP_ORIGINS}"
            )
        if not self.doc_id:
            raise ValueError("doc_id must be non-empty")
        self.difficulty = float(self.difficulty)
        self.token_len = int(self.token_len)
        if not self.sha256 and self.text:
            self.sha256 = compute_normalized_sha256(self.text)
        if self.env_obs_spans is not None:
            normalized_spans: List[List[int]] = []
            for sp in self.env_obs_spans:
                if len(sp) != 2 or int(sp[0]) < 0 or int(sp[1]) < int(sp[0]):
                    raise ValueError(f"Invalid env_obs_span {sp!r} in doc_id={self.doc_id}")
                normalized_spans.append([int(sp[0]), int(sp[1])])
            self.env_obs_spans = normalized_spans
        if self.env_feedback_events is not None:
            for ev in self.env_feedback_events:
                ev_origin = ev.get("step_origin", self.step_origin)
                if ev_origin not in VALID_STEP_ORIGINS:
                    raise ValueError(
                        f"Invalid event step_origin={ev_origin!r} in doc_id={self.doc_id}"
                    )

    def refresh_sha256(self) -> str:
        self.sha256 = compute_normalized_sha256(self.text)
        return self.sha256

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CorpusRecord":
        return cls(
            doc_id=str(data["doc_id"]),
            source=str(data.get("source", "unknown")),
            domain=str(data.get("domain", "math")),
            branch=str(data["branch"]),
            difficulty=float(data.get("difficulty", 0.5)),
            template_hash=str(data.get("template_hash", "")),
            sha256=str(data.get("sha256", "")),
            token_len=int(data.get("token_len", 0)),
            text=str(data.get("text", "")),
            step_origin=str(data.get("step_origin", "model_initiated")),
            env_obs_spans=data.get("env_obs_spans"),
            env_feedback_events=data.get("env_feedback_events"),
            meta=dict(data.get("meta") or {}),
        )


def resolve_branch_ratios(
    replay_ratio: float = 0.30,
    enabled_branches: Optional[Sequence[str]] = None,
    custom_core_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Resolve exact token budget ratios across enabled branches.

    Supports one-key adjustment of `replay_ratio` (e.g. 0.30 -> 0.40 or 0.50)
    and flexible branch activation (e.g. fast_verify mode disabling `branch_env`).
    """
    if not (0.0 <= replay_ratio < 1.0):
        raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")

    active = list(enabled_branches) if enabled_branches is not None else list(DEFAULT_5_BRANCHES)
    for b in active:
        if b not in VALID_BRANCHES:
            raise ValueError(f"Unknown branch {b!r}")

    core_weights = dict(SYNTHETIC_CORE_WEIGHTS)
    if custom_core_weights:
        core_weights.update(custom_core_weights)
    active_core = [b for b in active if b != "branch_replay"]
    has_replay = "branch_replay" in active

    if not active_core and not has_replay:
        raise ValueError("At least one branch must be enabled")

    if not active_core:
        return {"branch_replay": 1.0}

    core_sum = sum(core_weights[b] for b in active_core)
    if core_sum <= 0:
        raise ValueError("Sum of enabled synthetic core weights must be positive")

    eff_replay = replay_ratio if has_replay else 0.0
    core_budget_share = 1.0 - eff_replay

    # Preserve exact 5-branch keys when using the legacy default 5 branches
    report_branches = (
        DEFAULT_5_BRANCHES
        if enabled_branches is None
        or all(b in DEFAULT_5_BRANCHES for b in active)
        else VALID_BRANCHES
    )
    ratios: Dict[str, float] = {}
    for b in report_branches:
        if b not in active:
            ratios[b] = 0.0
        elif b == "branch_replay":
            ratios[b] = round(eff_replay, 6)
        else:
            ratios[b] = round(core_budget_share * (core_weights[b] / core_sum), 6)

    # Normalize minor floating rounding residual on largest branch
    diff = round(1.0 - sum(ratios.values()), 6)
    if abs(diff) > 0:
        max_b = max(active, key=lambda k: ratios[k])
        ratios[max_b] = round(ratios[max_b] + diff, 6)

    return ratios


def ensure_branch_directories(base_dir: Union[str, Path]) -> Dict[str, Path]:
    """Create the 5 physically isolated branch subdirectories."""
    root = Path(base_dir)
    paths: Dict[str, Path] = {}
    for b in VALID_BRANCHES:
        p = root / b
        p.mkdir(parents=True, exist_ok=True)
        paths[b] = p
    return paths


def load_mix_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_MIX_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_corpus_jsonl(records: Iterable[CorpusRecord], path: Union[str, Path]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(rec.to_json() + "\n")
    return out_path


def read_corpus_jsonl(path: Union[str, Path]) -> List[CorpusRecord]:
    in_path = Path(path)
    records: List[CorpusRecord] = []
    with in_path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                records.append(CorpusRecord.from_dict(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"Error parsing {in_path} line {lineno}: {exc}") from exc
    return records
