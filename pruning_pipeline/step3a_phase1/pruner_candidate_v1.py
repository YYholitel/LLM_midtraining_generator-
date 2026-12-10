"""Opt-in math pruning candidate. Unvalidated scopes keep every trajectory."""

from __future__ import annotations

import math


MATH_SCOPE = "math_step3a"
MATH_NODE = 256
MATH_CANDIDATE_THRESHOLD = 0.264473514193962


class CandidatePruner:
    """The two call inputs remain plain prompt and partial/full response strings."""

    def __init__(self, *, scope=None, score=None):
        if scope == MATH_SCOPE and not callable(score):
            raise ValueError("Math candidate requires the existing frozen text scorer")
        self.scope = scope
        self.score = score
        self.prune_node = MATH_NODE if scope == MATH_SCOPE else None

    @classmethod
    def math_candidate(cls, model_path, head_path, *, device="cpu"):
        from pruning_pipeline.pruner import Pruner

        scorer = Pruner(model_path, head_path=head_path, device=device)
        return cls(scope=MATH_SCOPE, score=scorer.score)

    def __call__(self, prompt: str, partial_or_full_text: str) -> dict:
        if self.scope != MATH_SCOPE:
            return {"decision": "keep", "score": None, "reason": "unvalidated_scope"}
        score = float(self.score(prompt, partial_or_full_text))
        if not math.isfinite(score) or not 0 <= score <= 1:
            return {"decision": "keep", "score": None, "reason": "invalid_score"}
        return {"decision": "prune" if score < MATH_CANDIDATE_THRESHOLD else "keep", "score": score}
