"""Interface for independent, CPU-verifiable task sources."""

from abc import ABC, abstractmethod


class BaseTaskSource(ABC):
    @abstractmethod
    def generate(self, n: int, difficulty: float, seed: int) -> list[dict]:
        """Return raw problem statements and non-answer metadata only."""

    @abstractmethod
    def verify_ground_truth(self, task: dict, full_text: str) -> dict:
        """Return accept, error_tag, and parse_mode for a final answer."""
