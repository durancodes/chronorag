"""Common interface for LLM backends."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMBackend(ABC):
    """Every backend can generate text and score a YES/NO verdict."""

    supports_logprobs: bool = False
    model_name: str = "unknown"

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None, max_tokens: int | None = None) -> str:
        """Greedy-decode a completion for ``prompt``."""

    @abstractmethod
    def predict_binary_prob(self, prompt: str, system: str | None = None) -> tuple[float, float]:
        """Return (P(YES), P(NO)) renormalised over the two verdict tokens."""
