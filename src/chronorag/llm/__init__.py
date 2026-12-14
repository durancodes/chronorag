"""LLM backends."""

from __future__ import annotations

from chronorag.config import LLMConfig
from chronorag.llm.base import LLMBackend
from chronorag.llm.mock_backend import MockBackend


def build_backend(cfg: LLMConfig | None = None) -> LLMBackend:
    cfg = cfg or LLMConfig()
    if cfg.backend == "mock":
        return MockBackend(model=cfg.model)
    if cfg.backend == "hf":
        from chronorag.llm.hf_backend import HuggingFaceBackend

        return HuggingFaceBackend(
            model=cfg.model,
            device=cfg.device,
            quantize=cfg.quantize,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            seed=cfg.seed,
        )
    raise ValueError(f"Unknown LLM backend: {cfg.backend}")


__all__ = ["LLMBackend", "MockBackend", "build_backend"]
