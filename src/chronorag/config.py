"""Configuration schemas and loaders for ChronoRAG."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    backend: Literal["mock", "hf"] = "mock"
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    device: str = "auto"
    temperature: float = 0.0
    max_tokens: int = 48
    seed: int = 42
    quantize: str | None = "4bit"


class ScoringConfig(BaseModel):
    alpha: float = 0.5
    threshold_statistic: Literal["mean_std", "median_mad"] = "median_mad"
    absolute_floor: float | None = None
    degenerate_std: float = 0.1
    min_keep: int = 1
    max_keep: int = 20
    clip_prob: float = 1e-12


class TemporalConfig(BaseModel):
    enabled: bool = True
    half_life_years: float = 1.0
    time_grid_resolution: int = 50
    evidence_floor: float = 2.0  # minimum evidence weight for a kept observation


class AgentsConfig(BaseModel):
    max_doc_chars: int = 1600
    abstain_phrase: str = "Unanswerable"
    judge_use_draft: bool = True  # MAIN-RAG mode; ChronoRAG mode always judges doc-only
    n_hypothesis_drafts: int = 5
    predictor_max_tokens: int = 32
    final_max_tokens: int = 48


class AbstentionConfig(BaseModel):
    enabled: bool = True
    conformal_coverage: float = 0.85
    default_qhat: float = 0.60  # used when no calibration set is supplied (min confidence 0.40)
    unresolved_entropy: float = 0.60  # nats; abstain if entropy at ref time exceeds this
    calibration_fraction: float = 0.5


class EvaluationConfig(BaseModel):
    hotpot_path: str = "data/hotpot_dev_distractor_v1.json"
    timeqa_path: str = "data/timeqa/dev.easy.json"
    n_questions: int = 200
    n_candidates: int = 14
    n_distractors: int = 12
    alphas: list[float] = Field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    top_k: int = 5
    output_dir: str = "runs"
    n_bootstrap: int = 1000
    confidence_level: float = 0.95


class ChronoRAGConfig(BaseModel):
    run_name: str = "chronorag_default"
    seed: int = 42
    log_level: str = "INFO"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    abstention: AbstentionConfig = Field(default_factory=AbstentionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: object) -> ChronoRAGConfig:
        """Load a YAML config file. Dotted ``overrides`` such as ``llm.model=...`` win."""
        data: dict = {}
        if path is not None:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        for dotted, value in overrides.items():
            node = data
            *parents, leaf = dotted.split(".")
            for key in parents:
                node = node.setdefault(key, {})
            node[leaf] = value
        return cls(**data)

    def dump(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.model_dump(), f, sort_keys=False)
