"""ChronoRAG: adaptive judge thresholds, timeline posteriors and conformal abstention for RAG."""

from chronorag.agents.judge import JudgeAgent
from chronorag.agents.predictor import PredictorAgent
from chronorag.config import ChronoRAGConfig
from chronorag.eval.datasets import Dataset
from chronorag.pipeline import ChronoRAGPipeline, ChronoRAGTrace
from chronorag.scoring.adaptive import AdaptiveScorer
from chronorag.temporal.conformal import ConformalTimelineCalibrator
from chronorag.temporal.evidence import DatedClaimExtractor, TemporalEvidenceGraph
from chronorag.temporal.intervals import compute_changepoint_error, compute_interval_iou, parse_interval
from chronorag.temporal.posterior import TimelinePosteriorEngine
from chronorag.types import (
    CandidateHypothesis,
    DatedObservation,
    Decision,
    Document,
    Example,
    TemporalInterval,
    TimelinePosterior,
)

__version__ = "0.2.0"

__all__ = [
    "ChronoRAGPipeline",
    "ChronoRAGTrace",
    "ChronoRAGConfig",
    "AdaptiveScorer",
    "JudgeAgent",
    "PredictorAgent",
    "DatedClaimExtractor",
    "TemporalEvidenceGraph",
    "TimelinePosteriorEngine",
    "ConformalTimelineCalibrator",
    "Dataset",
    "TemporalInterval",
    "DatedObservation",
    "CandidateHypothesis",
    "TimelinePosterior",
    "Decision",
    "Document",
    "Example",
    "compute_interval_iou",
    "compute_changepoint_error",
    "parse_interval",
]
