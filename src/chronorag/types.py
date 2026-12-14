"""Core data models and types for ChronoRAG."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_NEG_INF = float("-inf")
_POS_INF = float("inf")


def _lo(x: float | None) -> float:
    return _NEG_INF if x is None else x


def _hi(x: float | None) -> float:
    return _POS_INF if x is None else x


@dataclass(frozen=True)
class TemporalInterval:
    """A closed time interval [start, end].

    Times are floats (fractional years such as 2012.5, or epoch seconds).
    ``start=None`` means -infinity and ``end=None`` means +infinity.
    """

    start: float | None
    end: float | None

    def __post_init__(self) -> None:
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError(f"Interval start ({self.start}) cannot be greater than end ({self.end})")

    @property
    def is_unbounded(self) -> bool:
        return self.start is None and self.end is None

    def contains(self, t: float) -> bool:
        return _lo(self.start) <= t <= _hi(self.end)

    def intersection(self, other: TemporalInterval) -> TemporalInterval | None:
        s = max(_lo(self.start), _lo(other.start))
        e = min(_hi(self.end), _hi(other.end))
        if s > e:
            return None
        return TemporalInterval(
            start=None if s == _NEG_INF else s,
            end=None if e == _POS_INF else e,
        )

    def union_span(self, other: TemporalInterval) -> TemporalInterval:
        s = min(_lo(self.start), _lo(other.start))
        e = max(_hi(self.end), _hi(other.end))
        return TemporalInterval(
            start=None if s == _NEG_INF else s,
            end=None if e == _POS_INF else e,
        )

    def duration(self) -> float:
        if self.start is None or self.end is None:
            return _POS_INF
        return max(0.0, self.end - self.start)

    def distance_to(self, t: float) -> float:
        """Distance from ``t`` to the interval (0 if inside)."""
        if self.start is not None and t < self.start:
            return self.start - t
        if self.end is not None and t > self.end:
            return t - self.end
        return 0.0

    def iou(self, other: TemporalInterval) -> float:
        """Intersection over Union with another interval."""
        inter = self.intersection(other)
        if inter is None:
            return 0.0
        inter_dur = inter.duration()
        d1, d2 = self.duration(), other.duration()
        if inter_dur == 0.0:
            # Point intervals: identical points count as a perfect match.
            return 1.0 if d1 == 0.0 and d2 == 0.0 else 0.0
        if inter_dur == _POS_INF:
            return 1.0
        if d1 == _POS_INF or d2 == _POS_INF:
            return 0.0
        union_dur = d1 + d2 - inter_dur
        return inter_dur / union_dur if union_dur > 0 else 0.0


@dataclass
class DatedObservation:
    """A passage converted into a dated observation in the temporal evidence graph."""

    doc_id: str
    claim: str
    asserted_interval: TemporalInterval
    source_pub_date: float | None
    judge_score: float  # log-odds r = log P(Yes) - log P(No)
    confidence: float = 1.0
    is_gold: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateHypothesis:
    """A candidate answer hypothesis."""

    answer: str
    candidate_id: str
    prior: float = 1.0
    asserted_interval: TemporalInterval | None = None


@dataclass
class TimelinePosterior:
    """Posterior over candidate answers indexed by time: P(answer = a | t)."""

    candidates: list[str]
    time_grid: list[float]
    probs: list[list[float]]  # shape (K candidates, M grid points)
    change_points: list[float] = field(default_factory=list)
    entropy_by_time: list[float] = field(default_factory=list)

    def p_at(self, candidate_idx: int, t_idx: int) -> float:
        return self.probs[candidate_idx][t_idx]

    def argmax_at(self, t_idx: int) -> tuple[str, float]:
        col = [self.probs[c][t_idx] for c in range(len(self.candidates))]
        max_idx = max(range(len(col)), key=lambda i: col[i])
        return self.candidates[max_idx], col[max_idx]

    def nearest_index(self, t: float) -> int:
        return min(range(len(self.time_grid)), key=lambda i: abs(self.time_grid[i] - t))


@dataclass
class Decision:
    """Final output decision from ChronoRAG."""

    answer: str | None
    validity_interval: TemporalInterval | None
    change_date: float | None
    confidence: float
    abstained: bool
    unresolved_intervals: list[TemporalInterval] = field(default_factory=list)
    abstain_reason: str | None = None
    kept_doc_ids: list[str] = field(default_factory=list)
    tau_threshold: float = 0.0


@dataclass
class Document:
    """Retrieved document / passage."""

    doc_id: str
    text: str
    title: str = ""
    pub_date: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Example:
    """Benchmark or evaluation example."""

    qid: str
    question: str
    gold_answer: str
    gold_interval: TemporalInterval | None = None
    gold_change_date: float | None = None
    ref_time: float | None = None
    candidate_hypotheses: list[str] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)
    gold_aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def answers(self) -> list[str]:
        return [self.gold_answer, *self.gold_aliases]
