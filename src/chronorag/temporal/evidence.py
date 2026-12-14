"""Temporal evidence graph: passages become dated observations.

A dated observation separates *when a claim was true* (asserted_interval, the
event time) from *when the source was written* (source_pub_date).
"""

from __future__ import annotations

import re
from typing import Sequence

from chronorag.agents.prompts import TEMPORAL_EXTRACTOR_SYSTEM, TEMPORAL_EXTRACTOR_TEMPLATE
from chronorag.llm.base import LLMBackend
from chronorag.scoring.adaptive import AdaptiveScorer
from chronorag.temporal.intervals import parse_interval, parse_year_or_date
from chronorag.types import DatedObservation, Document, TemporalInterval

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


class DatedClaimExtractor:
    """Extracts dated claims with their validity intervals from documents.

    ``mode="regex"`` (default) splits a passage into sentences and keeps those that
    carry a date, so a passage listing several roles over time yields several
    observations, each bounded to its own interval. ``mode="llm"`` asks the backend
    to fill the TEMPORAL_EXTRACTOR template instead (one claim per passage).
    """

    def __init__(self, backend: LLMBackend | None = None, mode: str = "regex") -> None:
        self.backend = backend
        self.mode = mode

    @staticmethod
    def _pub_date(doc: Document) -> float | None:
        if doc.pub_date is not None:
            return doc.pub_date
        return parse_year_or_date(doc.metadata.get("publication_date"))

    def extract(self, doc: Document) -> DatedObservation:
        """Whole-passage observation (the interval spans every date in the passage)."""
        return DatedObservation(
            doc_id=doc.doc_id,
            claim=f"{doc.title}: {doc.text}" if doc.title else doc.text,
            asserted_interval=parse_interval(doc.text),
            source_pub_date=self._pub_date(doc),
            judge_score=0.0,
            is_gold=bool(doc.metadata.get("is_gold", False)),
            metadata=dict(doc.metadata),
        )

    def extract_all(self, doc: Document) -> list[DatedObservation]:
        if self.mode == "llm" and self.backend is not None:
            return [self._extract_llm(doc)]
        observations: list[DatedObservation] = []
        for i, sent in enumerate(s for s in _SENT_SPLIT.split(doc.text) if s.strip()):
            interval = parse_interval(sent)
            if interval.is_unbounded:
                continue
            observations.append(
                DatedObservation(
                    doc_id=doc.doc_id,
                    claim=f"{doc.title}: {sent}" if doc.title else sent,
                    asserted_interval=interval,
                    source_pub_date=self._pub_date(doc),
                    judge_score=0.0,
                    is_gold=bool(doc.metadata.get("is_gold", False)),
                    metadata={**doc.metadata, "sentence_idx": i},
                )
            )
        return observations or [self.extract(doc)]

    def _extract_llm(self, doc: Document) -> DatedObservation:
        pub = self._pub_date(doc)
        out = self.backend.generate(
            TEMPORAL_EXTRACTOR_TEMPLATE.format(document=doc.text, pub_date=pub or "unknown"),
            system=TEMPORAL_EXTRACTOR_SYSTEM,
            max_tokens=96,
        )

        def grab(key: str) -> str | None:
            m = re.search(rf"{key}:\s*(.+)", out)
            return m.group(1).strip() if m else None

        start, end = parse_year_or_date(grab("EVENT_START")), parse_year_or_date(grab("EVENT_END"))
        if start is not None and end is not None and start > end:
            start, end = end, start
        try:
            conf = float(grab("CONFIDENCE") or 1.0)
        except ValueError:
            conf = 1.0
        return DatedObservation(
            doc_id=doc.doc_id,
            claim=grab("CLAIM") or doc.text,
            asserted_interval=TemporalInterval(start, end),
            source_pub_date=pub,
            judge_score=0.0,
            confidence=max(0.0, min(1.0, conf)),
            is_gold=bool(doc.metadata.get("is_gold", False)),
            metadata=dict(doc.metadata),
        )


class TemporalEvidenceGraph:
    """Collection of dated observations with threshold filtering and time queries."""

    def __init__(self, scorer: AdaptiveScorer | None = None) -> None:
        self.scorer = scorer or AdaptiveScorer()
        self.observations: list[DatedObservation] = []

    def add_observation(self, obs: DatedObservation) -> None:
        self.observations.append(obs)

    def add_observations(self, observations: Sequence[DatedObservation]) -> None:
        self.observations.extend(observations)

    def get_observations_covering(self, t: float) -> list[DatedObservation]:
        return [o for o in self.observations if o.asserted_interval.contains(t)]

    def time_span(self, pad: float = 1.0) -> TemporalInterval:
        """Bounding interval of all observation dates, padded on both sides."""
        points = [
            v
            for o in self.observations
            for v in (o.asserted_interval.start, o.asserted_interval.end)
            if v is not None
        ]
        if not points:
            return TemporalInterval(2000.0, 2026.0)
        return TemporalInterval(min(points) - pad, max(points) + pad)
