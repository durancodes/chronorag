"""Adaptive judge scoring and robust thresholding for document filtering."""

from __future__ import annotations

import statistics
from typing import Sequence

from chronorag.config import ScoringConfig

MAD_TO_SIGMA = 1.4826


def _clip(p: float, clip_val: float) -> float:
    return max(clip_val, min(1.0 - clip_val, p))


class AdaptiveScorer:
    """Computes per-query thresholds and keep/drop decisions on judge scores."""

    def __init__(self, cfg: ScoringConfig | None = None) -> None:
        self.cfg = cfg or ScoringConfig()

    def compute_threshold(
        self,
        scores: Sequence[float],
        alpha: float | None = None,
        statistic: str | None = None,
    ) -> float:
        """Compute the filtering threshold tau.

        mean_std (MAIN-RAG):   tau = mean(s) - alpha * std(s)
        median_mad (ChronoRAG): tau = median(s) - alpha * 1.4826 * MAD(s)

        Failure mode of mean_std: one clearly-relevant document inflates std so much
        that tau drops below the cluster of irrelevant documents, keeping everything
        on exactly the queries where filtering should be sharpest. The median/MAD
        statistic has a 50% breakdown point, so it resists such outliers.
        """
        a = self.cfg.alpha if alpha is None else float(alpha)
        stat = statistic or self.cfg.threshold_statistic
        if not scores:
            return 0.0
        if len(scores) == 1:
            return float(scores[0]) - 1e-9
        if stat == "median_mad":
            centre = statistics.median(scores)
            mad = statistics.median([abs(s - centre) for s in scores])
            tau = centre - a * MAD_TO_SIGMA * mad
        elif stat == "mean_std":
            tau = statistics.fmean(scores) - a * statistics.pstdev(scores)
        else:
            raise ValueError(f"Unknown threshold statistic: {stat}")
        if self.cfg.absolute_floor is not None:
            tau = max(tau, float(self.cfg.absolute_floor))
        return float(tau)

    def decide(
        self,
        scores: Sequence[float],
        alpha: float | None = None,
        statistic: str | None = None,
    ) -> tuple[list[bool], float]:
        """Return (keep_mask, tau). Documents with score > tau are kept."""
        n = len(scores)
        if n == 0:
            return [], 0.0
        std = statistics.pstdev(scores) if n > 1 else 0.0
        degenerate = n < 2 or std < self.cfg.degenerate_std
        tau = self.compute_threshold(scores, alpha, statistic)
        order = sorted(range(n), key=lambda i: -scores[i])
        kept = [False] * n
        if degenerate:
            # Scores carry no information: fall back to keeping the top min_keep.
            for rank in range(min(max(self.cfg.min_keep, 1), self.cfg.max_keep, n)):
                kept[order[rank]] = True
            return kept, tau
        kept = [s > tau for s in scores]
        if sum(kept) < self.cfg.min_keep:
            for rank in range(min(self.cfg.min_keep, n)):
                kept[order[rank]] = True
        if sum(kept) > self.cfg.max_keep:
            kept = [False] * n
            for rank in range(self.cfg.max_keep):
                kept[order[rank]] = True
        return kept, tau

    def filter_documents(
        self,
        doc_ids: Sequence[str],
        scores: Sequence[float],
        alpha: float | None = None,
        statistic: str | None = None,
    ) -> tuple[list[str], float]:
        keep_mask, tau = self.decide(scores, alpha, statistic)
        return [d for d, k in zip(doc_ids, keep_mask) if k], tau
