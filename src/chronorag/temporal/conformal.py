"""Split-conformal calibration and timeline abstention.

Non-conformity of an answer a at reference time t: s(a) = 1 - P(a | t).
On a calibration set we take q_hat as the ceil((n+1)(1-eps))/n empirical quantile
of s(true answer). The conformal prediction set at test time is
C(t) = {a : 1 - P(a | t) <= q_hat}, which contains the true answer with
probability >= 1 - eps under exchangeability. ChronoRAG answers only when C(t)
is a single answer (the timeline is resolved at t) and abstains otherwise.

``calibrate_risk`` offers a second rule in the Learn-then-Test style
(Angelopoulos et al., 2022): pick the lowest confidence bar lambda whose
selective error on the calibration set is provably <= delta (binomial test,
fixed-sequence from high to low bars). Answer iff P(a* | t) >= lambda.
"""

from __future__ import annotations

import math
from typing import Sequence

from chronorag.types import Decision, TemporalInterval, TimelinePosterior


class ConformalTimelineCalibrator:
    def __init__(
        self,
        target_coverage: float = 0.85,
        default_qhat: float = 0.60,
        unresolved_entropy: float | None = None,
    ) -> None:
        self.target_coverage = target_coverage
        self.q_hat = default_qhat
        self.unresolved_entropy = unresolved_entropy

    @property
    def min_confidence(self) -> float:
        return 1.0 - self.q_hat

    def calibrate(self, nonconformity_scores: Sequence[float]) -> float:
        """Set q_hat from calibration scores s_i = 1 - P(true answer | t_ref)."""
        n = len(nonconformity_scores)
        if n == 0:
            return self.q_hat
        ranked = sorted(nonconformity_scores)
        idx = math.ceil((n + 1) * self.target_coverage) - 1
        self.q_hat = 1.0 if idx >= n else ranked[max(0, idx)]
        return self.q_hat

    def calibrate_risk(
        self,
        confidences: Sequence[float],
        correct: Sequence[bool],
        delta: float = 0.15,
        epsilon: float = 0.10,
    ) -> float:
        """Set ``self.min_confidence_bar`` so selective risk <= delta w.p. >= 1 - epsilon."""
        bars = sorted(set(confidences), reverse=True)
        chosen = 1.0 + 1e-9  # abstain on everything unless some bar passes
        for lam in bars:
            answered = [c for p, c in zip(confidences, correct) if p >= lam]
            n, errors = len(answered), sum(not c for c in answered)
            # p-value of H0: risk > delta, i.e. P(Bin(n, delta) <= errors)
            p_value = sum(math.comb(n, i) * delta**i * (1 - delta) ** (n - i) for i in range(errors + 1))
            if p_value > epsilon:
                break
            chosen = lam
        self.min_confidence_bar = chosen
        return chosen

    def decide_by_risk(self, posterior: TimelinePosterior, ref_time: float | None = None) -> Decision:
        """Answer only if P(a* | t_ref) clears the risk-controlled bar."""
        d = self.evaluate_decision(posterior, ref_time, abstain=False)
        bar = getattr(self, "min_confidence_bar", None)
        if bar is not None and d.confidence < bar:
            return Decision(
                answer=None, validity_interval=None, change_date=None, confidence=d.confidence,
                abstained=True, abstain_reason=f"P={d.confidence:.2f} below risk-controlled bar {bar:.2f}",
            )
        return d

    @staticmethod
    def nonconformity(posterior: TimelinePosterior, answer_idx: int | None, ref_time: float | None) -> float:
        """1 - P(answer | t_ref); 1.0 when the true answer is not among the candidates."""
        if answer_idx is None:
            return 1.0
        t_idx = posterior.nearest_index(ref_time) if ref_time is not None else len(posterior.time_grid) - 1
        return 1.0 - posterior.p_at(answer_idx, t_idx)

    def prediction_set(self, posterior: TimelinePosterior, t_idx: int) -> list[str]:
        return [
            c for k, c in enumerate(posterior.candidates) if 1.0 - posterior.p_at(k, t_idx) <= self.q_hat
        ]

    def evaluate_decision(
        self, posterior: TimelinePosterior, ref_time: float | None = None, abstain: bool = True
    ) -> Decision:
        grid = posterior.time_grid
        if not grid:
            return Decision(None, None, None, 0.0, True, abstain_reason="Empty time grid")
        t_idx = posterior.nearest_index(ref_time) if ref_time is not None else len(grid) - 1
        best, best_p = posterior.argmax_at(t_idx)
        ent = posterior.entropy_by_time[t_idx] if posterior.entropy_by_time else 0.0

        thr = self.unresolved_entropy
        unresolved = (
            [TemporalInterval(grid[i], grid[i]) for i, e in enumerate(posterior.entropy_by_time) if e >= thr]
            if thr is not None
            else []
        )
        pred_set = self.prediction_set(posterior, t_idx)
        reason = None
        if len(pred_set) != 1:
            reason = f"conformal set at t={grid[t_idx]:.1f} has {len(pred_set)} answers (q_hat={self.q_hat:.2f})"
        elif thr is not None and ent > thr:
            reason = f"entropy {ent:.2f} at t={grid[t_idx]:.1f} exceeds {thr:.2f}"

        if abstain and reason:
            return Decision(
                answer=None,
                validity_interval=None,
                change_date=None,
                confidence=best_p,
                abstained=True,
                unresolved_intervals=unresolved,
                abstain_reason=reason,
            )

        lo = t_idx
        while lo > 0 and posterior.argmax_at(lo - 1)[0] == best:
            lo -= 1
        hi = t_idx
        while hi < len(grid) - 1 and posterior.argmax_at(hi + 1)[0] == best:
            hi += 1
        validity = TemporalInterval(grid[lo], grid[hi])
        # nearest change point to the reference time, if any
        change = min(posterior.change_points, key=lambda c: abs(c - grid[t_idx]), default=None)
        return Decision(
            answer=best,
            validity_interval=validity,
            change_date=change,
            confidence=best_p,
            abstained=False,
            unresolved_intervals=unresolved,
        )
