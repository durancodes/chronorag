"""Timeline posterior engine: fuses dated observations into P(answer = a | t)."""

from __future__ import annotations

import math
from typing import Sequence

from chronorag.eval.metrics import normalize_answer
from chronorag.types import CandidateHypothesis, DatedObservation, TemporalInterval, TimelinePosterior

LN2 = math.log(2.0)


def mention_position(candidate: str, claim: str, min_overlap: float = 0.6) -> int | None:
    """Token position where ``claim`` mentions ``candidate``, or None.

    An exact (normalised) phrase match gives its position; otherwise a match on
    >= ``min_overlap`` of the candidate's tokens gives the first shared token's position.
    """
    cand = normalize_answer(candidate)
    if not cand:
        return None
    text = normalize_answer(claim)
    padded = f" {text} "
    hit = padded.find(f" {cand} ")
    if hit >= 0:
        return padded[:hit].count(" ")
    words = text.split()
    cand_words = set(cand.split())
    if len(cand_words & set(words)) / len(cand_words) >= min_overlap:
        return next(i for i, w in enumerate(words) if w in cand_words)
    return None


def supports(candidate: str, claim: str, min_overlap: float = 0.6) -> bool:
    return mention_position(candidate, claim, min_overlap) is not None


class TimelinePosteriorEngine:
    """For each grid time t: logit_k(t) = log prior_k + sum_obs w(t, obs) * evidence(obs),
    over observations that support candidate k, where w = 1 inside the observation's
    asserted interval and decays exponentially (half-life ``decay_half_life_years``)
    outside it. P(a_k | t) = softmax_k(logit(t) / temperature).
    """

    def __init__(
        self,
        grid_resolution: int = 50,
        decay_half_life_years: float = 1.0,
        temperature: float = 1.0,
        min_overlap: float = 0.6,
        attribution: str = "first",
    ) -> None:
        self.grid_resolution = grid_resolution
        self.decay_half_life = max(0.05, decay_half_life_years)
        self.temperature = temperature
        self.min_overlap = min_overlap
        # "first": a claim naming several candidates supports only the earliest-mentioned
        # one (usually the sentence subject: "B became mayor after defeating A").
        # "all": it supports every candidate it names.
        self.attribution = attribution

    def build_time_grid(self, span: TemporalInterval, extra: Sequence[float] = ()) -> list[float]:
        s = span.start if span.start is not None else 2000.0
        e = span.end if span.end is not None else 2026.0
        for t in extra:
            s, e = min(s, t), max(e, t)
        if s == e:
            e = s + 1.0
        step = (e - s) / max(1, self.grid_resolution - 1)
        return [s + i * step for i in range(self.grid_resolution)]

    def kernel(self, interval: TemporalInterval, t: float) -> float:
        if interval.is_unbounded:
            return 1.0
        return math.exp(-LN2 * interval.distance_to(t) / self.decay_half_life)

    def compute_posterior(
        self,
        candidates: Sequence[CandidateHypothesis | str],
        observations: Sequence[DatedObservation],
        time_span: TemporalInterval | None = None,
        include_times: Sequence[float] = (),
    ) -> TimelinePosterior:
        cands = [
            c if isinstance(c, CandidateHypothesis) else CandidateHypothesis(answer=c, candidate_id=f"cand_{i}")
            for i, c in enumerate(candidates)
        ]
        if not cands:
            raise ValueError("Must provide at least one candidate hypothesis")

        if time_span is None or time_span.start is None or time_span.end is None:
            pts = [
                v
                for iv in [o.asserted_interval for o in observations]
                + [c.asserted_interval for c in cands if c.asserted_interval]
                for v in (iv.start, iv.end)
                if v is not None
            ]
            time_span = TemporalInterval(min(pts) - 1, max(pts) + 1) if pts else TemporalInterval(2000.0, 2026.0)
        grid = self.build_time_grid(time_span, include_times)
        K, M = len(cands), len(grid)

        logits = [[math.log(max(1e-6, c.prior))] * M for c in cands]
        for obs in observations:
            evidence = obs.judge_score * obs.confidence
            positions = {
                k: pos
                for k, cand in enumerate(cands)
                if (pos := mention_position(cand.answer, obs.claim, self.min_overlap)) is not None
            }
            if not positions:
                continue
            if self.attribution == "first":
                first = min(positions.values())
                positions = {k: p for k, p in positions.items() if p == first}
            weights = [self.kernel(obs.asserted_interval, t) for t in grid]
            for k in positions:
                row = logits[k]
                for j in range(M):
                    row[j] += weights[j] * evidence

        probs = [[0.0] * M for _ in range(K)]
        entropies = [0.0] * M
        for j in range(M):
            col = [logits[k][j] / self.temperature for k in range(K)]
            mx = max(col)
            ex = [math.exp(v - mx) for v in col]
            z = sum(ex)
            ent = 0.0
            for k in range(K):
                p = ex[k] / z
                probs[k][j] = p
                if p > 1e-12:
                    ent -= p * math.log(p)
            entropies[j] = ent

        change_points: list[float] = []
        prev = None
        for j, t in enumerate(grid):
            cur = max(range(K), key=lambda k: probs[k][j])
            if prev is not None and cur != prev:
                change_points.append(t)
            prev = cur

        return TimelinePosterior(
            candidates=[c.answer for c in cands],
            time_grid=grid,
            probs=probs,
            change_points=change_points,
            entropy_by_time=entropies,
        )
