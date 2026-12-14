"""Statistics: Wilson intervals, paired bootstrap CIs and McNemar tests."""

from __future__ import annotations

import math
import random
from statistics import NormalDist
from typing import Sequence


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, centre - margin), min(1.0, centre + margin)


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float] | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """(mean, low, high) of values_a, or of the paired difference a - b when b is given."""
    diffs = [a - b for a, b in zip(values_a, values_b)] if values_b is not None else list(values_a)
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_resamples))
    lo = means[max(0, int(alpha / 2 * n_resamples))]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return sum(diffs) / n, lo, hi


def _discordant(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> tuple[int, int]:
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    return b, c


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> tuple[float, int, int]:
    """Two-sided exact McNemar test (binomial on discordant pairs). Returns (p, b, c)."""
    b, c = _discordant(correct_a, correct_b)
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return min(1.0, 2.0 * tail), b, c


def mcnemar_test(
    correct_a: Sequence[bool], correct_b: Sequence[bool], continuity_correction: bool = True
) -> tuple[float, float, int, int]:
    """Chi-square McNemar approximation. Returns (chi2, p, b, c)."""
    b, c = _discordant(correct_a, correct_b)
    n = b + c
    if n == 0:
        return 0.0, 1.0, 0, 0
    chi2 = ((abs(b - c) - (1.0 if continuity_correction else 0.0)) ** 2) / n
    return chi2, math.erfc(math.sqrt(max(0.0, chi2) / 2.0)), b, c
