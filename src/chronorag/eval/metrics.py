"""Answer metrics, AUROC and risk-coverage curves."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Sequence

_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    """SQuAD-style normalisation: lower-case, strip punctuation, articles and extra spaces."""
    s = str(s).lower()
    s = "".join(ch if ch not in _PUNCT else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> float:
    p, g = normalize_answer(prediction).split(), normalize_answer(ground_truth).split()
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def lenient_accuracy(prediction: str, ground_truth: str) -> float:
    """Containment match either way (the report's 'lenient' accuracy)."""
    p, g = normalize_answer(prediction), normalize_answer(ground_truth)
    if not p or not g:
        return 0.0
    return float(f" {g} " in f" {p} " or f" {p} " in f" {g} ")


def best_over_answers(metric, prediction: str, answers: Sequence[str]) -> float:
    return max((metric(prediction, a) for a in answers if a), default=0.0)


def auroc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """P(score(pos) > score(neg)) with ties counted as 1/2 (Mann-Whitney U)."""
    if not positive_scores or not negative_scores:
        return float("nan")
    ranked = sorted([(s, 1) for s in positive_scores] + [(s, 0) for s in negative_scores])
    rank_sum, i, n = 0.0, 0, len(ranked)
    while i < n:
        j = i
        while j + 1 < n and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if ranked[k][1] == 1)
        i = j + 1
    n_pos, n_neg = len(positive_scores), len(negative_scores)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_risk_coverage_curve(
    confidences: Sequence[float], is_correct: Sequence[bool]
) -> list[dict[str, float]]:
    """Risk (1 - selective accuracy) vs coverage when answering the most confident first."""
    assert len(confidences) == len(is_correct)
    n = len(confidences)
    paired = sorted(zip(confidences, is_correct), key=lambda x: x[0], reverse=True)
    curve, correct = [], 0
    for k, (conf, ok) in enumerate(paired, 1):
        correct += int(ok)
        curve.append({"coverage": k / n, "accuracy": correct / k, "risk": 1 - correct / k, "threshold": conf})
    return curve


def aurc(curve: Sequence[dict[str, float]]) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    return sum(p["risk"] for p in curve) / len(curve) if curve else float("nan")
