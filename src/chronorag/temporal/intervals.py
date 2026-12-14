"""Temporal interval parsing and evaluation metrics.

Times are fractional years: "May 1997" -> 1997 + 4/12.
"""

from __future__ import annotations

import re

from chronorag.types import TemporalInterval

_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
            ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
            ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"), ("dec", "december"),
        ]
    )
    for m in names
}
_OPEN = ("none", "null", "unknown", "present", "now", "current", "today")
_YEAR = r"(?:1[5-9]\d\d|20\d\d|21\d\d)"
_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = rf"(?:(?:\d{{1,2}}\s+)?{_MONTH}\.?,?\s+)?{_YEAR}"
_DATE_RE = re.compile(_DATE, re.I)
_RANGE_RE = re.compile(
    rf"(?:from\s+|between\s+)?({_DATE})\s*(?:-|–|—|to|until|till|and)\s*({_DATE}|present|now|current|today)",
    re.I,
)


def parse_year_or_date(text: str | float | int | None) -> float | None:
    """Parse '1997', 'May 1997', '3 May 1997' or '1997-05-03' into a fractional year."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    t = str(text).strip().lower()
    if not t or t in _OPEN:
        return None
    iso = re.search(rf"\b({_YEAR})-(\d{{1,2}})(?:-\d{{1,2}})?\b", t)
    if iso:
        return float(iso.group(1)) + (int(iso.group(2)) - 1) / 12.0
    year = re.search(rf"\b({_YEAR})\b", t)
    if not year:
        return None
    value = float(year.group(1))
    month = re.search(rf"\b({_MONTH})\.?,?\s+$", t[: year.start()], re.I)
    if month:
        value += _MONTHS[month.group(1).lower()[:3]] / 12.0
    return value


def parse_interval(text: str | None) -> TemporalInterval:
    """Parse the first explicit date range in ``text``; fall back to the span of years mentioned."""
    if not text:
        return TemporalInterval(None, None)
    for raw_s, raw_e in _RANGE_RE.findall(text):
        s, e = parse_year_or_date(raw_s), parse_year_or_date(raw_e)
        if s is None:
            continue
        if e is not None and s > e:
            s, e = e, s
        return TemporalInterval(s, e)
    years = [parse_year_or_date(m.group(0)) for m in _DATE_RE.finditer(text)]
    years = [y for y in years if y is not None]
    if len(years) >= 2:
        return TemporalInterval(min(years), max(years))
    if len(years) == 1:
        return TemporalInterval(years[0], years[0])
    return TemporalInterval(None, None)


def parse_question_time(question: str) -> tuple[TemporalInterval | None, float | None]:
    """Read the time constraint of a time-sensitive question.

    Returns (query_interval, reference_time). Handles 'from X to Y', 'between X and Y',
    'before X', 'after X' and 'in X'.
    """
    q = question.strip()
    m = _RANGE_RE.search(q)
    if m:
        iv = parse_interval(m.group(0))
        if iv.start is not None and iv.end is not None:
            return iv, (iv.start + iv.end) / 2.0
    m = re.search(rf"\bbefore\s+({_DATE})", q, re.I)
    if m:
        t = parse_year_or_date(m.group(1))
        return TemporalInterval(None, t), t - 0.5
    m = re.search(rf"\bafter\s+({_DATE})", q, re.I)
    if m:
        t = parse_year_or_date(m.group(1))
        return TemporalInterval(t, None), t + 0.5
    m = re.search(rf"\b(?:in|during|as of|on)\s+({_DATE})", q, re.I)
    if m:
        t = parse_year_or_date(m.group(1))
        return TemporalInterval(t, t + 1.0), t + 0.5
    return None, None


def compute_interval_iou(pred: TemporalInterval | None, gold: TemporalInterval | None) -> float:
    if pred is None or gold is None:
        return 0.0
    return pred.iou(gold)


def compute_changepoint_error(pred_cp: float | None, gold_cp: float | None) -> float | None:
    if pred_cp is None or gold_cp is None:
        return None
    return abs(pred_cp - gold_cp)
