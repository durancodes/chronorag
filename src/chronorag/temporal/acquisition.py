"""Active acquisition: find the least-determined part of the timeline and query it."""

from __future__ import annotations

from chronorag.types import TemporalInterval, TimelinePosterior


def find_least_determined_interval(
    posterior: TimelinePosterior, uncertainty_threshold: float = 0.40, band: float = 0.75
) -> TemporalInterval | None:
    """Contiguous region around the entropy maximum where entropy >= band * max."""
    ent = posterior.entropy_by_time
    if not ent:
        return None
    grid = posterior.time_grid
    peak = max(range(len(ent)), key=lambda i: ent[i])
    if ent[peak] < uncertainty_threshold:
        return None
    lo = peak
    while lo > 0 and ent[lo - 1] >= band * ent[peak]:
        lo -= 1
    hi = peak
    while hi < len(grid) - 1 and ent[hi + 1] >= band * ent[peak]:
        hi += 1
    return TemporalInterval(grid[lo], grid[hi])


def generate_targeted_query(base_question: str, interval: TemporalInterval) -> str:
    s, e = interval.start, interval.end
    if s is not None and e is not None:
        if int(s) == int(e):
            return f"{base_question} in {int(s)}"
        return f"{base_question} between {int(s)} and {int(e)}"
    if s is not None:
        return f"{base_question} after {int(s)}"
    if e is not None:
        return f"{base_question} before {int(e)}"
    return base_question
