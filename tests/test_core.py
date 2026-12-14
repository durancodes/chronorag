import math

import pytest

from chronorag.config import ChronoRAGConfig, ScoringConfig
from chronorag.eval.metrics import auroc, compute_risk_coverage_curve, f1_score, lenient_accuracy, normalize_answer
from chronorag.eval.stats import mcnemar_exact, paired_bootstrap_ci, wilson_score_interval
from chronorag.scoring.adaptive import AdaptiveScorer
from chronorag.temporal.conformal import ConformalTimelineCalibrator
from chronorag.temporal.intervals import parse_interval, parse_question_time, parse_year_or_date
from chronorag.temporal.posterior import TimelinePosteriorEngine
from chronorag.types import DatedObservation, TemporalInterval


# --------------------------------------------------------------------- scoring
def test_mean_std_threshold_matches_formula():
    s = AdaptiveScorer(ScoringConfig(alpha=0.5, threshold_statistic="mean_std"))
    scores = [1.0, 2.0, 3.0, 4.0]
    mu, sd = 2.5, math.sqrt(1.25)
    assert s.compute_threshold(scores) == pytest.approx(mu - 0.5 * sd)


def test_median_mad_threshold_matches_formula():
    s = AdaptiveScorer(ScoringConfig(alpha=1.0, threshold_statistic="median_mad"))
    scores = [1.0, 2.0, 3.0, 4.0, 100.0]  # median 3, MAD 1
    assert s.compute_threshold(scores) == pytest.approx(3.0 - 1.4826)


def test_outlier_drags_mean_std_bar_but_not_median_mad():
    # one clearly relevant doc + a tight cluster of noise
    scores = [9.0] + [-2.0, -2.1, -1.9, -2.2, -1.8, -2.0, -2.05]
    mean_std = AdaptiveScorer(ScoringConfig(alpha=0.5, threshold_statistic="mean_std"))
    robust = AdaptiveScorer(ScoringConfig(alpha=0.5, threshold_statistic="median_mad"))
    kept_ms, _ = mean_std.decide(scores)
    kept_rb, _ = robust.decide(scores)
    assert kept_ms[0] and kept_rb[0]
    assert sum(kept_ms) > 1  # mean/std bar sinks into the noise cluster
    assert sum(kept_rb) < sum(kept_ms)


def test_degenerate_scores_keep_min_keep():
    s = AdaptiveScorer(ScoringConfig(min_keep=2))
    kept, _ = s.decide([0.5, 0.5, 0.5])
    assert sum(kept) == 2


def test_max_keep_cap():
    s = AdaptiveScorer(ScoringConfig(alpha=5.0, max_keep=3, threshold_statistic="mean_std"))
    kept, _ = s.decide([float(i) for i in range(10)])
    assert sum(kept) == 3 and kept[-1]


# --------------------------------------------------------------------- intervals
def test_parse_dates():
    assert parse_year_or_date("1997") == 1997.0
    assert parse_year_or_date("May 1997") == pytest.approx(1997 + 4 / 12)
    assert parse_year_or_date("1997-07-01") == pytest.approx(1997.5)
    assert parse_year_or_date("present") is None
    assert parse_year_or_date("he may have left in 1997") == 1997.0


def test_parse_interval_variants():
    assert parse_interval("served from 1997 to 2009 .") == TemporalInterval(1997.0, 2009.0)
    assert parse_interval("between 2001 and 2005") == TemporalInterval(2001.0, 2005.0)
    assert parse_interval("since 2015 – present").end is None
    assert parse_interval("born in 1938").start == 1938.0
    assert parse_interval("no dates here").is_unbounded


def test_parse_question_time():
    iv, ref = parse_question_time("What was the position of X from May 1997 to May 2001?")
    assert iv.start == pytest.approx(1997 + 4 / 12) and iv.end == pytest.approx(2001 + 4 / 12)
    assert ref == pytest.approx((iv.start + iv.end) / 2)
    iv, ref = parse_question_time("Which team did X play for before Mar 2000?")
    assert iv.start is None and ref < 2000.2
    iv, ref = parse_question_time("Who led X in 2003?")
    assert iv == TemporalInterval(2003.0, 2004.0)


def test_interval_iou():
    a, b = TemporalInterval(2000, 2010), TemporalInterval(2005, 2015)
    assert a.iou(b) == pytest.approx(5 / 15)
    assert a.iou(TemporalInterval(2020, 2021)) == 0.0
    with pytest.raises(ValueError):
        TemporalInterval(2010, 2000)


# --------------------------------------------------------------------- posterior
def _obs(doc, claim, s, e, score=3.0):
    return DatedObservation(doc, claim, TemporalInterval(s, e), None, score)


def test_posterior_detects_change_point():
    eng = TimelinePosteriorEngine(grid_resolution=41, decay_half_life_years=1.0)
    post = eng.compute_posterior(
        ["Arlen", "Bexley"],
        [_obs("a", "Arlen was mayor", 2000, 2008), _obs("b", "Bexley was mayor", 2009, 2016)],
        TemporalInterval(2000, 2016),
    )
    assert post.argmax_at(post.nearest_index(2003))[0] == "Arlen"
    assert post.argmax_at(post.nearest_index(2013))[0] == "Bexley"
    assert len(post.change_points) == 1 and 2008 <= post.change_points[0] <= 2009.5
    for j in range(len(post.time_grid)):
        assert sum(post.probs[k][j] for k in range(2)) == pytest.approx(1.0)


def test_first_mention_attribution():
    eng = TimelinePosteriorEngine(grid_resolution=11)
    post = eng.compute_posterior(
        ["Arlen", "Bexley"], [_obs("b", "Bexley became mayor after defeating Arlen", 2009, 2016)],
        TemporalInterval(2009, 2016),
    )
    assert post.argmax_at(5)[0] == "Bexley"


# --------------------------------------------------------------------- conformal
def test_conformal_quantile():
    cal = ConformalTimelineCalibrator(target_coverage=0.8)
    q = cal.calibrate([i / 10 for i in range(10)])  # ceil(11*0.8)=9 -> 9th smallest
    assert q == pytest.approx(0.8)
    assert ConformalTimelineCalibrator(target_coverage=0.99).calibrate([0.1, 0.2]) == 1.0


def test_conformal_abstains_when_unresolved():
    eng = TimelinePosteriorEngine(grid_resolution=21)
    post = eng.compute_posterior(
        ["Xan", "Yor"], [_obs("a", "Xan held", 2000, 2010, 1.0), _obs("b", "Yor held", 2000, 2010, 1.0)],
        TemporalInterval(2000, 2010),
    )
    cal = ConformalTimelineCalibrator(default_qhat=0.3)
    assert cal.evaluate_decision(post, 2005).abstained
    assert not cal.evaluate_decision(post, 2005, abstain=False).abstained


# --------------------------------------------------------------------- metrics & stats
def test_answer_metrics():
    assert normalize_answer("The  Beatles!") == "beatles"
    assert f1_score("New York City", "New York") == pytest.approx(0.8)
    assert lenient_accuracy("He played for Pahang FA", "Pahang FA") == 1.0
    assert lenient_accuracy("Pahang", "Pahang FA") == 1.0
    assert lenient_accuracy("", "x") == 0.0


def test_auroc():
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1, 2], [3, 4]) == 0.0
    assert auroc([1, 1], [1, 1]) == 0.5


def test_mcnemar_exact_and_bootstrap():
    a = [True] * 10 + [False] * 10
    b = [False] * 10 + [False] * 10
    p, bb, c = mcnemar_exact(a, b)
    assert (bb, c) == (10, 0) and p == pytest.approx(2 / 2**10)
    mean, lo, hi = paired_bootstrap_ci([1.0] * 5, [0.0] * 5)
    assert mean == lo == hi == 1.0
    lo, hi = wilson_score_interval(50, 100)
    assert lo < 0.5 < hi


def test_risk_coverage():
    curve = compute_risk_coverage_curve([0.9, 0.8, 0.1], [True, True, False])
    assert curve[1]["risk"] == 0.0 and curve[2]["risk"] == pytest.approx(1 / 3)


def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  model: foo\n")
    cfg = ChronoRAGConfig.load(p, **{"scoring.alpha": 0.25})
    assert cfg.llm.model == "foo" and cfg.scoring.alpha == 0.25


def test_risk_control_bar():
    cal = ConformalTimelineCalibrator()
    conf = [0.95] * 40 + [0.5] * 40
    correct = [True] * 40 + [False] * 40
    bar = cal.calibrate_risk(conf, correct, delta=0.15)
    assert bar == 0.95  # answering the 0.5 group would push error to 50%
    assert cal.calibrate_risk([0.5] * 10, [False] * 10, delta=0.15) > 1.0
