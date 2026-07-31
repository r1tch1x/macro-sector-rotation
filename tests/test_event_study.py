"""Event-study correctness (DESIGN.md §13.1).

§13.1 rests on one requirement — *"Percentile definition must use an expanding
window"* — and a requirement is only real if something fails when it is dropped.
So most of this file is negative cases: each test that asserts the expanding
window works is paired with one showing the full-sample alternative gives a
different, contaminated answer. A label that comes out the same either way
proves nothing about which definition produced it.

The other half is boundary discipline. An event at month `t` is scored on month
`t+1`, so the last month of a period reaches past its own boundary for an
outcome. In this project the boundary is 2015-12-31 and the far side is the
locked test window (§15), which makes an off-by-one here a look-ahead leak
rather than a cosmetic issue.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.event_study import (
    EVENT_CATEGORIES,
    LOWER_DECILE,
    MIN_HISTORY_MONTHS,
    UPPER_DECILE,
    event_labels,
    event_study,
    expanding_percentile_rank,
    expanding_threshold,
)

FAST_BOOT = 200


# --------------------------------------------------------------------------
# Expanding-window percentiles
# --------------------------------------------------------------------------


def test_rank_is_the_share_of_history_at_or_below_each_value():
    """The definition, checked by hand on a monotone series."""
    series = pd.Series([10.0, 20.0, 30.0, 40.0], index=pd.date_range("2020-01-31", periods=4, freq="ME"))
    ranks = expanding_percentile_rank(series, min_history=1)

    # A rising series: every value is the largest seen so far.
    np.testing.assert_allclose(ranks.to_numpy(), [1.0, 1.0, 1.0, 1.0])

    falling = pd.Series(series.to_numpy()[::-1], index=series.index)
    ranks = expanding_percentile_rank(falling, min_history=1)
    # A falling series: every value is the smallest so far, so rank = 1/n.
    np.testing.assert_allclose(ranks.to_numpy(), [1.0, 0.5, 1 / 3, 0.25])


def test_rank_is_nan_until_min_history_is_reached():
    """A percentile of eleven observations is not a percentile."""
    series = pd.Series(np.arange(10.0), index=pd.date_range("2020-01-31", periods=10, freq="ME"))
    ranks = expanding_percentile_rank(series, min_history=6)

    assert ranks.iloc[:5].isna().all()
    assert ranks.iloc[5:].notna().all()


def test_missing_months_are_skipped_not_counted_as_observations():
    """A `NaN` month has no rank and does not inflate the denominator.

    §4.3 keeps a macro-incomplete month in the index with `NaN` features. If the
    rank counted those rows, every threshold would be computed against a history
    partly made of holes.
    """
    values = [1.0, np.nan, 2.0, 3.0]
    series = pd.Series(values, index=pd.date_range("2020-01-31", periods=4, freq="ME"))
    ranks = expanding_percentile_rank(series, min_history=1)

    assert pd.isna(ranks.iloc[1])
    # Third observed value, largest of the three actually observed.
    assert ranks.iloc[3] == pytest.approx(1.0)
    assert ranks.iloc[2] == pytest.approx(1.0)


def test_rank_ignores_everything_after_the_month_it_labels():
    """§13.1's requirement, stated directly: rewrite the future, ranks are unchanged."""
    rng = np.random.default_rng(11)
    index = pd.date_range("2000-01-31", periods=120, freq="ME")
    series = pd.Series(rng.normal(0, 25, 120), index=index)
    cutoff = index[60]

    baseline = expanding_percentile_rank(series, min_history=MIN_HISTORY_MONTHS)
    tampered = series.copy()
    tampered.loc[tampered.index > cutoff] = 1_000.0
    perturbed = expanding_percentile_rank(tampered, min_history=MIN_HISTORY_MONTHS)

    pd.testing.assert_series_equal(baseline.loc[:cutoff], perturbed.loc[:cutoff])


def test_full_sample_percentiles_would_have_labelled_different_months():
    """The negative case that makes the expanding window load-bearing.

    Constructed to mirror the real failure mode: a series whose extremes all
    arrive early. Full-sample ranking labels the *late* moderate months as
    unremarkable and rewrites the early ones' standing using knowledge that did
    not exist yet. If both definitions agreed, §13.1's requirement would be
    decoration.
    """
    index = pd.date_range("2000-01-31", periods=120, freq="ME")
    values = np.concatenate([np.linspace(0, 100, 60), np.linspace(0, 10, 60)])
    series = pd.Series(values, index=index)

    expanding = expanding_percentile_rank(series, min_history=1)
    full_sample = series.rank(pct=True)

    assert not np.allclose(expanding.to_numpy(), full_sample.to_numpy())
    # The concrete difference: late months look far more extreme in expanding
    # terms, because they are only ever compared against the history to date.
    assert expanding.iloc[-1] < full_sample.iloc[59]


def test_threshold_tracks_the_expanding_history(cfg, pretest_panel):
    """The reported decile boundary is the expanding quantile, not a constant."""
    threshold = expanding_threshold(pretest_panel["d_2y_bp"], UPPER_DECILE, MIN_HISTORY_MONTHS)
    observed = threshold.dropna()

    assert len(observed) > 0
    assert observed.nunique() > 1, "A boundary that never moves is a full-sample threshold."


# --------------------------------------------------------------------------
# Labelling
# --------------------------------------------------------------------------


def test_all_eight_section_13_1_categories_are_defined():
    """Both tails of each of the four features (§13.1)."""
    assert len(EVENT_CATEGORIES) == 8
    assert {c["feature"] for c in EVENT_CATEGORIES} == {
        "d_2y_bp", "d_slope_bp", "d_credit_bp", "oil_ret",
    }
    for feature in {c["feature"] for c in EVENT_CATEGORIES}:
        tails = {c["direction"] for c in EVENT_CATEGORIES if c["feature"] == feature}
        assert tails == {"upper", "lower"}


def test_labelled_months_sit_in_the_tail_they_claim(pretest_panel, cfg):
    """Every flagged month's own reported rank must satisfy its category's rule."""
    labels = event_labels(pretest_panel, cfg, "development_plus_validation")
    assert len(labels) > 0

    upper = labels[labels.direction == "upper"]
    lower = labels[labels.direction == "lower"]
    assert (upper.expanding_pctile >= UPPER_DECILE).all()
    assert (lower.expanding_pctile <= LOWER_DECILE).all()


def test_no_month_is_labelled_before_min_history(pretest_panel, cfg):
    labels = event_labels(pretest_panel, cfg, "development_plus_validation")
    start, _ = cfg.period_bounds("development_plus_validation")

    earliest = pretest_panel.loc[start:].index[MIN_HISTORY_MONTHS - 1]
    assert labels.month.min() >= earliest


def test_the_final_month_of_a_period_is_never_an_event(pretest_panel, cfg):
    """Its outcome month lies outside the period — in this project, in the locked window.

    Without this rule the fixture's last month, 2015-12, would be scored on
    2016-01. That is one month of the locked test period entering a Phase 2
    artifact (§15), which is exactly the kind of leak that is invisible in the
    output it produces.
    """
    labels = event_labels(pretest_panel, cfg, "development_plus_validation")
    _, end = cfg.period_bounds("development_plus_validation")

    last_month = pretest_panel.loc[:end].index.max()
    assert last_month not in set(labels.month)
    assert labels.outcome_month.max() <= last_month


def test_outcome_month_is_the_month_after_the_event(pretest_panel, cfg):
    """`t+1`, not `t`, and not `t+2`."""
    labels = event_labels(pretest_panel, cfg, "development_plus_validation")
    months = pretest_panel.index

    for _, row in labels.head(40).iterrows():
        assert row.outcome_month == months[months.get_loc(row.month) + 1]


def test_labels_never_read_a_month_outside_the_period(pretest_panel, cfg):
    """Period isolation: history from before the period must not set the thresholds."""
    baseline = event_labels(pretest_panel, cfg, "development")

    tampered = pretest_panel.copy()
    _, dev_end = cfg.period_bounds("development")
    numeric = tampered.select_dtypes(include=[np.number]).columns
    tampered.loc[tampered.index > dev_end, numeric] *= -13.0

    perturbed = event_labels(tampered, cfg, "development")
    pd.testing.assert_frame_equal(baseline, perturbed)


# --------------------------------------------------------------------------
# The study itself
# --------------------------------------------------------------------------


def test_event_study_reports_every_category_for_every_sector(pretest_panel, cfg):
    events = event_study(pretest_panel, cfg, "development_plus_validation", n_boot=FAST_BOOT)

    assert len(events) == len(EVENT_CATEGORIES) * len(cfg.sectors)
    assert set(events.category) == {c["name"] for c in EVENT_CATEGORIES}
    assert (events.percentile_window == "expanding").all()


def test_every_reported_statistic_carries_an_interval(pretest_panel, cfg):
    """CLAUDE.md's rule: a bare point estimate does not enter an output file."""
    events = event_study(pretest_panel, cfg, "development_plus_validation", n_boot=FAST_BOOT)
    populated = events[events.n_events >= 2]
    assert len(populated) > 0

    for statistic in ("mean_next_rrel", "median_next_rrel", "share_positive"):
        assert populated[f"{statistic}_ci_lower"].notna().all()
        assert populated[f"{statistic}_ci_upper"].notna().all()
        assert (populated[f"{statistic}_ci_lower"] <= populated[f"{statistic}_ci_upper"]).all()


def test_statistics_match_a_direct_computation_on_the_flagged_months(pretest_panel, cfg):
    """The reported mean really is the mean of the next-month returns of those months."""
    period = "development_plus_validation"
    labels = event_labels(pretest_panel, cfg, period)
    events = event_study(pretest_panel, cfg, period, n_boot=FAST_BOOT)

    category = "credit_widening"
    months = pd.DatetimeIndex(labels.loc[labels.category == category, "month"])
    window = pretest_panel.loc[cfg.period_bounds(period)[0] : cfg.period_bounds(period)[1]]
    outcomes = window[[f"rrel_{s}" for s in cfg.sectors]].shift(-1).loc[months].dropna()

    for sector in cfg.sectors:
        row = events[(events.category == category) & (events.sector == sector)].iloc[0]
        assert row.n_events == len(outcomes)
        assert row.mean_next_rrel == pytest.approx(outcomes[f"rrel_{sector}"].mean())
        assert row.median_next_rrel == pytest.approx(outcomes[f"rrel_{sector}"].median())
        assert row.share_positive == pytest.approx((outcomes[f"rrel_{sector}"] > 0).mean())


def test_share_positive_is_a_proportion(pretest_panel, cfg):
    events = event_study(pretest_panel, cfg, "development_plus_validation", n_boot=FAST_BOOT)
    populated = events[events.n_events > 0]
    assert populated.share_positive.between(0.0, 1.0).all()


def test_a_category_with_too_few_events_reports_empty_intervals_not_false_precision(cfg, pretest_panel):
    """One event has no sampling distribution, so it gets no interval.

    The point estimate still appears — a single observation is a fact — but the
    interval columns stay empty rather than collapsing to a zero-width band that
    would read as certainty.
    """
    from src.event_study import _statistics_with_intervals

    single = pretest_panel[[f"rrel_{s}" for s in cfg.sectors]].dropna().head(1)
    statistics = _statistics_with_intervals(single, cfg, n_boot=FAST_BOOT)

    assert np.isfinite(statistics["mean_next_rrel"]).all()
    assert np.isnan(statistics["mean_next_rrel_ci_lower"]).all()
    assert np.isnan(statistics["mean_next_rrel_ci_upper"]).all()


def test_event_study_uses_no_month_outside_its_period(pretest_panel, cfg):
    """Rewriting the months after the period cannot move a single statistic."""
    baseline = event_study(pretest_panel, cfg, "development", n_boot=FAST_BOOT)

    tampered = pretest_panel.copy()
    _, dev_end = cfg.period_bounds("development")
    numeric = tampered.select_dtypes(include=[np.number]).columns
    tampered.loc[tampered.index > dev_end, numeric] *= 9.0

    perturbed = event_study(tampered, cfg, "development", n_boot=FAST_BOOT)
    pd.testing.assert_frame_equal(baseline, perturbed)
