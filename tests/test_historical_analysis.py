"""Correlations and rolling sensitivities (DESIGN.md §21 Phase 2, §17.1, §17.3).

Three things are worth testing here and one thing is not.

Worth testing: that a rolling window reads its own months and nothing else; that
an incomplete window is refused rather than fitted short; and that the §17.1
GICS-break flag actually fires. The last one needs care, because both breaks
fall in 2016 and 2018 while every window Phase 2 may estimate on ends in 2015
(§15). A flag that is `False` everywhere in production is indistinguishable from
a flag that is broken, so the logic is exercised against synthetic windows that
do span the break dates.

Not worth testing: the numerical value of a correlation. `np.corrcoef` is not
under test. What is under test is that the right columns are correlated with the
right columns, that the intervals are populated, and that momentum — a Forecast
Model feature — cannot get into either analysis (§6.1).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.features import momentum_column
from src.historical_analysis import (
    GICS_BREAKS,
    ROLLING_WINDOW_MONTHS,
    correlation_analysis,
    gics_breaks_frame,
    rolling_sensitivity,
    spanned_gics_break,
)

FAST_BOOT = 200
SHORT_WINDOW = 24


@pytest.fixture
def synthetic_panel(cfg):
    """A deterministic panel spanning 1999-2026, shaped like the real one.

    Reaches past 2015 on purpose: the GICS breaks live in 2016 and 2018, and no
    real panel this project may estimate on in Phase 2 gets there. The data is
    random, so no locked-window observation is being read — only the calendar is.
    """
    rng = np.random.default_rng(4242)
    index = pd.date_range("1999-01-31", "2026-06-30", freq="ME")
    n = len(index)

    frame = pd.DataFrame(index=index)
    frame["d_2y_bp"] = rng.normal(0, 25, n)
    frame["d_slope_bp"] = rng.normal(0, 20, n)
    frame["d_credit_bp"] = rng.normal(0, 8, n)
    frame["oil_ret"] = rng.normal(0, 0.09, n)
    frame[f"r_{cfg.benchmark}"] = rng.normal(0.005, 0.04, n)
    for sector in cfg.sectors:
        frame[f"rrel_{sector}"] = (
            0.0004 * frame["d_2y_bp"] + rng.normal(0, 0.03, n)
        )
        frame[f"r_{sector}"] = frame[f"rrel_{sector}"] + frame[f"r_{cfg.benchmark}"]
    return frame


# --------------------------------------------------------------------------
# Correlations
# --------------------------------------------------------------------------


def test_correlation_analysis_covers_the_three_blocks(pretest_panel, cfg):
    correlations = correlation_analysis(pretest_panel, cfg, n_boot=FAST_BOOT)
    assert set(correlations.block) == {"feature_feature", "feature_sector", "sector_sector"}

    # Five feature columns (four §5 features plus derived d_10y_bp) give 10
    # unordered pairs; nine sectors give 36; each feature meets nine sectors plus
    # the benchmark.
    counts = correlations.groupby("block").size()
    assert counts["feature_feature"] == 10
    assert counts["sector_sector"] == 36
    assert counts["feature_sector"] == 5 * (len(cfg.sectors) + 1)


def test_every_correlation_carries_an_interval_containing_it(pretest_panel, cfg):
    correlations = correlation_analysis(pretest_panel, cfg, n_boot=FAST_BOOT)

    assert correlations[["correlation", "ci_lower", "ci_upper"]].notna().all().all()
    assert (correlations.ci_lower <= correlations.correlation + 1e-9).all()
    assert (correlations.correlation <= correlations.ci_upper + 1e-9).all()
    assert correlations.correlation.between(-1.0, 1.0).all()


def test_no_variable_is_correlated_with_itself_and_no_pair_is_reported_twice(pretest_panel, cfg):
    """A symmetric block reported in full would double every number and add ones."""
    correlations = correlation_analysis(pretest_panel, cfg, n_boot=FAST_BOOT)
    symmetric = correlations[correlations.block.isin(["feature_feature", "sector_sector"])]

    assert (symmetric.left != symmetric.right).all()
    pairs = {frozenset((row.left, row.right)) for row in symmetric.itertuples()}
    assert len(pairs) == len(symmetric)


def test_the_derived_ten_year_change_is_the_sum_of_the_two_rate_features(pretest_panel, cfg):
    """`d_10y_bp = d_2y_bp + d_slope_bp` exactly, because `10Y = 2Y + Slope` (§5).

    The §4.2 diagnostic is only meaningful if the thing called Δ10Y is Δ10Y.
    """
    correlations = correlation_analysis(pretest_panel, cfg, n_boot=FAST_BOOT)
    derived = pretest_panel.d_2y_bp + pretest_panel.d_slope_bp

    reference = pretest_panel[["d_credit_bp"]].assign(d_10y_bp=derived).dropna()
    expected = reference.d_credit_bp.corr(reference.d_10y_bp)

    row = correlations[
        (correlations.left == "d_credit_bp") & (correlations.right == "d_10y_bp")
    ].iloc[0]
    assert row.correlation == pytest.approx(expected, abs=1e-9)


def test_correlations_read_only_their_own_period(pretest_panel, cfg):
    baseline = correlation_analysis(pretest_panel, cfg, "development", n_boot=FAST_BOOT)

    tampered = pretest_panel.copy()
    _, dev_end = cfg.period_bounds("development")
    numeric = tampered.select_dtypes(include=[np.number]).columns
    tampered.loc[tampered.index > dev_end, numeric] *= -4.0

    perturbed = correlation_analysis(tampered, cfg, "development", n_boot=FAST_BOOT)
    pd.testing.assert_frame_equal(baseline, perturbed)


def test_correlation_analysis_refuses_momentum(pretest_panel, cfg):
    """§6.1: a contemporaneous analysis never sees a Forecast Model feature."""
    contaminated = replace(
        cfg, sensitivity_features=[*cfg.sensitivity_features, momentum_column("XLE", 3)]
    )
    with pytest.raises(ValueError, match="momentum"):
        correlation_analysis(pretest_panel, contaminated, n_boot=FAST_BOOT)


# --------------------------------------------------------------------------
# Rolling sensitivity
# --------------------------------------------------------------------------


def test_each_window_is_exactly_the_configured_length(pretest_panel, cfg):
    rolling = rolling_sensitivity(
        pretest_panel, cfg, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
    )
    assert (rolling.windows.n_months == SHORT_WINDOW).all()
    assert (rolling.coefficients.n_obs == SHORT_WINDOW).all()

    months = (
        rolling.windows.window_end.dt.to_period("M").astype(int)
        - rolling.windows.window_start.dt.to_period("M").astype(int)
    )
    assert (months == SHORT_WINDOW - 1).all()


def test_windows_are_labelled_by_their_end_month_and_are_ordered(pretest_panel, cfg):
    rolling = rolling_sensitivity(
        pretest_panel, cfg, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
    )
    windows = rolling.windows
    assert windows.window_end.is_monotonic_increasing
    assert (windows.window_start < windows.window_end).all()


def test_an_incomplete_window_is_skipped_not_fitted_on_fewer_months(pretest_panel, cfg):
    """A 60-month coefficient estimated on 41 months is a different statistic.

    The negative case for the `fitted` flag: blank a month, and the windows
    containing it must disappear from the coefficient table entirely rather than
    reappear with a smaller `n_obs`.
    """
    tampered = pretest_panel.copy()
    victim = tampered.index[80]
    tampered.loc[victim, "d_2y_bp"] = np.nan

    rolling = rolling_sensitivity(
        tampered, cfg, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
    )
    affected = rolling.windows[
        (rolling.windows.window_start <= victim) & (victim <= rolling.windows.window_end)
    ]

    assert len(affected) == SHORT_WINDOW
    assert not affected.fitted.any()
    assert (affected.n_complete == SHORT_WINDOW - 1).all()

    fitted_ends = set(rolling.coefficients.window_end)
    assert fitted_ends.isdisjoint(set(affected.window_end))
    assert (rolling.coefficients.n_obs == SHORT_WINDOW).all()


def test_a_window_reads_only_its_own_months(pretest_panel, cfg):
    """Rewrite everything outside one window; that window's coefficients are identical.

    The rolling analogue of §16.1 item 3. A rolling estimator that leaks is the
    quietest kind of bug in this project — the chart still looks plausible.
    """
    baseline = rolling_sensitivity(
        pretest_panel, cfg, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
    )
    target = baseline.windows[baseline.windows.fitted].iloc[10]

    tampered = pretest_panel.copy()
    numeric = tampered.select_dtypes(include=[np.number]).columns
    outside = (tampered.index < target.window_start) | (tampered.index > target.window_end)
    tampered.loc[outside, numeric] *= -6.0

    perturbed = rolling_sensitivity(
        tampered, cfg, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
    )

    def window_rows(rolling):
        rows = rolling.coefficients
        return (
            rows[rows.window_end == target.window_end]
            .sort_values(["sector", "feature"])
            .reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(window_rows(baseline), window_rows(perturbed))


def test_rolling_coefficients_match_a_direct_fit_on_the_same_months(pretest_panel, cfg):
    """One window, refitted by hand, must reproduce the stored coefficients."""
    import statsmodels.api as sm

    rolling = rolling_sensitivity(
        pretest_panel, cfg, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
    )
    target = rolling.windows[rolling.windows.fitted].iloc[5]
    slice_ = pretest_panel.loc[target.window_start : target.window_end]

    x = sm.add_constant(slice_[cfg.sensitivity_features], has_constant="add")
    fit = sm.OLS(slice_["rrel_XLU"], x).fit(cov_type="HC3")

    stored = rolling.coefficients[
        (rolling.coefficients.window_end == target.window_end)
        & (rolling.coefficients.sector == "XLU")
    ].set_index("feature")

    for feature in cfg.sensitivity_features:
        assert stored.loc[feature, "beta_relative"] == pytest.approx(fit.params[feature])
        assert stored.loc[feature, "t_hc3"] == pytest.approx(fit.tvalues[feature])
        assert stored.loc[feature, "se_hc3"] == pytest.approx(fit.bse[feature])


def test_every_rolling_coefficient_carries_an_interval(pretest_panel, cfg):
    rolling = rolling_sensitivity(
        pretest_panel, cfg, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
    )
    coefficients = rolling.coefficients

    assert coefficients[["ci_lower", "ci_upper"]].notna().all().all()
    assert (coefficients.ci_lower <= coefficients.ci_upper).all()


def test_rolling_refuses_a_window_too_short_to_fit(pretest_panel, cfg):
    with pytest.raises(ValueError, match="too short"):
        rolling_sensitivity(pretest_panel, cfg, window_months=5, n_boot=FAST_BOOT)


def test_rolling_refuses_momentum(pretest_panel, cfg):
    contaminated = replace(
        cfg, sensitivity_features=[*cfg.sensitivity_features, momentum_column("XLK", 3)]
    )
    with pytest.raises(ValueError, match="momentum"):
        rolling_sensitivity(
            pretest_panel, contaminated, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
        )


def test_rolling_default_window_is_the_locked_estimation_length(cfg):
    """§7.3's 60 months. Changing it is a design change, not a tuning knob."""
    assert ROLLING_WINDOW_MONTHS == 60


# --------------------------------------------------------------------------
# §17.1 GICS structural breaks
# --------------------------------------------------------------------------


def test_both_documented_breaks_are_present_with_the_dates_section_17_1_states():
    breaks = {b["ticker"]: b["date"] for b in GICS_BREAKS}
    assert breaks == {
        "XLF": pd.Timestamp("2016-09-30"),
        "XLK": pd.Timestamp("2018-09-30"),
    }
    assert set(gics_breaks_frame().columns) >= {"ticker", "date", "change", "consequence"}


def test_a_window_containing_a_break_is_flagged_for_that_ticker_only():
    """The flag fires, and it fires for the right sector.

    A break is a property of one ETF's constituents. Flagging every sector in a
    window that spans September 2016 would put a warning on XLE's rate
    coefficient, which nothing happened to.
    """
    spanning = (pd.Timestamp("2013-01-31"), pd.Timestamp("2017-12-31"))

    assert spanned_gics_break("XLF", *spanning) == pd.Timestamp("2016-09-30")
    assert spanned_gics_break("XLK", *spanning) is None  # 2018 break is later
    assert spanned_gics_break("XLE", *spanning) is None


def test_a_window_that_ends_before_a_break_is_not_flagged():
    """The negative case. Every Phase 2 window is of this kind (§15)."""
    assert spanned_gics_break("XLF", pd.Timestamp("2011-01-31"), pd.Timestamp("2015-12-31")) is None
    assert spanned_gics_break("XLK", pd.Timestamp("2011-01-31"), pd.Timestamp("2015-12-31")) is None


def test_a_window_starting_after_a_break_is_not_flagged():
    """Post-break windows are clean — the basket is consistent throughout them."""
    assert spanned_gics_break("XLF", pd.Timestamp("2016-10-31"), pd.Timestamp("2021-10-31")) is None
    assert spanned_gics_break("XLK", pd.Timestamp("2018-10-31"), pd.Timestamp("2023-10-31")) is None


def test_a_break_on_the_window_boundary_counts_as_inside():
    """Inclusive on both ends: the break month's return is in the fit either way."""
    date = pd.Timestamp("2016-09-30")
    assert spanned_gics_break("XLF", date, pd.Timestamp("2021-09-30")) == date
    assert spanned_gics_break("XLF", pd.Timestamp("2011-09-30"), date) == date


def test_break_flags_reach_the_coefficient_table_when_a_window_spans_one(synthetic_panel, cfg):
    """End to end on synthetic data, because no real Phase 2 window gets to 2016.

    §17.1 requires the break to be annotated on every rolling-coefficient chart.
    That annotation is driven by this column, so the column has to be shown to
    work somewhere — otherwise Phase 6 inherits an untested `False`.
    """
    rolling = rolling_sensitivity(
        synthetic_panel, cfg, period_name="test", window_months=ROLLING_WINDOW_MONTHS,
        n_boot=FAST_BOOT,
    )
    flagged = rolling.coefficients[rolling.coefficients.spans_gics_break]

    assert len(flagged) > 0
    assert set(flagged.sector) == {"XLF", "XLK"}
    for row in flagged.itertuples():
        assert row.window_start <= row.gics_break_date <= row.window_end


def test_no_phase_2_window_spans_a_break(pretest_panel, cfg):
    """Stated as an assertion so the zero in the Phase 2 output is explained.

    Both §17.1 breaks postdate the pre-test window, so every flag here is
    `False` *because of the calendar*, not because the flag never fires — which
    the synthetic test above establishes separately.
    """
    rolling = rolling_sensitivity(
        pretest_panel, cfg, window_months=SHORT_WINDOW, n_boot=FAST_BOOT
    )
    assert not rolling.coefficients.spans_gics_break.any()
    assert rolling.coefficients.window_end.max() < min(b["date"] for b in GICS_BREAKS)
