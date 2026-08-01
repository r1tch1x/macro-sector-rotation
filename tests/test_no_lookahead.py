"""Look-ahead protections (DESIGN.md §16.1).

Look-ahead bias is the cardinal sin (§1): it makes results look excellent and be
worthless. §16.1 lists eight protections. Five have a subject in the code as it
stands at the end of Phase 1 and are asserted here. Three are defined over
machinery that does not exist yet — predictions, portfolio weights, transaction
costs, rolling hedge betas — and are declared below as skips naming the phase
that unblocks them, so the obligation is visible in the test output rather than
remembered.

    §16.1 item                                    status at Phase 4
    1  future perturbation                        LIVE (panel, sensitivity fit,
                                                   rolling fit, event labels,
                                                   walk-forward predictions,
                                                   portfolio weights)
    2  training-window standardization only       LIVE (fit-window mu/sigma, and
                                                   the rolling standardizer)
    3  training window precedes predicted month   LIVE (t -> t+1 walk-forward),
                                                   plus period isolation and
                                                   event t scored on t+1
    4  weights fixed before realized returns      LIVE (ranking-implied and
                                                   carried portfolio weights)
    5  costs charged whenever weights change      LIVE (turnover, both directions)
    6  missing month-ends handled per §4.3        LIVE
    7  momentum at t uses returns through t       LIVE
    8  rolling hedge beta uses trailing data      LIVE (tests/
                                                   test_risk_decomposition.py)

**All eight are asserted as of Phase 4.** CLAUDE.md requires new estimation code
to ship with a test in this file, and the pending items were removed by the
phases that wrote the code they describe rather than by a later cleanup pass.
Items 5 and 8 have their behavioural home in `test_backtest.py` and
`test_risk_decomposition.py`; what is stated here is the leak-freedom and the
status table itself, which `test_every_section_16_1_item_is_accounted_for`
asserts is complete.

Phase 2 added three estimators, and each one is a fresh way to leak. A rolling
window can read past its own edges; an expanding percentile can rank a month
against months that had not happened; an event study can score month `t` on a
return from beyond the period boundary — which here means from inside the locked
test window (§15). All three appear below. Their behavioural coverage lives in
`test_historical_analysis.py`, `test_event_study.py` and
`test_stress_scenarios.py`; what is asserted here is only the leak-freedom.

Phase 3 adds the estimator §16.1 was written for. The Forecast Model is the only
thing in this project that predicts, so items 1, 2 and 3 finally have the subject
they describe — and it is the subject where a leak would be most rewarding and
least visible, because a walk-forward that trains on `(X_t, y_t+1)` instead of
`(X_t-1, y_t)` differs by one index and produces a backtest that looks excellent
and is worthless (§1). Behavioural coverage is in `test_forecast_model.py`; what
is here is leak-freedom.

Phase 4 closes the last three. A carried portfolio weight can depend on the
return it is about to earn; a cost can fail to be charged when a book turns over;
and a hedge ratio can be sized using the very month it hedges — the last being
the most tempting, because §10.5's hedged-versus-unhedged comparison is one of
the project's headline exhibits and a look-ahead hedge would make it look better
than any achievable one.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.event_study import MIN_HISTORY_MONTHS, event_labels, expanding_percentile_rank
from src.features import (
    MOMENTUM_LOCKED_LOOKBACK,
    align_macro_to_anchors,
    build_momentum,
    build_panel,
    momentum_column,
)
from src.forecast_model import (
    FORECAST_FEATURES,
    MACRO_FEATURES,
    ForecastSpec,
    configuration_grid,
    walk_forward,
)
from src.backtest import (
    absolute_return_frame,
    backtest_predictions,
    risk_free_series,
)
from src.costs import CostModel
from src.historical_analysis import rolling_sensitivity
from src.portfolio import LOCKED_BREADTH
from src.ranking import rank_predictions, select_breadth
from src.risk_decomposition import trailing_beta
from src.sensitivity_model import fit_sensitivity
from src.stress_scenarios import STRESS_SCENARIOS, realized_rotation

# Reasons for the three protections whose subject is not built yet. Each names
# the module §19 assigns it to, so the skip is a work item and not an excuse.
PENDING_PHASE_3 = "Phase 3 (src/forecast_model.py): no predictions exist yet"
PENDING_PHASE_4_PORTFOLIO = "Phase 4 (src/portfolio.py, src/backtest.py): no weights exist yet"
PENDING_PHASE_4_COSTS = "Phase 4 (src/costs.py): no cost model exists yet"
PENDING_PHASE_4_BETA = "Phase 4 (src/risk_decomposition.py): no rolling hedge beta exists yet"

# A small bootstrap: these tests read coefficients and t-statistics, never
# intervals, and 10,000 replications per fit would dominate the suite's runtime.
FAST_BOOT = 25


@pytest.fixture
def synthetic_raw(cfg):
    """Three years of deterministic synthetic daily prices and macro levels.

    Synthetic rather than snapshot-based so the perturbation tests run on a
    fresh clone with no `data/raw/`, and so "the future" can be rewritten
    wholesale without touching an immutable snapshot.
    """
    rng = np.random.default_rng(20260730)
    days = pd.date_range("2018-01-01", "2020-12-31", freq="B")
    n = len(days)

    prices = pd.DataFrame(
        {t: 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, n))) for t in cfg.all_tickers},
        index=days,
    )
    prices.index.name = "date"

    macro = pd.DataFrame(
        {
            "DGS2": 2.0 + np.cumsum(rng.normal(0, 0.02, n)),
            "DGS10": 3.0 + np.cumsum(rng.normal(0, 0.02, n)),
            "DBAA": 5.0 + np.cumsum(rng.normal(0, 0.01, n)),
            "DAAA": 4.0 + np.cumsum(rng.normal(0, 0.01, n)),
            "DCOILWTICO": 60 * np.exp(np.cumsum(rng.normal(0, 0.02, n))),
            "DGS3MO": 1.5 + np.cumsum(rng.normal(0, 0.02, n)),
        },
        index=days,
    )
    macro.index.name = "date"
    return prices, macro


# --------------------------------------------------------------------------
# §16.1 item 1 — future perturbation. The most important test in the project.
# --------------------------------------------------------------------------


def test_future_prices_cannot_change_any_earlier_panel_value(synthetic_raw, cfg):
    """Rewrite every price after T; every panel value at or before T must be identical.

    This is the whole-pipeline version of the check `test_features.py` runs on
    the feature block alone: anchors, returns, relative returns, macro levels,
    the four contemporaneous features and all 36 momentum columns at once.
    """
    prices, macro = synthetic_raw
    cutoff = pd.Timestamp("2019-06-30")

    baseline = build_panel(prices, macro, cfg, {}).monthly

    tampered = prices.copy()
    tampered.loc[tampered.index > cutoff] *= 4.2
    perturbed = build_panel(tampered, macro, cfg, {}).monthly

    pd.testing.assert_frame_equal(baseline.loc[:cutoff], perturbed.loc[:cutoff])

    # The perturbation must actually have done something, or the test proves
    # nothing at all — the commonest way a leak test passes silently.
    assert not baseline.loc[cutoff:].equals(perturbed.loc[cutoff:])


def test_future_macro_cannot_change_any_earlier_panel_value(synthetic_raw, cfg):
    """Same check on the macro side, where the 7-day lookback lives (§4.3)."""
    prices, macro = synthetic_raw
    cutoff = pd.Timestamp("2019-06-30")

    baseline = build_panel(prices, macro, cfg, {}).monthly

    tampered = macro.copy()
    tampered.loc[tampered.index > cutoff] += 3.5
    perturbed = build_panel(prices, tampered, cfg, {}).monthly

    pd.testing.assert_frame_equal(baseline.loc[:cutoff], perturbed.loc[:cutoff])
    assert not baseline.loc[cutoff:].equals(perturbed.loc[cutoff:])


def test_future_data_cannot_change_fitted_sensitivity_coefficients(pretest_panel, cfg):
    """The §16.1 item 1 clause that *does* have a subject at Phase 1.

    §16.1 states it over predictions and portfolio weights, which are Phase 3
    and Phase 4. The estimation output that exists today is the sensitivity
    coefficient set, and it must obey the same rule: rewriting every month after
    the fit window cannot move a single fitted number.
    """
    _, fit_end = cfg.period_bounds("development")
    baseline = fit_sensitivity(pretest_panel, cfg, "development", n_boot=FAST_BOOT)

    tampered = pretest_panel.copy()
    numeric = tampered.select_dtypes(include=[np.number]).columns
    tampered.loc[tampered.index > fit_end, numeric] *= -7.3

    perturbed = fit_sensitivity(tampered, cfg, "development", n_boot=FAST_BOOT)

    pd.testing.assert_frame_equal(baseline.coefficients, perturbed.coefficients)
    pd.testing.assert_frame_equal(baseline.joint_tests, perturbed.joint_tests)
    assert baseline.n_obs == perturbed.n_obs


def test_future_data_cannot_change_any_earlier_prediction(pretest_panel, cfg):
    """§16.1 item 1 on the Forecast Model — the form §16.1 was actually written for.

    Rewrite every panel value after a cutoff and refit the whole walk-forward.
    Every prediction for a target month at or before the cutoff must be
    bit-identical, because each was produced from a training window and a
    conditioning month that both lie strictly before it.

    Run for all three models: the pooled variant has its own way to leak that the
    per-sector ones do not, since it pools across sectors and demeans within
    months, and a demeaning that reached across the window edge would be
    invisible in any single sector's coefficients.
    """
    cutoff = pd.Timestamp("2010-06-30")

    for model in ("ols", "ridge", "pooled_ridge"):
        spec = ForecastSpec(60, model)
        baseline = walk_forward(pretest_panel, cfg, spec).predictions

        tampered = pretest_panel.copy()
        numeric = tampered.select_dtypes(include=[np.number]).columns
        tampered.loc[tampered.index > cutoff, numeric] *= -6.1
        perturbed = walk_forward(tampered, cfg, spec).predictions

        def before(frame):
            return (
                frame[frame.month <= cutoff]
                .sort_values(["month", "sector"])
                .reset_index(drop=True)["predicted"]
            )

        pd.testing.assert_series_equal(
            before(baseline), before(perturbed), obj=f"{model} predictions through {cutoff.date()}"
        )

        # The perturbation must bite after the cutoff, or this proves nothing.
        after = perturbed[perturbed.month > cutoff].predicted.to_numpy()
        assert not np.allclose(after, baseline[baseline.month > cutoff].predicted.to_numpy())


def test_a_prediction_never_sees_the_return_it_is_predicting(pretest_panel, cfg):
    """The one-index error that §16.1 item 3 exists to catch, stated directly.

    Training on `(X_t, y_t+1)` rather than `(X_t-1, y_t)` differs by a single
    index and would make month `t+1`'s own return part of the fit that predicts
    it. So: rewrite the *targets only*, from a cutoff month onward. Every
    prediction for those months must be unchanged — only `realized`, which is
    scoring data and never enters a fit, may move.
    """
    cutoff = pd.Timestamp("2010-06-30")
    spec = ForecastSpec(60, "ols")
    baseline = walk_forward(pretest_panel, cfg, spec).predictions

    tampered = pretest_panel.copy()
    targets = [f"rrel_{s}" for s in cfg.sectors]
    tampered.loc[tampered.index >= cutoff, targets] += 0.5
    perturbed = walk_forward(tampered, cfg, spec).predictions

    changed = perturbed[perturbed.month == cutoff]
    unchanged = baseline[baseline.month == cutoff]

    np.testing.assert_allclose(
        changed.predicted.to_numpy(), unchanged.predicted.to_numpy(), rtol=1e-12
    )
    # And the tampering did land: the realized column moved by the full amount.
    np.testing.assert_allclose(
        changed.realized.to_numpy() - unchanged.realized.to_numpy(), 0.5, rtol=1e-9
    )


def test_the_training_window_ends_before_the_month_being_predicted(pretest_panel, cfg):
    """§16.1 item 3 as a property of every row the walk-forward emits.

    The newest training pair is conditioned on `t-1` and scored on `t`, so its
    latest observed month is the as-of month — strictly earlier than the target.
    """
    for spec in configuration_grid():
        predictions = walk_forward(pretest_panel, cfg, spec).predictions
        assert (predictions.train_last_target == predictions.asof_month).all()
        assert (predictions.train_last_target < predictions.month).all()
        assert (predictions.train_first_target <= predictions.train_last_target).all()


def test_future_data_cannot_change_any_earlier_portfolio_weight(pretest_panel, cfg):
    """§16.1 item 1's weight clause, now that weights exist.

    Rewrite every panel value after a cutoff, re-run the whole chain — walk
    forward, rank, size, cost — and every weight the book held at or before the
    cutoff must be bit-identical. This is the end-to-end version of the
    prediction test above: it covers the ranking and sizing steps that sit
    between a prediction and a position.
    """
    cutoff = pd.Timestamp("2010-06-30")
    cost_model = CostModel.from_config(cfg)
    absolute = absolute_return_frame(pretest_panel, cfg)
    risk_free = risk_free_series(pretest_panel, cfg)

    def book(panel):
        walk = walk_forward(panel, cfg, ForecastSpec(36, "ridge"))
        return backtest_predictions(
            walk.predicted_frame(), absolute_return_frame(panel, cfg), cost_model,
            risk_free_series(panel, cfg), "locked", LOCKED_BREADTH,
        )

    baseline = book(pretest_panel)

    tampered = pretest_panel.copy()
    numeric = tampered.select_dtypes(include=[np.number]).columns
    tampered.loc[tampered.index > cutoff, numeric] *= -6.1
    perturbed = book(tampered)

    pd.testing.assert_frame_equal(
        baseline.weights.loc[:cutoff], perturbed.weights.loc[:cutoff]
    )
    # Turnover and the trading cost are functions of the weights, so they must
    # hold still too — up to and including the cutoff month itself.
    pd.testing.assert_series_equal(
        baseline.monthly.loc[:cutoff, "turnover"], perturbed.monthly.loc[:cutoff, "turnover"]
    )
    assert not baseline.weights.loc[cutoff:].equals(perturbed.weights.loc[cutoff:])


# --------------------------------------------------------------------------
# §16.1 item 2 — standardization uses training-window statistics only (§7.1)
# --------------------------------------------------------------------------


def test_standardization_uses_fit_window_moments_only(pretest_panel, cfg):
    """Stored mu/sigma must come from the fit window, never the full panel (§7.1).

    The Sensitivity Model reports standardized coefficients for the §18.3
    contribution charts. Standardizing those with full-sample moments would put
    2011-2015 information into a 1999-2010 fit — a quiet leak, because the
    coefficients themselves would still look right.
    """
    results = fit_sensitivity(pretest_panel, cfg, "development", n_boot=FAST_BOOT)
    start, end = cfg.period_bounds("development")

    window = pretest_panel.loc[start:end, cfg.sensitivity_features].dropna()
    full = pretest_panel[cfg.sensitivity_features].dropna()

    for feature in cfg.sensitivity_features:
        stored = results.coefficients[results.coefficients.feature == feature].iloc[0]
        assert stored.feature_mean == pytest.approx(window[feature].mean())
        assert stored.feature_sd == pytest.approx(window[feature].std(ddof=1))

    # And the two are genuinely different, so the assertion above has teeth.
    assert full["d_2y_bp"].std(ddof=1) != pytest.approx(window["d_2y_bp"].std(ddof=1))


def test_the_rolling_standardizer_uses_each_training_window_alone(pretest_panel, cfg):
    """§16.1 item 2's Phase 3 case, which §16.1's own status table asked for.

    The Forecast Model standardizes inside every one of ~140 training windows,
    and the prediction point is standardized with the *training* moments while
    never being part of them. Full-sample moments here would be the classic leak:
    the coefficients would still look sensible and every prediction would carry a
    little of the future's dispersion.
    """
    spec = ForecastSpec(60, "ols")
    walk = walk_forward(pretest_panel, cfg, spec)
    stored = walk.coefficients[walk.coefficients.feature != "intercept"]

    months = pd.DatetimeIndex(pretest_panel.index)
    row = stored.iloc[len(stored) // 2]
    position = months.get_loc(row.asof_month)

    # The training window's conditioning months: the 60 ending at `asof - 1`.
    window = pretest_panel.iloc[position - spec.window : position]

    if row.feature in MACRO_FEATURES:
        column = window[row.feature]
    else:
        column = window[momentum_column(row.sector, MOMENTUM_LOCKED_LOOKBACK)]

    assert row.feature_mean == pytest.approx(column.mean())
    assert row.feature_sd == pytest.approx(column.std(ddof=1))

    # The window's moments are genuinely not the panel's, so this has teeth.
    assert row.feature_sd != pytest.approx(pretest_panel[row.feature].std(ddof=1)) or (
        row.feature not in MACRO_FEATURES
    )


def test_a_windows_moments_ignore_every_month_outside_it(pretest_panel, cfg):
    """Rewriting months outside a training window must not move its (mu, sigma).

    The blunt version of the test above, and the one that would catch a
    standardizer computed once over the whole panel and reused.
    """
    spec = ForecastSpec(60, "ols")
    baseline = walk_forward(pretest_panel, cfg, spec).coefficients
    target_month = pd.Timestamp("2008-06-30")

    tampered = pretest_panel.copy()
    numeric = tampered.select_dtypes(include=[np.number]).columns
    outside = (tampered.index < "2003-05-31") | (tampered.index > "2008-05-31")
    tampered.loc[outside, numeric] *= 3.0
    perturbed = walk_forward(tampered, cfg, spec).coefficients

    def at(frame):
        rows = frame[frame.target_month == target_month]
        return rows.sort_values(["sector", "feature"]).reset_index(drop=True)[
            ["feature_mean", "feature_sd"]
        ]

    pd.testing.assert_frame_equal(at(baseline), at(perturbed))


def test_standardized_beta_is_the_raw_beta_rescaled_by_window_sigma(pretest_panel, cfg):
    """`beta_standardized = beta_relative * sigma_fit_window` (§7.2 storage rule)."""
    results = fit_sensitivity(pretest_panel, cfg, "development", n_boot=FAST_BOOT)
    coefficients = results.coefficients

    np.testing.assert_allclose(
        coefficients.beta_standardized.to_numpy(),
        (coefficients.beta_relative * coefficients.feature_sd).to_numpy(),
        rtol=1e-12,
    )


# --------------------------------------------------------------------------
# §16.1 item 3 — the estimation window strictly precedes what it is used for
# --------------------------------------------------------------------------


def test_fit_reads_only_months_inside_its_period(pretest_panel, cfg):
    """Data outside the named period must not reach the fit.

    §16.1 item 3 is written for the Forecast Model, whose training window must
    strictly precede the month it predicts. The Sensitivity Model is
    contemporaneous, so its Phase 1 analogue is period isolation: months before
    the window are as forbidden as months after it.
    """
    start, end = cfg.period_bounds("development")
    baseline = fit_sensitivity(pretest_panel, cfg, "development", n_boot=FAST_BOOT)

    tampered = pretest_panel.copy()
    numeric = tampered.select_dtypes(include=[np.number]).columns
    outside = (tampered.index < start) | (tampered.index > end)
    tampered.loc[outside, numeric] = np.nan

    perturbed = fit_sensitivity(tampered, cfg, "development", n_boot=FAST_BOOT)
    pd.testing.assert_frame_equal(baseline.coefficients, perturbed.coefficients)


def test_pretest_windows_stop_before_the_locked_test_period(cfg):
    """No Phase 0-2 fit window may reach 2016 (§15).

    The locked test window is evaluated once, in Phase 5. The gate and Scenario
    Lab windows are both `development_plus_validation`, and this asserts that
    resolves to a range ending strictly before the test period begins.
    """
    test_start, _ = cfg.period_bounds("test")

    for period in (cfg.phase0_descriptive_period, cfg.phase0_gate_period, cfg.scenario_lab_period):
        _, end = cfg.period_bounds(period)
        assert end < test_start, f"Period {period!r} reaches into the locked test window."


def test_the_committed_fixture_cannot_reach_the_locked_test_period(pretest_panel, cfg):
    """The offline suite is structurally incapable of reading 2016-2025 (§16.3)."""
    test_start, _ = cfg.period_bounds("test")
    assert pretest_panel.index.max() < test_start


# --------------------------------------------------------------------------
# §16.1 item 6 — missing month-end observations handled per §4.3 and logged
# --------------------------------------------------------------------------


def test_incomplete_month_is_nan_and_logged_never_filled_forward(synthetic_raw, cfg):
    """A macro hole wider than the lookback yields NaN, an exclusion row, and nothing else.

    The failure this guards against is a stale level being carried across the
    gap, which would place a *past* observation on a later anchor and then be
    differenced as though it were news.
    """
    prices, macro = synthetic_raw
    gapped = macro.copy()

    # Blank DGS2 for the last three weeks of June 2019, well past the 7-day cap.
    hole = (gapped.index >= "2019-06-10") & (gapped.index <= "2019-06-30")
    gapped.loc[hole, "DGS2"] = np.nan

    panel = build_panel(prices, gapped, cfg, {})
    month = pd.Timestamp("2019-06-30")

    assert month in panel.monthly.index, "The month must keep its row (v2.1); it is not a gap."
    assert pd.isna(panel.monthly.at[month, "lvl_DGS2"])
    assert pd.isna(panel.monthly.at[month, "d_2y_bp"])

    logged = panel.exclusions[
        (panel.exclusions.month == month) & (panel.exclusions.series == "DGS2")
    ]
    assert len(logged) == 1, "The exclusion must be logged with month and series (§4.3 step 4)."

    # Pre-gap value must not have leaked onto the anchor.
    assert panel.monthly.at[month, "lvl_DGS2"] is not gapped["DGS2"].dropna().iloc[-1]


def test_incomplete_month_is_dropped_at_estimation_not_imputed(pretest_panel, cfg):
    """§4.3's excluded months leave the fit rather than being filled (v2.1)."""
    tampered = pretest_panel.copy()
    victim = pd.Timestamp("2005-06-30")
    tampered.loc[victim, "d_2y_bp"] = np.nan

    baseline = fit_sensitivity(pretest_panel, cfg, "development", n_boot=FAST_BOOT)
    reduced = fit_sensitivity(tampered, cfg, "development", n_boot=FAST_BOOT)

    assert reduced.n_obs == baseline.n_obs - 1


def test_macro_alignment_never_reaches_past_the_lookback_cap(cfg):
    """The 7-day cap is a hard boundary, re-asserted here as a look-ahead concern.

    `test_data_alignment.py` covers the arithmetic; this states the consequence:
    beyond the cap the pipeline must produce nothing rather than something stale.
    """
    anchors = pd.Series(
        [pd.Timestamp("2020-01-31")], index=pd.DatetimeIndex(["2020-01-31"], name="month")
    )
    stale = pd.DataFrame(
        {"DGS2": [1.0]}, index=pd.DatetimeIndex(["2020-01-01"])
    )

    levels, exclusions = align_macro_to_anchors(stale, anchors, cfg.macro_lookback_days)
    assert pd.isna(levels.iloc[0, 0])
    assert len(exclusions) == 1


# --------------------------------------------------------------------------
# §16.1 item 7 — momentum at month t uses returns through t only
# --------------------------------------------------------------------------


def test_momentum_matches_the_section_5_definition(cfg):
    """Compounded sector product minus compounded benchmark product, by hand."""
    index = pd.date_range("2020-01-31", periods=4, freq="ME")
    returns = pd.DataFrame(index=index)
    for ticker in cfg.all_tickers:
        returns[f"r_{ticker}"] = [0.0, 0.01, 0.01, 0.01]
    returns["r_XLE"] = [0.0, 0.10, 0.20, -0.05]
    returns["r_SPY"] = [0.0, 0.01, 0.02, 0.03]

    momentum = build_momentum(returns, cfg, lookbacks=(3,))
    column = momentum_column("XLE", 3)

    expected = (1.10 * 1.20 * 0.95) - (1.01 * 1.02 * 1.03)
    assert momentum[column].iloc[3] == pytest.approx(expected)
    # A difference, not a ratio (§5): the v1 ratio form was deleted.
    assert momentum[column].iloc[3] != pytest.approx((1.10 * 1.20 * 0.95) / (1.01 * 1.02 * 1.03))


def test_momentum_is_zero_when_a_sector_tracks_the_benchmark(cfg):
    """Identical returns must give exactly zero relative momentum."""
    index = pd.date_range("2020-01-31", periods=5, freq="ME")
    returns = pd.DataFrame(
        {f"r_{t}": [0.02, -0.01, 0.03, 0.00, 0.04] for t in cfg.all_tickers}, index=index
    )

    momentum = build_momentum(returns, cfg, lookbacks=(3,))
    assert momentum[momentum_column("XLF", 3)].iloc[-1] == pytest.approx(0.0, abs=1e-15)


def test_momentum_uses_no_return_after_month_t(cfg):
    """§16.1 item 7 stated directly: rewrite the future, momentum through t is identical."""
    index = pd.date_range("2020-01-31", periods=12, freq="ME")
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(
        {f"r_{t}": rng.normal(0.01, 0.05, 12) for t in cfg.all_tickers}, index=index
    )
    cutoff = index[6]

    baseline = build_momentum(returns, cfg)
    tampered = returns.copy()
    tampered.loc[tampered.index > cutoff] = 5.0
    perturbed = build_momentum(tampered, cfg)

    pd.testing.assert_frame_equal(baseline.loc[:cutoff], perturbed.loc[:cutoff])


def test_momentum_window_includes_month_t(cfg):
    """The window is inclusive of t, and that is load-bearing.

    §6.2 conditions month `t+1`'s target on `Mom_{i,t}`, so the lag lives in the
    model, not in the feature. A momentum column silently shifted back one month
    would still pass every "no future data" check while quietly answering a
    different question.
    """
    index = pd.date_range("2020-01-31", periods=6, freq="ME")
    returns = pd.DataFrame(
        {f"r_{t}": [0.01] * 6 for t in cfg.all_tickers}, index=index
    )

    baseline = build_momentum(returns, cfg, lookbacks=(MOMENTUM_LOCKED_LOOKBACK,))
    bumped = returns.copy()
    bumped.loc[index[4], "r_XLE"] = 0.25
    perturbed = build_momentum(bumped, cfg, lookbacks=(MOMENTUM_LOCKED_LOOKBACK,))

    column = momentum_column("XLE", MOMENTUM_LOCKED_LOOKBACK)
    assert baseline[column].iloc[4] != pytest.approx(perturbed[column].iloc[4])


def test_momentum_is_nan_until_the_window_is_full(cfg):
    """A partial product is never emitted; short history yields NaN."""
    index = pd.date_range("2020-01-31", periods=8, freq="ME")
    returns = pd.DataFrame(
        {f"r_{t}": [np.nan] + [0.01] * 7 for t in cfg.all_tickers}, index=index
    )

    momentum = build_momentum(returns, cfg, lookbacks=(3,))
    column = momentum_column("XLB", 3)

    # Month 0 has no return at all; months 1-2 have fewer than three.
    assert momentum[column].iloc[:3].isna().all()
    assert momentum[column].iloc[3:].notna().all()


def test_panel_momentum_columns_are_trailing_on_real_data(pretest_panel, cfg):
    """The committed panel's momentum agrees with recomputation from its own returns.

    Tolerance note: the fixture is CSV, and `to_csv` writes 16 significant
    digits, so a return can lose its last bit on the round trip. Momentum
    subtracts two nearly equal compounded numbers, which amplifies that into a
    relative error near 1e-12. The bound below is loose enough to absorb the
    serialization and still orders of magnitude tighter than any real defect —
    a shifted window, a ratio, or a wrong lookback moves these by percent.
    """
    returns = pretest_panel[[f"r_{t}" for t in cfg.all_tickers]]
    recomputed = build_momentum(returns, cfg)

    for column in recomputed.columns:
        np.testing.assert_allclose(
            pretest_panel[column].to_numpy(dtype=float),
            recomputed[column].to_numpy(dtype=float),
            rtol=1e-8,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"{column} in the panel disagrees with the §5 definition.",
        )


def test_momentum_never_enters_the_sensitivity_model(cfg, pretest_panel):
    """The two models are never mixed (§6.1, CLAUDE.md)."""
    assert not [f for f in cfg.sensitivity_features if f.lower().startswith("mom")]

    # Config alone is not the guarantee — the model refuses momentum outright,
    # so a future edit to config.yaml cannot quietly mix the two models.
    contaminated = replace(
        cfg, sensitivity_features=[*cfg.sensitivity_features, momentum_column("XLE", 3)]
    )
    with pytest.raises(ValueError, match="momentum"):
        fit_sensitivity(pretest_panel, contaminated, "development", n_boot=FAST_BOOT)


# --------------------------------------------------------------------------
# Phase 2 estimators (§21): rolling fits, expanding percentiles, event outcomes
# --------------------------------------------------------------------------


def test_future_months_cannot_change_an_earlier_rolling_coefficient(pretest_panel, cfg):
    """§16.1 item 1 applied to the rolling fit.

    A rolling estimator that reads past the right edge of its window is the
    quietest leak available in this project: every coefficient still looks
    plausible, and the chart still slopes the way a reader expects. So the check
    is the blunt one — rewrite every month after a window and refit.
    """
    baseline = rolling_sensitivity(pretest_panel, cfg, window_months=24, n_boot=FAST_BOOT)
    target = baseline.windows[baseline.windows.fitted].iloc[8]

    tampered = pretest_panel.copy()
    numeric = tampered.select_dtypes(include=[np.number]).columns
    tampered.loc[tampered.index > target.window_end, numeric] *= -8.5

    perturbed = rolling_sensitivity(tampered, cfg, window_months=24, n_boot=FAST_BOOT)

    def at_target(rolling):
        rows = rolling.coefficients
        return (
            rows[rows.window_end == target.window_end]
            .sort_values(["sector", "feature"])
            .reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(at_target(baseline), at_target(perturbed))

    # The perturbation must actually bite somewhere, or this proves nothing.
    later = baseline.windows[baseline.windows.window_start > target.window_end]
    assert len(later), "No window sits entirely after the cutoff; the test is vacuous."


def test_expanding_percentile_ranks_use_no_later_month(pretest_panel, cfg):
    """§13.1's requirement, as a §16.1 item 1 perturbation on the real panel."""
    series = pretest_panel["d_credit_bp"]
    cutoff = series.index[120]

    baseline = expanding_percentile_rank(series, MIN_HISTORY_MONTHS)
    tampered = series.copy()
    tampered.loc[tampered.index > cutoff] = 5_000.0
    perturbed = expanding_percentile_rank(tampered, MIN_HISTORY_MONTHS)

    pd.testing.assert_series_equal(baseline.loc[:cutoff], perturbed.loc[:cutoff])
    assert not baseline.loc[cutoff:].equals(perturbed.loc[cutoff:])


def test_event_labels_do_not_move_when_later_months_are_rewritten(pretest_panel, cfg):
    """Which months are flagged is fixed by the time each month closes."""
    baseline = event_labels(pretest_panel, cfg, "development")
    _, dev_end = cfg.period_bounds("development")

    tampered = pretest_panel.copy()
    numeric = tampered.select_dtypes(include=[np.number]).columns
    tampered.loc[tampered.index > dev_end, numeric] = 999.0

    pd.testing.assert_frame_equal(baseline, event_labels(tampered, cfg, "development"))


def test_an_event_is_never_scored_on_a_return_outside_its_period(pretest_panel, cfg):
    """§16.1 item 3 for the event study, where the boundary is the locked window.

    An event at month `t` is scored on `t+1`. The fixture ends 2015-12, so an
    off-by-one here would score the last pre-test month on 2016-01 — one month
    of §15's locked test period inside a Phase 2 artifact, invisible in the
    output it produces.
    """
    for period in ("development", "development_plus_validation"):
        start, end = cfg.period_bounds(period)
        labels = event_labels(pretest_panel, cfg, period)

        assert labels.outcome_month.min() >= start
        assert labels.outcome_month.max() <= end
        assert (labels.outcome_month > labels.month).all()


def test_stress_scenario_realized_returns_stop_at_the_pre_test_boundary(cfg, pretest_panel):
    """§15 as code: Phase 2 may not read realized sector returns after 2015.

    The gate lives in `realized_rotation`. Its negative case — that opening it
    changes the answer — is in `test_stress_scenarios.py`; what belongs here is
    that the default withholds exactly the episodes §15 protects.
    """
    _, pretest_end = cfg.period_bounds("development_plus_validation")
    realized = realized_rotation(pretest_panel, cfg)

    computed = realized[realized.realized_status == "computed"]
    assert len(computed), "Nothing computed at all would pass this vacuously."

    windows = {s["name"]: s["end"] for s in STRESS_SCENARIOS}
    assert all(windows[name] <= pretest_end for name in computed.scenario.unique())
    assert not computed.in_locked_test_window.any()


# --------------------------------------------------------------------------
# §16.1 items 4, 5, 8 — the backtest engine, built in Phase 4
# --------------------------------------------------------------------------


def test_ranking_implied_weights_do_not_depend_on_the_returns_they_will_earn(
    pretest_panel, cfg
):
    """§16.1 item 4 in the form Phase 3 can express it.

    A month's long/short selection is a function of that month's predictions, and
    the predictions are a function of information through the previous month. So
    rewriting the returns the book is about to earn must leave the book itself
    untouched. The carried-through-time version — where the weight at `t` also
    depends on the weight at `t-1` through turnover — is Phase 4's
    `src/portfolio.py`.

    The assertion is on the **first** tampered month and no later one, and that
    boundary is the point rather than a weakening of it. Month `M`'s prediction
    trains on targets through `M-1`, so once `M`'s return is rewritten it is
    legitimately part of the training data for `M+1` onward. A test that expected
    `M+1` to hold still would be asserting that the model ignores its own
    training set.
    """
    spec = ForecastSpec(60, "ols")
    first_tampered = pd.Timestamp("2010-01-31")
    baseline = walk_forward(pretest_panel, cfg, spec)

    tampered = pretest_panel.copy()
    targets = [f"rrel_{s}" for s in cfg.sectors]
    tampered.loc[tampered.index >= first_tampered, targets] *= -4.0
    perturbed = walk_forward(tampered, cfg, spec)

    def weights(walk):
        return select_breadth(rank_predictions(walk.predicted_frame())).loc[[first_tampered]]

    pd.testing.assert_frame_equal(weights(baseline), weights(perturbed))

    # And the tampering is real: the month after does move, because its training
    # window has legitimately absorbed the rewritten return.
    following = pd.Timestamp("2010-02-28")
    assert not np.allclose(
        baseline.predicted_frame().loc[following].to_numpy(),
        perturbed.predicted_frame().loc[following].to_numpy(),
    )


def test_carried_portfolio_weights_are_fixed_before_realized_returns_are_observed(
    pretest_panel, cfg
):
    """§16.1 item 4 on the carried book, where turnover links month to month.

    A carried weight depends on the previous month's position as well as this
    month's ranking, so the property is stronger than the ranking-implied one:
    rewriting the returns the book is about to earn must leave both the weight
    *and* the turnover charge alone in the first affected month.
    """
    first_tampered = pd.Timestamp("2010-01-31")
    cost_model = CostModel.from_config(cfg)

    def book(panel):
        walk = walk_forward(panel, cfg, ForecastSpec(36, "ridge"))
        return backtest_predictions(
            walk.predicted_frame(), absolute_return_frame(pretest_panel, cfg), cost_model,
            risk_free_series(pretest_panel, cfg), "locked", LOCKED_BREADTH,
        )

    baseline = book(pretest_panel)

    tampered = pretest_panel.copy()
    targets = [f"rrel_{s}" for s in cfg.sectors]
    tampered.loc[tampered.index >= first_tampered, targets] *= -4.0
    perturbed = book(tampered)

    pd.testing.assert_series_equal(
        baseline.weights.loc[first_tampered], perturbed.weights.loc[first_tampered]
    )
    assert baseline.monthly.at[first_tampered, "turnover"] == pytest.approx(
        perturbed.monthly.at[first_tampered, "turnover"]
    )


def test_costs_are_charged_whenever_weights_change(pretest_panel, cfg):
    """§16.1 item 5, asserted in both directions on the real book.

    Every month the weights move must carry a trading charge, and every month
    they do not must carry none. A model that charged a flat monthly fee would
    satisfy the first and fail the second; one that charged nothing would do the
    reverse. Both are checked, and the count of each is asserted non-zero so the
    test cannot pass vacuously.
    """
    cost_model = CostModel.from_config(cfg)
    walk = walk_forward(pretest_panel, cfg, ForecastSpec(36, "ridge"))
    result = backtest_predictions(
        walk.predicted_frame(), absolute_return_frame(pretest_panel, cfg), cost_model,
        risk_free_series(pretest_panel, cfg), "locked", LOCKED_BREADTH,
    )

    monthly = result.monthly
    moved = monthly.turnover > 0

    assert moved.any() and (~moved).any(), "Need both cases for this to mean anything."
    assert (monthly.loc[moved, "trading_cost"] > 0).all()
    assert monthly.loc[~moved, "trading_cost"].eq(0.0).all()


def test_rolling_hedge_beta_uses_trailing_data_only(pretest_panel, cfg):
    """§16.1 item 8 on the real strategy series.

    The synthetic version, and the arithmetic of §10.5, are in
    `tests/test_risk_decomposition.py`. What is asserted here is the property on
    the book this project actually runs: rewriting the market from month `t`
    onward leaves every hedge ratio up to and including `t` untouched, because
    each was estimated on months strictly before its own.
    """
    cost_model = CostModel.from_config(cfg)
    walk = walk_forward(pretest_panel, cfg, ForecastSpec(36, "ridge"))
    result = backtest_predictions(
        walk.predicted_frame(), absolute_return_frame(pretest_panel, cfg), cost_model,
        risk_free_series(pretest_panel, cfg), "locked", LOCKED_BREADTH,
    )

    market = pretest_panel[f"r_{cfg.benchmark}"].reindex(result.months)
    baseline = trailing_beta(result.net, market)

    target = result.months[100]
    tampered = market.copy()
    tampered.loc[target:] *= -9.0
    perturbed = trailing_beta(result.net, tampered)

    pd.testing.assert_series_equal(baseline.loc[:target], perturbed.loc[:target])
    assert baseline.loc[result.months[101]] != pytest.approx(
        perturbed.loc[result.months[101]]
    )


def test_every_section_16_1_item_is_accounted_for():
    """No §16.1 item may be silently absent from this file.

    A checklist test rather than a behavioural one: it fails if an item is
    dropped from the module docstring, which is where the live/pending status of
    all eight is recorded.
    """
    import tests.test_no_lookahead as module

    docstring = module.__doc__ or ""
    for item in range(1, 9):
        assert f"\n    {item}  " in docstring, f"§16.1 item {item} is not listed in the status table."
