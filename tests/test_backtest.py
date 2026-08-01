"""The backtest engine and §14's baselines (DESIGN.md §8, §9, §14, §16.2).

§16.2's premise is that look-ahead tests miss whole categories of bug — a
backtest can be scrupulously free of future information and still be paying the
wrong costs, comparing unequal periods, or making money from random rankings.
Three of §16.2's five items live here in their engine form.

The item that matters most is number 2: **random rankings must earn nothing and
still pay cost drag.** It is the single check that proves the engine is charging
what it claims to charge, because a book with no skill has a known expected
gross return of approximately zero, so whatever is left is exactly the cost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    absolute_return_frame,
    align_to_common_months,
    backtest_predictions,
    backtest_weights,
    build_baselines,
    momentum_only_predictions,
    random_ranking_distribution,
    risk_free_series,
    summarize,
)
from src.costs import RETURN_BASIS_EXCESS, RETURN_BASIS_FUNDED, CostModel
from src.features import MOMENTUM_LOCKED_LOOKBACK, momentum_column
from src.forecast_model import ForecastSpec, walk_forward
from src.portfolio import LOCKED_BREADTH, Breadth, equal_weight_long_only

FAST_BOOT = 200
LOCKED_SPEC = ForecastSpec(36, "ridge")


@pytest.fixture(scope="module")
def engine(pretest_panel, cfg):
    """The locked configuration run end to end on the committed fixture."""
    cost_model = CostModel.from_config(cfg)
    absolute = absolute_return_frame(pretest_panel, cfg)
    risk_free = risk_free_series(pretest_panel, cfg)
    walk = walk_forward(pretest_panel, cfg, LOCKED_SPEC)
    result = backtest_predictions(
        walk.predicted_frame(), absolute, cost_model, risk_free, "locked", LOCKED_BREADTH
    )
    return {
        "cost_model": cost_model,
        "absolute": absolute,
        "risk_free": risk_free,
        "walk": walk,
        "result": result,
    }


# --------------------------------------------------------------------------
# §16.2 item 2 — random rankings earn nothing but still pay costs
# --------------------------------------------------------------------------


def test_random_rankings_earn_nothing_but_still_pay_costs(engine, cfg):
    """§16.2 item 2, both halves, on the real engine.

    A skill-free book has an expected gross return of approximately zero, so its
    *net* return should sit at approximately minus the cost drag — not at zero.
    That is the check: if random rankings came out at zero net, the engine would
    not be charging; if they came out positive, something is leaking.

    50 seeds rather than §14's 1,000, because this is a correctness test and the
    full distribution is an artifact produced by `run_phase4.py`.
    """
    distribution = random_ranking_distribution(
        engine["result"].months, cfg, engine["absolute"], engine["cost_model"],
        engine["risk_free"], n_seeds=50,
    )

    mean_gross = distribution.mean_gross_monthly.mean()
    mean_net = distribution.mean_net_monthly.mean()
    mean_cost = distribution.total_cost_annual.mean() / 12

    assert abs(mean_gross) < 0.002, f"Random rankings earned {mean_gross:+.5f}/month gross."
    assert mean_cost > 0, "The engine charged nothing at all."
    assert mean_net == pytest.approx(mean_gross - mean_cost, abs=1e-9), (
        "Net is not gross minus the charged cost — the engine is not charging what it reports."
    )
    assert mean_net < mean_gross, "Random rankings must still pay cost drag (§16.2 item 2)."


def test_a_zero_cost_engine_makes_random_rankings_break_even(engine, cfg):
    """The control: with `c = 0` and no shorts there is nothing left to pay.

    Without this, the test above could pass on an engine that subtracted an
    arbitrary constant rather than the cost model's own output.
    """
    free = CostModel(trading_bp=0.0, borrow_bp_per_year=0.0)
    distribution = random_ranking_distribution(
        engine["result"].months, cfg, engine["absolute"], free, engine["risk_free"], n_seeds=25
    )
    assert distribution.total_cost_annual.eq(0.0).all()
    np.testing.assert_allclose(
        distribution.mean_net_monthly.to_numpy(),
        distribution.mean_gross_monthly.to_numpy(),
        atol=1e-15,
    )


# --------------------------------------------------------------------------
# The engine's arithmetic
# --------------------------------------------------------------------------


def test_net_is_gross_less_costs_every_month(engine):
    monthly = engine["result"].monthly
    np.testing.assert_allclose(
        monthly.net.to_numpy(),
        (monthly.gross - monthly.trading_cost - monthly.borrow_cost).to_numpy(),
        rtol=1e-12,
    )


def test_costs_are_charged_whenever_weights_change(engine):
    """§16.1 item 5, on the engine that charges them.

    Every month with non-zero turnover carries a non-zero trading cost, and every
    month with zero turnover carries none. A cost model that charged a flat fee
    would pass neither direction.
    """
    monthly = engine["result"].monthly
    moved = monthly.turnover > 0

    assert (monthly.loc[moved, "trading_cost"] > 0).all()
    if (~moved).any():
        assert monthly.loc[~moved, "trading_cost"].eq(0.0).all()
    assert moved.any(), "No month changed weights; the test would be vacuous."


def test_the_dollar_neutral_book_is_marked_as_an_excess_return(engine):
    assert engine["result"].return_basis == RETURN_BASIS_EXCESS


def test_a_funded_baseline_is_marked_as_a_total_return(engine, cfg):
    equal = equal_weight_long_only(engine["result"].months, list(cfg.sectors))
    result = backtest_weights(
        equal, engine["absolute"], engine["cost_model"], engine["risk_free"],
        "equal_weight", Breadth(len(cfg.sectors), 0),
    )
    assert result.return_basis == RETURN_BASIS_FUNDED


# --------------------------------------------------------------------------
# §14 baselines
# --------------------------------------------------------------------------


def test_all_six_baselines_are_produced(engine, pretest_panel, cfg):
    """§14's table has six rows and every one must exist."""
    baselines = build_baselines(
        pretest_panel, cfg, LOCKED_SPEC, engine["absolute"], engine["cost_model"],
        engine["risk_free"], engine["result"].months,
    )
    assert set(baselines) == {
        "momentum_only",
        "macro_only",
        "ols",
        "historical_average",
        "random_ranking_median_seed",
        "equal_weight_long_only",
    }


def test_momentum_only_ranks_on_the_previous_months_momentum(pretest_panel, cfg):
    """The signal at `t` ranks `t+1`, matching how predictions are indexed.

    An unshifted momentum baseline would rank month `t+1` using month `t+1`'s own
    momentum, which is look-ahead — and it would be the *easiest* leak to miss,
    because §14 calls this the hardest baseline to beat and a leaking version
    would duly beat everything.
    """
    months = pretest_panel.index[-40:]
    predicted = momentum_only_predictions(pretest_panel, cfg, months, MOMENTUM_LOCKED_LOOKBACK)

    target = predicted.index[5]
    previous = pretest_panel.index[pretest_panel.index.get_loc(target) - 1]

    np.testing.assert_allclose(
        predicted.loc[target].to_numpy(),
        pretest_panel.loc[previous, [momentum_column(s, 3) for s in cfg.sectors]].to_numpy(dtype=float),
        rtol=1e-12,
    )


def test_the_historical_average_baseline_predicts_the_training_mean(pretest_panel, cfg):
    """§14's floor: no features, so the prediction is the training-window mean."""
    walk = walk_forward(
        pretest_panel, cfg, ForecastSpec(36, "historical_average", 3, ())
    )
    predictions = walk.predictions
    row = predictions.iloc[len(predictions) // 2]

    window = pretest_panel.loc[
        row.train_first_target : row.train_last_target, f"rrel_{row.sector}"
    ]
    assert len(window) == row.n_train
    assert row.predicted == pytest.approx(window.mean())
    assert walk.coefficients[walk.coefficients.feature != "intercept"].empty


# --------------------------------------------------------------------------
# Comparability
# --------------------------------------------------------------------------


def test_aligning_puts_every_strategy_on_the_same_months(engine, pretest_panel, cfg):
    """§14's table is a comparison only if the rows describe one period."""
    baselines = build_baselines(
        pretest_panel, cfg, LOCKED_SPEC, engine["absolute"], engine["cost_model"],
        engine["risk_free"], engine["result"].months,
    )
    everything = {"model": engine["result"], **baselines}

    # They genuinely differ before alignment, or the fix is unnecessary.
    spans = {name: len(result.months) for name, result in everything.items()}
    assert len(set(spans.values())) > 1, spans

    aligned, common = align_to_common_months(
        everything, engine["absolute"], engine["cost_model"], engine["risk_free"]
    )
    assert all(result.months.equals(common) for result in aligned.values())


def test_alignment_recharges_the_book_rather_than_slicing_it(engine, pretest_panel, cfg):
    """The first common month must pay to establish its position.

    Slicing would inherit a turnover figure measured against a position the
    restricted record never held, which understates cost for every strategy that
    happened to start earlier — silently favouring short-window configurations.
    """
    baselines = build_baselines(
        pretest_panel, cfg, LOCKED_SPEC, engine["absolute"], engine["cost_model"],
        engine["risk_free"], engine["result"].months,
    )
    aligned, common = align_to_common_months(
        {"model": engine["result"], **baselines},
        engine["absolute"], engine["cost_model"], engine["risk_free"],
    )
    first = aligned["model"].monthly.iloc[0]
    assert first.turnover == pytest.approx(1.0)
    assert first.trading_cost > 0


# --------------------------------------------------------------------------
# §11.2 / §11.3 — every reported metric carries an interval
# --------------------------------------------------------------------------


def test_every_bootstrapped_statistic_has_an_interval(engine, cfg):
    """CLAUDE.md's rule, applied to the performance summary."""
    summary = summarize(engine["result"], cfg, engine["risk_free"], n_boot=FAST_BOOT)

    for statistic in ("mean_monthly", "ann_return", "ann_vol", "ann_sharpe", "hit_rate"):
        assert f"{statistic}_ci_lower" in summary
        assert f"{statistic}_ci_upper" in summary
        assert summary[f"{statistic}_ci_lower"] <= summary[statistic] <= summary[f"{statistic}_ci_upper"]


def test_path_statistics_are_reported_without_intervals(engine, cfg):
    """§20's table marks maximum drawdown's interval as "—", and this is why.

    A stationary bootstrap resamples *blocks of months*, which scrambles the
    order — so an interval on a drawdown would be an interval on a quantity the
    resampling destroyed. Reported as point estimates, and the absence of a `_ci_`
    key is the assertion.
    """
    summary = summarize(engine["result"], cfg, engine["risk_free"], n_boot=FAST_BOOT)

    for statistic in ("max_drawdown", "worst_month", "best_month", "cagr"):
        assert statistic in summary
        assert f"{statistic}_ci_lower" not in summary
    assert summary["max_drawdown"] <= 0.0


def test_a_funded_summary_subtracts_the_risk_free_rate_and_says_so(engine, cfg):
    """v2.8's exception, end to end: the basis travels into the summary."""
    equal = equal_weight_long_only(engine["result"].months, list(cfg.sectors))
    funded = backtest_weights(
        equal, engine["absolute"], engine["cost_model"], engine["risk_free"],
        "equal_weight", Breadth(len(cfg.sectors), 0),
    )

    summary = summarize(funded, cfg, engine["risk_free"], n_boot=FAST_BOOT)
    assert summary["return_basis"] == RETURN_BASIS_FUNDED

    raw_mean = funded.net.mean()
    assert summary["mean_monthly"] < raw_mean, (
        "A funded book's summary must be net of the risk-free rate (§9.3, v2.8)."
    )
