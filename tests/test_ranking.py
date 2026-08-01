"""Rankings and the §7.4 selection (DESIGN.md §8, §7.4, §11.3).

Two things are being protected here.

**The arithmetic of §8.** The gross spread is what the §7.4 criterion is
computed from and what Phase 4's portfolio will be built on, so it is checked
against §8's own expression — `0.25*(r_1 + r_2 − r_8 − r_9)` — on constructed
cases where the answer is known by hand, not only on real predictions where a
wrong number still looks plausible.

**The integrity of the selection.** A selection procedure is exactly as
trustworthy as the rules it cannot bend: it must select on the validation period
and refuse anything else (§15), it must apply the criterion §7.4 states rather
than whichever column looks best, and it must be able to say that the winner is
indistinguishable from the field, which on 60 months is the expected answer
(§11.1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecast_model import ForecastSpec, walk_forward
from src.portfolio import LOCKED_BREADTH, NEUTRAL_LEG_WEIGHT, Breadth
from src.ranking import (
    LOCKED_CONFIGURATION_CAVEATS,
    SELECTION_CRITERION,
    locked_configuration_caveats,
    evaluate_ranking,
    monthly_ranking_panel,
    rank_predictions,
    rankings_frame,
    select_breadth,
    select_configuration,
    selection_is_distinguishable,
)

FAST_BOOT = 200


@pytest.fixture(scope="module")
def walk(pretest_panel, cfg):
    return walk_forward(pretest_panel, cfg, ForecastSpec(60, "ols"))


@pytest.fixture
def toy_predictions(cfg):
    """Two months of predictions whose ordering is obvious by inspection."""
    return pd.DataFrame(
        [[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
         [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]],
        index=pd.DatetimeIndex(["2012-01-31", "2012-02-29"], name="month"),
        columns=cfg.sectors,
    )


# --------------------------------------------------------------------------
# §8 — ranking and breadth
# --------------------------------------------------------------------------


def test_rank_one_is_the_highest_prediction(toy_predictions, cfg):
    ranks = rank_predictions(toy_predictions)

    assert ranks.iloc[0].idxmin() == cfg.sectors[0]
    assert ranks.iloc[1].idxmin() == cfg.sectors[-1]
    assert sorted(ranks.iloc[0]) == list(range(1, 10))


def test_ties_are_broken_deterministically_rather_than_averaged(cfg):
    """§16.2 item 3's zero-signal case must still produce a usable ranking.

    Averaged ranks would give nine 5.0s, which no breadth rule can read. A
    deterministic order gives an arbitrary but *stable* ranking, which is what
    §16.2 item 3 asks for.
    """
    flat = pd.DataFrame(
        [[0.0] * 9], index=pd.DatetimeIndex(["2012-01-31"], name="month"), columns=cfg.sectors
    )
    ranks = rank_predictions(flat)

    assert sorted(ranks.iloc[0]) == list(range(1, 10))
    pd.testing.assert_frame_equal(ranks, rank_predictions(flat))


def test_the_locked_breadth_reproduces_the_section_8_weight_table(toy_predictions):
    """+25%, +25%, five zeros, −25%, −25% (§8).

    This is §16.2 item 5's identity applied to the *ranking-implied* weights.
    The carried-through-time version, where the identity has to survive turnover
    and cost accounting, is Phase 4's `src/portfolio.py`.
    """
    weights = select_breadth(rank_predictions(toy_predictions), LOCKED_BREADTH)

    for _, row in weights.iterrows():
        assert row[row > 0].sum() == pytest.approx(NEUTRAL_LEG_WEIGHT)
        assert row[row < 0].sum() == pytest.approx(-NEUTRAL_LEG_WEIGHT)
        assert row.abs().sum() == pytest.approx(1.0)
        assert sorted(row.round(10).unique()) == [-0.25, 0.0, 0.25]
        assert (row > 0).sum() == 2 and (row < 0).sum() == 2


def test_breadth_is_parameterized_not_hard_coded(toy_predictions):
    """v2.1 requires this: §12's grid contains 1/1, 3/3 and long-only-2."""
    one = select_breadth(rank_predictions(toy_predictions), Breadth(1, 1))
    assert (one.abs() > 0).sum(axis=1).eq(2).all()
    assert one.abs().sum(axis=1).eq(1.0).all()

    # `long-only-2` carries the whole 100% gross on the long side and holds no
    # shorts — the identity v2.1 item 12 requires it to assert instead of
    # §16.2 item 5's. Full coverage is in tests/test_portfolio_weights.py.
    long_only = select_breadth(rank_predictions(toy_predictions), Breadth(2, 0))
    assert (long_only < 0).sum().sum() == 0
    assert long_only.sum(axis=1).eq(1.0).all()


def test_a_breadth_that_would_overlap_the_legs_is_refused(toy_predictions):
    with pytest.raises(ValueError, match="overlapping"):
        select_breadth(rank_predictions(toy_predictions), Breadth(5, 5))


# --------------------------------------------------------------------------
# The monthly panel the criterion is computed from
# --------------------------------------------------------------------------


def test_the_spread_is_section_8s_expression(cfg):
    """`0.25*(r_1 + r_2 − r_8 − r_9)`, checked against a hand-computed month."""
    months = pd.DatetimeIndex(["2012-01-31"], name="month")
    predicted = pd.DataFrame([[9.0, 8, 7, 6, 5, 4, 3, 2, 1]], index=months, columns=cfg.sectors)
    realized = pd.DataFrame(
        [[0.10, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, -0.02, -0.06]], index=months, columns=cfg.sectors
    )

    panel = _panel_from(predicted, realized, cfg)
    expected = 0.25 * (0.10 + 0.05 - (-0.02) - (-0.06))

    assert panel.spread.iloc[0] == pytest.approx(expected)


def test_a_perfect_ranking_scores_an_information_coefficient_of_one(cfg):
    months = pd.DatetimeIndex(["2012-01-31"], name="month")
    realized = pd.DataFrame(
        [[0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01]],
        index=months,
        columns=cfg.sectors,
    )
    panel = _panel_from(realized.copy(), realized, cfg)

    assert panel.ic.iloc[0] == pytest.approx(1.0)
    assert panel.hit.iloc[0] == 1.0


def test_a_reversed_ranking_scores_minus_one(cfg):
    months = pd.DatetimeIndex(["2012-01-31"], name="month")
    realized = pd.DataFrame(
        [[0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01]],
        index=months,
        columns=cfg.sectors,
    )
    panel = _panel_from(-realized, realized, cfg)

    assert panel.ic.iloc[0] == pytest.approx(-1.0)
    assert panel.spread.iloc[0] < 0


def test_turnover_is_zero_when_the_selection_does_not_move(cfg):
    """§9.1's turnover term. An unchanged book trades nothing after month one."""
    months = pd.DatetimeIndex(["2012-01-31", "2012-02-29", "2012-03-31"], name="month")
    predicted = pd.DataFrame(
        [[9.0, 8, 7, 6, 5, 4, 3, 2, 1]] * 3, index=months, columns=cfg.sectors
    )
    # Distinct rather than all-zero: a constant cross-section leaves the Spearman
    # correlation undefined, and turnover is the subject here, not the IC.
    realized = pd.DataFrame(
        [[0.01 * k for k in range(9)]] * 3, index=months, columns=cfg.sectors
    )

    panel = _panel_from(predicted, realized, cfg)

    # Month one pays to establish the book: two 25% longs and two 25% shorts.
    assert panel.turnover.iloc[0] == pytest.approx(1.0)
    assert panel.turnover.iloc[1:].eq(0.0).all()


def test_a_full_rotation_of_both_legs_turns_over_twice(cfg):
    """Every name replaced means each old position closes and each new one opens."""
    months = pd.DatetimeIndex(["2012-01-31", "2012-02-29"], name="month")
    predicted = pd.DataFrame(
        [[9.0, 8, 7, 6, 5, 4, 3, 2, 1], [1.0, 2, 3, 4, 5, 6, 7, 8, 9]],
        index=months,
        columns=cfg.sectors,
    )
    realized = pd.DataFrame(
        [[0.01 * k for k in range(9)]] * 2, index=months, columns=cfg.sectors
    )

    panel = _panel_from(predicted, realized, cfg)
    assert panel.turnover.iloc[1] == pytest.approx(2.0)


def test_random_rankings_earn_about_nothing(pretest_panel, cfg, walk):
    """§16.2 item 2's first half, in the form Phase 3 can express it.

    Random rankings against real returns must produce a mean spread
    indistinguishable from zero. The other half of item 2 — that random rankings
    still pay cost drag — needs Phase 4's cost model and stays pending there.
    """
    realized = walk.realized_frame()
    rng = np.random.default_rng(11)

    means = []
    for _ in range(50):
        shuffled = pd.DataFrame(
            rng.normal(size=realized.shape), index=realized.index, columns=realized.columns
        )
        means.append(_panel_from(shuffled, realized, cfg).spread.mean())

    means = np.asarray(means)
    assert abs(means.mean()) < 0.002, f"Random rankings averaged {means.mean():+.5f}/month."


# --------------------------------------------------------------------------
# §11.2 — every metric carries an interval
# --------------------------------------------------------------------------


def test_every_reported_statistic_has_an_interval(walk, cfg):
    """CLAUDE.md's rule: a bare point estimate is not a result."""
    evaluation = evaluate_ranking(walk, cfg, "validation", n_boot=FAST_BOOT)

    points = [k for k in evaluation.statistics if not k.endswith(("_ci_lower", "_ci_upper"))]
    assert points
    for name in points:
        assert f"{name}_ci_lower" in evaluation.statistics
        assert f"{name}_ci_upper" in evaluation.statistics
        assert (
            evaluation.statistics[f"{name}_ci_lower"]
            <= evaluation.statistics[name]
            <= evaluation.statistics[f"{name}_ci_upper"]
        ), f"{name} sits outside its own interval."


def test_the_evaluation_period_is_the_only_thing_scored(walk, cfg):
    start, end = cfg.period_bounds("validation")
    evaluation = evaluate_ranking(walk, cfg, "validation", n_boot=FAST_BOOT)

    assert evaluation.monthly.index.min() >= start
    assert evaluation.monthly.index.max() <= end
    assert len(evaluation.monthly) == len(pd.date_range(start, end, freq="ME"))


def test_the_annualized_sharpe_is_the_monthly_ratio_scaled_by_root_twelve(walk, cfg):
    """§9.3: the spread is already an excess return, so no rate is subtracted."""
    evaluation = evaluate_ranking(walk, cfg, "validation", n_boot=FAST_BOOT)
    spread = evaluation.monthly.spread

    expected = spread.mean() / spread.std(ddof=1) * np.sqrt(12)
    assert evaluation.statistics["ann_sharpe"] == pytest.approx(expected)


# --------------------------------------------------------------------------
# §7.4 — the selection
# --------------------------------------------------------------------------


def _evaluation_table(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["period"] = frame.get("period", "validation")
    for column in (f"{SELECTION_CRITERION}_ci_lower", f"{SELECTION_CRITERION}_ci_upper"):
        if column not in frame:
            frame[column] = np.nan
    return frame


def test_the_selection_takes_the_highest_validation_sharpe():
    table = _evaluation_table(
        [
            {"configuration": "ols_36", "model": "ols", "window": "36", "ann_sharpe": 0.10},
            {"configuration": "ridge_120", "model": "ridge", "window": "120", "ann_sharpe": 0.90},
            {"configuration": "ols_60", "model": "ols", "window": "60", "ann_sharpe": 0.40},
        ]
    )
    assert select_configuration(table).configuration == "ridge_120"


def test_a_tie_breaks_toward_the_locked_window_then_the_simpler_model():
    """§7.3's locked 60 months first, then OLS -> Ridge -> Pooled Ridge (v2.7)."""
    table = _evaluation_table(
        [
            {"configuration": "pooled_ridge_60", "model": "pooled_ridge",
             "window": "60", "ann_sharpe": 0.5},
            {"configuration": "ridge_36", "model": "ridge", "window": "36", "ann_sharpe": 0.5},
            {"configuration": "ridge_60", "model": "ridge", "window": "60", "ann_sharpe": 0.5},
        ]
    )
    assert select_configuration(table).configuration == "ridge_60"


def test_selecting_on_anything_but_the_validation_period_is_refused():
    """§15: development is training data and the test window is spent once."""
    for period in ("development", "test", "development_plus_validation"):
        table = _evaluation_table(
            [{"configuration": "ols_60", "model": "ols", "window": "60",
              "ann_sharpe": 1.0, "period": period}]
        )
        with pytest.raises(ValueError, match="validation period only"):
            select_configuration(table)


def test_a_configuration_with_no_sharpe_never_wins():
    """A degenerate configuration must not win by having a `NaN` sort to the top."""
    table = _evaluation_table(
        [
            {"configuration": "ols_36", "model": "ols", "window": "36", "ann_sharpe": np.nan},
            {"configuration": "ols_60", "model": "ols", "window": "60", "ann_sharpe": -0.9},
        ]
    )
    assert select_configuration(table).configuration == "ols_60"


def test_distinguishability_reports_the_overlap_rather_than_the_argmax():
    """§11.1's point, made operational.

    With 60 validation months the winner's interval will contain most of the
    field, and the honest statement is that the selection picked a configuration
    rather than identified the best one. This function is what lets the report
    say that with a number attached.
    """
    table = _evaluation_table(
        [
            {"configuration": "ols_60", "model": "ols", "window": "60", "ann_sharpe": 0.8,
             "ann_sharpe_ci_lower": -0.4, "ann_sharpe_ci_upper": 2.0},
            {"configuration": "ridge_36", "model": "ridge", "window": "36", "ann_sharpe": 0.2,
             "ann_sharpe_ci_lower": -0.9, "ann_sharpe_ci_upper": 1.4},
            {"configuration": "ridge_120", "model": "ridge", "window": "120", "ann_sharpe": -3.0,
             "ann_sharpe_ci_lower": -4.0, "ann_sharpe_ci_upper": -2.0},
        ]
    )
    winner = select_configuration(table)
    overlap = selection_is_distinguishable(table, winner)

    assert overlap.set_index("configuration").inside_winner_ci.to_dict() == {
        "ols_60": True,
        "ridge_36": True,
        "ridge_120": False,
    }
    assert overlap.is_winner.sum() == 1


# --------------------------------------------------------------------------
# The long-format rankings artifact
# --------------------------------------------------------------------------


def test_rankings_frame_has_one_row_per_month_and_sector(walk, cfg):
    frame = rankings_frame(walk)

    assert len(frame) == walk.n_months * len(cfg.sectors)
    assert set(frame.position) == {"long", "short", "flat"}
    assert frame.groupby("month").position.value_counts().unstack()["long"].eq(2).all()
    assert frame.groupby("month").weight.sum().abs().max() < 1e-12


def test_rankings_frame_ranks_agree_with_the_predictions_they_came_from(walk):
    frame = rankings_frame(walk)
    month = frame.month.iloc[0]
    block = frame[frame.month == month].sort_values("predicted_rank")

    assert block.predicted.is_monotonic_decreasing
    assert list(block.position[:2]) == ["long", "long"]
    assert list(block.position[-2:]) == ["short", "short"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _panel_from(predicted: pd.DataFrame, realized: pd.DataFrame, cfg) -> pd.DataFrame:
    """`monthly_ranking_panel` on hand-built frames, via a stand-in `WalkForward`."""
    from src.forecast_model import WalkForward

    long = (
        pd.concat({"predicted": predicted.stack(), "realized": realized.stack()}, axis=1)
        .reset_index()
        .rename(columns={"level_0": "month", "level_1": "sector"})
    )
    walk = WalkForward(
        predictions=long,
        coefficients=pd.DataFrame(),
        attribution=pd.DataFrame(),
        spec=ForecastSpec(60, "ols"),
        sectors=list(cfg.sectors),
        first_target=predicted.index.min(),
        last_target=predicted.index.max(),
        n_months=len(predicted),
    )
    return monthly_ranking_panel(walk)


# --------------------------------------------------------------------------
# v2.8 item 8 — the caveats that travel with the locked configuration
# --------------------------------------------------------------------------


def test_the_locked_configuration_carries_all_three_caveats():
    """v2.8 item 8: the three Phase 3 diagnostics are an artifact, not a paragraph.

    A caveat that lives only in the report that discovered it does not survive
    into §20's one-page summary, which is where it matters most. Making it a
    computed artifact is what stops it from being dropped — and this test is what
    stops the artifact from quietly losing a row.
    """
    evaluations = _evaluation_table(
        [
            {"configuration": "ridge_36", "model": "ridge", "window": "36",
             "ann_sharpe": 0.84, "period": "validation"},
            {"configuration": "ols_60", "model": "ols", "window": "60",
             "ann_sharpe": -0.30, "period": "validation"},
            {"configuration": "ridge_36", "model": "ridge", "window": "36",
             "ann_sharpe": -0.15, "period": "development"},
            {"configuration": "ols_60", "model": "ols", "window": "60",
             "ann_sharpe": 0.05, "period": "development"},
        ]
    )
    months = pd.date_range("2011-01-31", periods=60, freq="ME")
    rng = np.random.default_rng(2)
    spread = pd.Series(rng.normal(0.004, 0.02, 60), index=months)

    caveats = locked_configuration_caveats(evaluations, spread)

    assert list(caveats.caveat) == list(LOCKED_CONFIGURATION_CAVEATS)
    assert caveats.statement.str.len().gt(40).all(), "Each caveat must state itself in words."

    development = caveats[caveats.caveat == "development_period_sharpe"].iloc[0]
    assert development.value == pytest.approx(-0.15)
    assert development.comparison == pytest.approx(0.84)


def test_the_fragility_caveat_drops_exactly_five_months():
    """§11.4's question asked of the selection: what happens without the top five?"""
    evaluations = _evaluation_table(
        [
            {"configuration": "ridge_36", "model": "ridge", "window": "36",
             "ann_sharpe": 0.84, "period": "validation"},
            {"configuration": "ridge_36", "model": "ridge", "window": "36",
             "ann_sharpe": -0.15, "period": "development"},
        ]
    )
    months = pd.date_range("2011-01-31", periods=60, freq="ME")
    rng = np.random.default_rng(9)

    # Ordinary noise with a mean of zero, plus five months that carry the whole
    # result. A constant remainder would have zero variance and an infinite
    # Sharpe, which tests the arithmetic of a degenerate case rather than the
    # question §11.4 is asking.
    spread = pd.Series(rng.normal(0.0, 0.02, 60), index=months)
    spread.iloc[:5] += 0.20

    caveats = locked_configuration_caveats(evaluations, spread)
    fragility = caveats[caveats.caveat == "five_month_fragility"].iloc[0]

    assert fragility.comparison > fragility.value, (
        "Removing the five largest months must reduce the Sharpe in this construction."
    )
    assert "5" not in fragility.statement or "five" in fragility.statement.lower()


def test_the_selection_null_caveat_is_emitted_even_when_the_null_is_missing():
    """A caveat that disappears with its input is the failure this artifact prevents.

    The §12.1 null takes ~17 minutes and lives in its own artifact, so it is the
    one caveat that can plausibly be absent. The row is emitted either way — with
    the result when it exists, and marked `not_computed` when it does not — so a
    reader can never mistake "not run" for "nothing to report".
    """
    evaluations = _evaluation_table(
        [
            {"configuration": "ridge_36", "model": "ridge", "window": "36",
             "ann_sharpe": 0.84, "period": "validation"},
            {"configuration": "ridge_36", "model": "ridge", "window": "36",
             "ann_sharpe": -0.15, "period": "development"},
        ]
    )
    months = pd.date_range("2011-01-31", periods=60, freq="ME")
    spread = pd.Series(np.random.default_rng(1).normal(0.004, 0.02, 60), index=months)

    absent = locked_configuration_caveats(evaluations, spread)
    row = absent[absent.caveat == "selection_null_percentile"].iloc[0]
    assert len(absent) == len(LOCKED_CONFIGURATION_CAVEATS)
    assert "not_computed" in row.statement
    assert np.isnan(row.value)

    present = locked_configuration_caveats(
        evaluations,
        spread,
        null_summary={
            "n_draws": 500,
            "observed_max_sharpe": 0.836,
            "null_median": 0.442,
            "observed_percentile": 0.88,
            "empirical_p_value": 0.116,
            "null_share_positive": 0.93,
        },
    )
    row = present[present.caveat == "selection_null_percentile"].iloc[0]
    assert row.value == pytest.approx(0.88)
    assert "88%" in row.statement and "not distinguishable from chance" in row.statement


def test_the_caveats_lead_with_the_selection_null_last_so_it_is_read_last():
    """Ordering is deliberate: the three Phase 3 diagnostics, then §12.1's verdict.

    The three that came first are descriptive — the selection did not replicate,
    it rested on five months. The fourth is the calibrated one, and it belongs at
    the end of the block for the same reason a conclusion does.
    """
    assert LOCKED_CONFIGURATION_CAVEATS[-1] == "selection_null_percentile"
    assert len(LOCKED_CONFIGURATION_CAVEATS) == 4
