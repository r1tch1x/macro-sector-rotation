"""Specification uncertainty, the selection null, and ablations (§12, §12.1, §11.5).

§12's exhibit only means anything if the grid it enumerates is the grid §12
describes and the numbers in it are comparable to each other. Both are asserted
here: 192 configurations from the stated four axes, and every one scored on the
same months.

§12.1's permutation null has one property that decides whether it is a null at
all — **every draw must run all twelve configurations**. If a permutation
silently knocked a configuration out of the grid, the recorded maximum would be a
best-of-eleven and the null would be biased downward, making the observed result
look more impressive than it is. That is not hypothetical: it is the bug this
file's `test_a_permuted_panel_still_supports_every_configuration` was written
after hitting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import absolute_return_frame, risk_free_series
from src.costs import CostModel
from src.forecast_model import (
    MOMENTUM_LOOKBACKS,
    ForecastSpec,
    configuration_grid,
    specification_grid,
    walk_forward,
)
from src.portfolio import BREADTH_GRID, LOCKED_BREADTH
from src.specification import (
    SELECTION_NULL_DRAWS,
    feature_ablations,
    permuted_panel,
    selection_null_distribution,
    selection_null_summary,
    specification_distribution,
    specification_summary,
)

FAST_BOOT = 200
LOCKED_SPEC = ForecastSpec(36, "ridge")


@pytest.fixture(scope="module")
def pieces(pretest_panel, cfg):
    return {
        "cost_model": CostModel.from_config(cfg),
        "absolute": absolute_return_frame(pretest_panel, cfg),
        "risk_free": risk_free_series(pretest_panel, cfg),
        "market": pretest_panel[f"r_{cfg.benchmark}"],
    }


# --------------------------------------------------------------------------
# §12 — the 192-configuration space
# --------------------------------------------------------------------------


def test_the_specification_grid_is_section_12s_four_axes():
    """4 windows x 3 models x 4 lookbacks x 4 breadths = 192, and 48 distinct fits.

    §12 warns explicitly not to chase v1's 480: moving lambda to in-window
    `RidgeCV` and fixing momentum and breadth deleted three of its axes, and 480
    never factored into any stated set of choices.
    """
    fits = specification_grid()

    assert len(fits) == 48
    assert len(fits) * len(BREADTH_GRID) == 192
    assert {s.momentum_lookback for s in fits} == set(MOMENTUM_LOOKBACKS)
    assert len({(s.window, s.model, s.momentum_lookback) for s in fits}) == 48


def test_the_selection_grid_stays_at_twelve_inside_the_bigger_one():
    """§7.4's twelve is a strict subset of §12's space and must not have grown.

    §12 is for specification uncertainty **only**; the selection grid is
    unchanged. A baseline or an ablation leaking into `configuration_grid()`
    would make it selectable, which is precisely what v2.8 item 9 forbids.
    """
    selection = configuration_grid()

    assert len(selection) == 12
    assert all(spec.in_selection_grid for spec in selection)
    assert all(spec.model != "historical_average" for spec in selection)


def test_every_configuration_is_scored_on_the_same_months(pretest_panel, cfg, pieces):
    """v2.8: mixing "different specification" with "different sample" would make
    §12's dispersion partly an artifact of the calendar."""
    distribution = specification_distribution(
        pretest_panel, cfg, pieces["absolute"], pieces["cost_model"], pieces["risk_free"],
        pieces["market"], LOCKED_SPEC,
    )

    assert len(distribution) == 192
    assert distribution.n_months.nunique() == 1
    assert distribution.n_months.iloc[0] == distribution.attrs["n_months"]


def test_the_locked_configuration_is_marked_exactly_once(pretest_panel, cfg, pieces):
    """§12 requires the locked configuration marked on the histogram."""
    distribution = specification_distribution(
        pretest_panel, cfg, pieces["absolute"], pieces["cost_model"], pieces["risk_free"],
        pieces["market"], LOCKED_SPEC,
    )
    locked = distribution[distribution.is_locked]

    assert len(locked) == 1
    assert locked.iloc[0].model == "ridge"
    assert locked.iloc[0].window == "36"
    assert locked.iloc[0].breadth == LOCKED_BREADTH.name


def test_funded_configurations_are_flagged_and_scored_as_funded(pretest_panel, cfg, pieces):
    """`long-only-2` is not dollar-neutral and its Sharpe is not comparable (v2.8)."""
    distribution = specification_distribution(
        pretest_panel, cfg, pieces["absolute"], pieces["cost_model"], pieces["risk_free"],
        pieces["market"], LOCKED_SPEC,
    )
    funded = distribution[~distribution.dollar_neutral]

    assert len(funded) == 48
    assert funded.breadth.eq("long-only-2").all()
    assert funded.return_basis.eq("total_funded").all()
    # A funded equity book carries market beta near 1; a neutral one does not.
    assert funded.beta_market.median() > 0.5
    assert distribution[distribution.dollar_neutral].beta_market.abs().median() < 0.5


def test_the_summary_reports_section_12s_three_required_numbers(pretest_panel, cfg, pieces):
    """A histogram, the fraction with positive alpha, and the IQR of Sharpe."""
    distribution = specification_distribution(
        pretest_panel, cfg, pieces["absolute"], pieces["cost_model"], pieces["risk_free"],
        pieces["market"], LOCKED_SPEC,
    )
    summary = specification_summary(distribution)

    assert summary["all_n"] == 192
    assert 0.0 <= summary["all_share_alpha_positive"] <= 1.0
    assert summary["all_sharpe_iqr"] > 0
    assert 0.0 <= summary["locked_percentile_within_grid"] <= 1.0


def test_the_distribution_carries_no_per_configuration_intervals(pretest_panel, cfg, pieces):
    """v2.8 item 6, asserted so it cannot be "helpfully" added later.

    The 192 are point estimates on the same months and the exhibit is their
    dispersion under specification choice, not sampling error. A `_ci_` column
    here would invite the reading §12 exists to prevent.
    """
    distribution = specification_distribution(
        pretest_panel, cfg, pieces["absolute"], pieces["cost_model"], pieces["risk_free"],
        pieces["market"], LOCKED_SPEC,
    )
    assert not [c for c in distribution.columns if "_ci_" in c]


# --------------------------------------------------------------------------
# §12.1 — the permutation null
# --------------------------------------------------------------------------


def test_permuting_preserves_the_missing_value_pattern(pretest_panel, cfg):
    """The property that keeps every draw a draw from the *same* procedure."""
    permuted = permuted_panel(pretest_panel, cfg, seed=0)
    targets = [f"rrel_{s}" for s in cfg.sectors]

    pd.testing.assert_frame_equal(
        pretest_panel[targets].isna(), permuted[targets].isna()
    )
    # Everything else is untouched: only the targets move.
    others = [c for c in pretest_panel.columns if c not in targets]
    pd.testing.assert_frame_equal(pretest_panel[others], permuted[others])


def test_permuting_keeps_each_months_cross_section_intact(pretest_panel, cfg):
    """One permutation shared across sectors, so a month travels as a unit."""
    permuted = permuted_panel(pretest_panel, cfg, seed=3)
    targets = [f"rrel_{s}" for s in cfg.sectors]

    original = pretest_panel[targets].dropna()
    shuffled = permuted[targets].dropna()

    original_rows = {tuple(np.round(row, 12)) for row in original.to_numpy()}
    shuffled_rows = {tuple(np.round(row, 12)) for row in shuffled.to_numpy()}
    assert original_rows == shuffled_rows


def test_a_permuted_panel_still_supports_every_configuration(pretest_panel, cfg):
    """Every draw must run all twelve, or the null is a best-of-eleven.

    The 120-month configuration is the fragile one: it needs 120 *contiguous*
    complete training pairs, so a permutation that scattered the panel's leading
    holes into the middle would silently drop it from the grid and bias the null
    downward — making the observed selection look better than it is.
    """
    start, end = cfg.period_bounds("validation")
    permuted = permuted_panel(pretest_panel, cfg, seed=7)

    for spec in configuration_grid():
        walk = walk_forward(permuted, cfg, spec, start=start, end=end)
        assert walk.n_months == len(pd.date_range(start, end, freq="ME")), spec.name


def test_the_null_records_one_row_per_draw_with_the_maximum(pretest_panel, cfg):
    null = selection_null_distribution(pretest_panel, cfg, n_draws=3)

    assert len(null) == 3
    assert list(null.draw) == [0, 1, 2]
    per_draw = [c for c in null.columns if c.startswith("sharpe_")]
    assert len(per_draw) == 12

    for _, row in null.iterrows():
        values = row[per_draw].astype(float)
        assert row.max_sharpe == pytest.approx(values.max())
        assert row.min_sharpe == pytest.approx(values.min())
        assert row.argmax_configuration == values.idxmax().replace("sharpe_", "")


def test_the_null_is_deterministic_in_its_seeds(pretest_panel, cfg):
    """Draw `k` uses seed `k`, which is what makes the artifact reproducible."""
    first = selection_null_distribution(pretest_panel, cfg, n_draws=2)
    second = selection_null_distribution(pretest_panel, cfg, n_draws=2)
    pd.testing.assert_frame_equal(first, second)


def test_the_null_summary_places_the_observation_inside_the_distribution():
    """The percentile is the headline; the p-value is its complement."""
    null = pd.DataFrame({"max_sharpe": [0.0, 0.2, 0.4, 0.6, 0.8]})

    summary = selection_null_summary(null, observed_sharpe=0.5)
    assert summary["observed_percentile"] == pytest.approx(0.6)
    assert summary["empirical_p_value"] == pytest.approx(0.4)
    assert summary["null_median"] == pytest.approx(0.4)


def test_the_pre_registered_draw_count_is_five_hundred():
    """v2.8 fixed this before the test was run, so it cannot creep (§2.4)."""
    assert SELECTION_NULL_DRAWS == 500


# --------------------------------------------------------------------------
# §11.5 — feature ablations
# --------------------------------------------------------------------------


def test_one_ablation_per_feature_each_with_intervals(pretest_panel, cfg, pieces):
    """§11.5 is explicit that ablation differences are themselves noisy."""
    ablations = feature_ablations(
        pretest_panel, cfg, LOCKED_SPEC, pieces["absolute"], pieces["cost_model"],
        pieces["risk_free"], pieces["market"], n_boot=FAST_BOOT,
    )

    assert set(ablations.removed_feature) == set(LOCKED_SPEC.features)
    for statistic in ("delta_sharpe", "delta_ann_return", "delta_alpha_annual"):
        assert ablations[f"{statistic}_ci_lower"].le(ablations[statistic]).all()
        assert ablations[f"{statistic}_ci_upper"].ge(ablations[statistic]).all()


def test_each_ablation_is_compared_on_shared_months(pretest_panel, cfg, pieces):
    """Dropping momentum frees up earlier months; the comparison must not use them.

    Otherwise a column labelled "effect of removing momentum" would contain a
    calendar difference.
    """
    ablations = feature_ablations(
        pretest_panel, cfg, LOCKED_SPEC, pieces["absolute"], pieces["cost_model"],
        pieces["risk_free"], pieces["market"], n_boot=FAST_BOOT,
    )
    base = walk_forward(pretest_panel, cfg, LOCKED_SPEC).n_months

    assert ablations.n_months.eq(base).all(), (
        "An ablation was scored on a different number of months than the base."
    )


def test_the_ablated_specification_is_named_distinctly(pretest_panel, cfg, pieces):
    """§11.5 reports base and ablated side by side; they must not share a name."""
    ablations = feature_ablations(
        pretest_panel, cfg, LOCKED_SPEC, pieces["absolute"], pieces["cost_model"],
        pieces["risk_free"], pieces["market"], n_boot=FAST_BOOT,
    )
    assert LOCKED_SPEC.name not in set(ablations.configuration)
    assert ablations.configuration.str.contains("_minus_").all()


def test_the_start_bound_scopes_the_ablation_without_changing_the_model(
    pretest_panel, cfg, pieces
):
    """v2.9's `start` passthrough must scope months, not move an estimate.

    Phase 5 needs §11.5's ablations scored on the window being evaluated rather
    than on everything a 36-month training window can reach. `walk_forward`'s
    `start` bounds which target months are *predicted* and provably cannot alter
    a prediction it emits, because a training window is defined by the month it
    ends at. This asserts that property survives the passthrough: the bounded run
    must score exactly the months at or after `start`, and it must reproduce the
    unbounded run's predictions on them.

    The bound used here is inside 1999-2015, so this test cannot reach the locked
    test window any more than the fixture can.
    """
    start = pd.Timestamp("2013-01-31")

    bounded = feature_ablations(
        pretest_panel, cfg, LOCKED_SPEC, pieces["absolute"], pieces["cost_model"],
        pieces["risk_free"], pieces["market"], n_boot=FAST_BOOT, start=start,
    )

    unbounded_months = walk_forward(pretest_panel, cfg, LOCKED_SPEC).predicted_frame().index
    expected = int((unbounded_months >= start).sum())

    assert bounded.n_months.eq(expected).all(), (
        f"`start` scoped the ablations to {sorted(set(bounded.n_months))} months, not {expected}."
    )

    full = walk_forward(pretest_panel, cfg, LOCKED_SPEC).predicted_frame()
    scoped = walk_forward(pretest_panel, cfg, LOCKED_SPEC, start=start).predicted_frame()
    assert np.allclose(full.loc[scoped.index].to_numpy(), scoped.to_numpy()), (
        "`start` changed a prediction it emitted; it is a scoping bound, not an estimation choice."
    )


def test_removing_a_feature_actually_changes_the_model(pretest_panel, cfg):
    """The control: an ablation that changed nothing would report a spurious zero."""
    base = walk_forward(pretest_panel, cfg, LOCKED_SPEC).predicted_frame()
    ablated = walk_forward(pretest_panel, cfg, LOCKED_SPEC.without("oil_ret")).predicted_frame()

    common = base.index.intersection(ablated.index)
    assert not np.allclose(base.loc[common].to_numpy(), ablated.loc[common].to_numpy())
