"""Named historical stress episodes (DESIGN.md §13.2).

Three failure modes are worth guarding here, and each gets a negative case.

**Accumulating the wrong way.** Basis-point changes add across months; returns
compound. Over a ten-month episode the two answers differ materially, and both
look plausible in a table. The test that matters is the one showing summing the
oil return gives a *different* number from compounding it.

**Comparing a prediction against its own training data.** Four of the five
episodes lie outside the coefficients' fit window, which is what makes §13.2 an
out-of-sample check. The taper tantrum does not. That distinction is carried in
the output and asserted here, because a table mixing the two silently reports an
in-sample fit as evidence of forecasting.

**Reading the locked window early.** Realized sector returns for the four
post-2015 episodes are §15 data. The gate that withholds them is only real if
flipping it changes the output, so that is tested in both directions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.sensitivity_model import fit_sensitivity
from src.stress_scenarios import (
    ADDITIVE_FEATURES,
    COMPOUNDING_FEATURES,
    STRESS_SCENARIOS,
    predicted_rotation,
    realized_rotation,
    scenario_comparison,
    scenario_factor_moves,
    scenarios_frame,
)

FAST_BOOT = 25
TAPER = "taper_tantrum"


@pytest.fixture(scope="module")
def scenario_fit(pretest_panel, cfg):
    """The Scenario Lab coefficients: §6.1 fit on 1999-2015 (§15, v2.2)."""
    return fit_sensitivity(pretest_panel, cfg, cfg.scenario_lab_period, n_boot=FAST_BOOT)


@pytest.fixture
def synthetic_panel(cfg):
    """A panel of known, hand-checkable values covering every episode window."""
    index = pd.date_range("1999-01-31", "2026-06-30", freq="ME")
    frame = pd.DataFrame(index=index)
    frame["d_2y_bp"] = 10.0
    frame["d_slope_bp"] = -4.0
    frame["d_credit_bp"] = 2.0
    frame["oil_ret"] = 0.10
    frame[f"r_{cfg.benchmark}"] = 0.01
    for position, sector in enumerate(cfg.sectors):
        frame[f"r_{sector}"] = 0.01 + 0.01 * position
        frame[f"rrel_{sector}"] = frame[f"r_{sector}"] - frame[f"r_{cfg.benchmark}"]
    return frame


# --------------------------------------------------------------------------
# The scenario definitions
# --------------------------------------------------------------------------


def test_all_five_section_13_2_episodes_are_defined():
    names = [s["name"] for s in STRESS_SCENARIOS]
    assert names == [
        "taper_tantrum",
        "q4_2018_selloff",
        "covid_crash",
        "hiking_cycle_2022",
        "banking_stress_2023",
    ]
    assert len(scenarios_frame()) == 5


def test_every_episode_window_is_ordered_and_month_end_labelled():
    for scenario in STRESS_SCENARIOS:
        assert scenario["start"] <= scenario["end"]
        for bound in (scenario["start"], scenario["end"]):
            assert bound == bound + pd.offsets.MonthEnd(0), f"{bound} is not a month end"


def test_exactly_one_episode_predates_the_locked_test_window(cfg):
    """The taper tantrum, and only it, can be checked before Phase 5 (§15)."""
    _, pretest_end = cfg.period_bounds("development_plus_validation")
    checkable = [s["name"] for s in STRESS_SCENARIOS if s["end"] <= pretest_end]
    assert checkable == [TAPER]


def test_the_feature_accumulation_rules_cover_every_feature(cfg):
    """A feature in neither list would be silently dropped from every preset."""
    assert set(ADDITIVE_FEATURES) | set(COMPOUNDING_FEATURES) == set(cfg.sensitivity_features)
    assert not set(ADDITIVE_FEATURES) & set(COMPOUNDING_FEATURES)


# --------------------------------------------------------------------------
# Factor moves
# --------------------------------------------------------------------------


def test_basis_point_moves_are_summed_across_the_episode(synthetic_panel, cfg):
    """Ten months of +10bp is +100bp, because each month's value is already a change."""
    moves = scenario_factor_moves(synthetic_panel, cfg).set_index("scenario")
    hiking = moves.loc["hiking_cycle_2022"]

    assert hiking.n_months == 10
    assert hiking.d_2y_bp == pytest.approx(100.0)
    assert hiking.d_slope_bp == pytest.approx(-40.0)
    assert hiking.d_credit_bp == pytest.approx(20.0)


def test_oil_compounds_and_summing_it_would_give_a_different_answer(synthetic_panel, cfg):
    """The negative case for the additive/compounding split.

    Ten months of +10% is +159%, not +100%. If both routes agreed, naming the
    two families of feature separately would be pointless ceremony.
    """
    moves = scenario_factor_moves(synthetic_panel, cfg).set_index("scenario")
    oil = moves.loc["hiking_cycle_2022", "oil_ret"]

    assert oil == pytest.approx(1.10**10 - 1.0)
    assert oil != pytest.approx(10 * 0.10)


def test_a_single_month_episode_is_that_month(synthetic_panel, cfg):
    moves = scenario_factor_moves(synthetic_panel, cfg).set_index("scenario")
    covid = moves.loc["covid_crash"]

    assert covid.n_months == 1
    assert covid.d_2y_bp == pytest.approx(10.0)
    assert covid.oil_ret == pytest.approx(0.10)


def test_an_episode_with_missing_data_is_refused_not_half_computed(synthetic_panel, cfg):
    """A preset built from part of an episode is worse than no preset."""
    gapped = synthetic_panel.copy()
    gapped.loc["2022-05-31", "d_2y_bp"] = np.nan

    moves = scenario_factor_moves(gapped, cfg).set_index("scenario")
    hiking = moves.loc["hiking_cycle_2022"]

    assert not hiking.complete
    assert pd.isna(hiking.d_2y_bp)
    assert pd.isna(hiking.oil_ret), "An incomplete episode reports no moves at all."
    assert moves.loc["covid_crash", "complete"], "Other episodes are unaffected."


def test_every_episode_is_complete_on_the_real_panel(live_panel, cfg):
    """All five windows fall inside the snapshot's coverage."""
    moves = scenario_factor_moves(live_panel.monthly, cfg)
    assert moves.complete.all()
    assert (moves.n_months == moves.n_months_expected).all()


# --------------------------------------------------------------------------
# Predicted rotation
# --------------------------------------------------------------------------


def test_prediction_is_the_dot_product_of_betas_and_the_shock(pretest_panel, cfg, scenario_fit):
    """§18.3's contribution identity: `y_hat = sum_j beta_j * shock_j`."""
    moves = scenario_factor_moves(pretest_panel, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)

    taper = predicted[predicted.scenario == TAPER].set_index("sector")
    shock = moves.set_index("scenario").loc[TAPER]

    for sector in cfg.sectors:
        expected = sum(
            scenario_fit.beta(sector, feature) * shock[feature]
            for feature in scenario_fit.features
        )
        assert taper.loc[sector, "predicted_relative_shock"] == pytest.approx(expected)

    contributions = taper[[f"contribution_{f}" for f in scenario_fit.features]].sum(axis=1)
    np.testing.assert_allclose(
        contributions.to_numpy(), taper.predicted_relative_shock.to_numpy(), rtol=1e-12
    )


def test_absolute_prediction_exceeds_relative_by_the_benchmark_response(
    pretest_panel, cfg, scenario_fit
):
    """`beta_absolute = beta_relative + beta_SPY` (§6.1, v2.1), so the gap is the market."""
    moves = scenario_factor_moves(pretest_panel, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    taper = predicted[predicted.scenario == TAPER]
    shock = moves.set_index("scenario").loc[TAPER]

    market = sum(
        float(scenario_fit.benchmark_betas[feature]) * shock[feature]
        for feature in scenario_fit.features
    )
    np.testing.assert_allclose(
        (taper.predicted_absolute_shock - taper.predicted_relative_shock).to_numpy(),
        np.full(len(taper), market),
        atol=1e-12,
    )


def test_ranking_uses_the_shock_and_ignores_the_fit_windows_drift(
    pretest_panel, cfg, scenario_fit
):
    """Rank on the scenario response, not on 1999-2015 average performance.

    `predicted_relative_total` carries the sector's intercept, which is a fact
    about the fit window rather than about the shock. Letting it into the
    ranking would mean a rate shock's answer depended on which sector happened
    to drift up over sixteen years.
    """
    moves = scenario_factor_moves(pretest_panel, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    taper = predicted[predicted.scenario == TAPER]

    expected = taper.predicted_relative_shock.rank(ascending=False, method="average")
    np.testing.assert_allclose(taper.predicted_rank.to_numpy(), expected.to_numpy())

    drift_rank = taper.predicted_relative_total.rank(ascending=False, method="average")
    assert not np.array_equal(taper.predicted_rank.to_numpy(), drift_rank.to_numpy()), (
        "The two rankings coincide here, so this test cannot detect the substitution."
    )


def test_total_prediction_adds_one_intercept_per_month(pretest_panel, cfg, scenario_fit):
    moves = scenario_factor_moves(pretest_panel, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    taper = predicted[predicted.scenario == TAPER].set_index("sector")
    n_months = int(moves.set_index("scenario").loc[TAPER, "n_months"])

    alphas = scenario_fit.fits.set_index("sector").alpha_monthly
    for sector in cfg.sectors:
        gap = taper.loc[sector, "predicted_relative_total"] - taper.loc[sector, "predicted_relative_shock"]
        assert gap == pytest.approx(n_months * alphas[sector])


def test_episodes_are_marked_in_or_out_of_the_coefficient_fit_window(
    pretest_panel, cfg, scenario_fit
):
    """§13.2 calls this an out-of-sample check; only four of five actually are."""
    moves = scenario_factor_moves(pretest_panel, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    flags = predicted.groupby("scenario").episode_in_fit_window.first()

    assert flags[TAPER]
    assert not flags.drop(TAPER).any()


# --------------------------------------------------------------------------
# Realized rotation and the §15 gate
# --------------------------------------------------------------------------


def test_realized_relative_return_is_a_difference_of_compounded_totals(synthetic_panel, cfg):
    """`compound(1+r_i) - compound(1+r_SPY)`, matching §5's momentum definition.

    Summing monthly relative returns is a different quantity, and over a short
    window it is close enough to pass a loose eyeball check while being wrong.
    """
    realized = realized_rotation(synthetic_panel, cfg, allow_test_window=True)
    hiking = realized[realized.scenario == "hiking_cycle_2022"].set_index("sector")

    benchmark = 1.01**10
    for position, sector in enumerate(cfg.sectors):
        expected = (1.0 + 0.01 + 0.01 * position) ** 10 - benchmark
        assert hiking.loc[sector, "realized_relative"] == pytest.approx(expected)

    naive = 10 * ((0.01 + 0.01 * 8) - 0.01)
    assert hiking.loc[cfg.sectors[8], "realized_relative"] != pytest.approx(naive)


def test_post_2015_episodes_are_withheld_by_default(live_panel, cfg):
    """The §15 gate: Phase 2 does not evaluate the locked test window."""
    realized = realized_rotation(live_panel.monthly, cfg)
    status = realized.groupby("scenario").realized_status.first()

    assert status[TAPER] == "computed"
    assert (status.drop(TAPER) == "pending_phase5").all()

    withheld = realized[realized.realized_status == "pending_phase5"]
    assert withheld.realized_relative.isna().all()
    assert withheld.realized_absolute.isna().all()


def test_the_gate_is_load_bearing_and_phase_5_can_open_it(live_panel, cfg):
    """The negative case. A gate that changes nothing when flipped is not a gate."""
    withheld = realized_rotation(live_panel.monthly, cfg)
    opened = realized_rotation(live_panel.monthly, cfg, allow_test_window=True)

    assert (opened.realized_status == "computed").all()
    assert opened.realized_relative.notna().all()

    covid = opened[opened.scenario == "covid_crash"]
    assert covid.realized_relative.std() > 0, "A real episode separates the sectors."
    assert withheld[withheld.scenario == "covid_crash"].realized_relative.isna().all()


def test_withheld_episodes_are_flagged_as_locked_window(live_panel, cfg):
    realized = realized_rotation(live_panel.monthly, cfg)
    flags = realized.groupby("scenario").in_locked_test_window.first()

    assert not flags[TAPER]
    assert flags.drop(TAPER).all()


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------


def test_comparison_reports_one_row_per_episode_and_withholds_the_gated_ones(
    live_panel, cfg, scenario_fit
):
    moves = scenario_factor_moves(live_panel.monthly, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    realized = realized_rotation(live_panel.monthly, cfg)
    comparison = scenario_comparison(predicted, realized).set_index("scenario")

    assert len(comparison) == len(STRESS_SCENARIOS)
    assert comparison.loc[TAPER, "realized_status"] == "computed"
    assert np.isfinite(comparison.loc[TAPER, "spearman_rho"])

    gated = comparison.drop(TAPER)
    assert (gated.realized_status == "pending_phase5").all()
    assert gated.spearman_rho.isna().all()
    assert gated.sign_agreement.isna().all()


def test_the_only_currently_checkable_episode_is_labelled_in_sample(
    live_panel, cfg, scenario_fit
):
    """Reported so the taper tantrum's agreement is not read as out-of-sample evidence."""
    moves = scenario_factor_moves(live_panel.monthly, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    realized = realized_rotation(live_panel.monthly, cfg)
    comparison = scenario_comparison(predicted, realized).set_index("scenario")

    assert comparison.loc[TAPER, "episode_in_fit_window"]
    assert not comparison.loc[TAPER, "check_is_out_of_sample"]


def test_a_perfect_prediction_scores_a_rank_correlation_of_one(
    synthetic_panel, cfg, scenario_fit
):
    """Calibration: feed realized values in as the prediction and rho must be 1.

    Without this, a comparison that always returned `NaN` — or that mismatched
    sectors between the two tables — would pass every other test in this file.
    """
    moves = scenario_factor_moves(synthetic_panel, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    realized = realized_rotation(synthetic_panel, cfg, allow_test_window=True)

    aligned = predicted.merge(realized[["scenario", "sector", "realized_relative"]],
                              on=["scenario", "sector"])
    aligned["predicted_relative_shock"] = aligned.realized_relative
    comparison = scenario_comparison(aligned.drop(columns="realized_relative"), realized)

    np.testing.assert_allclose(comparison.spearman_rho.to_numpy(), 1.0)
    np.testing.assert_allclose(comparison.sign_agreement.to_numpy(), 1.0)


def test_a_reversed_prediction_scores_minus_one(synthetic_panel, cfg, scenario_fit):
    """The other end of the scale, so a sign error in the comparison is visible."""
    moves = scenario_factor_moves(synthetic_panel, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    realized = realized_rotation(synthetic_panel, cfg, allow_test_window=True)

    aligned = predicted.merge(realized[["scenario", "sector", "realized_relative"]],
                              on=["scenario", "sector"])
    aligned["predicted_relative_shock"] = -aligned.realized_relative
    comparison = scenario_comparison(aligned.drop(columns="realized_relative"), realized)

    np.testing.assert_allclose(comparison.spearman_rho.to_numpy(), -1.0)
