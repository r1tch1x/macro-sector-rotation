"""The lagged Forecast Model (DESIGN.md §6.2, §6.4, §7.1-§7.3).

Behavioural coverage of `src/forecast_model.py`. The leak-freedom properties
themselves — future perturbation, training-window standardization, the strict
precedence of the training window — are asserted in `tests/test_no_lookahead.py`
where §16.1's status table lives; what is here is everything else: that the
specification matches §6.2, that the grid is §7.4's, that Ridge selects lambda
in-window per §7.2, and that the pooled variant does what §17.6 says it does.

The pooled tests carry the most weight. §6.4 asks for a comparison between
per-sector and pooled estimation, and the answer on this feature set is not
"pooled wins" or "per-sector wins" — it is that **pooled cannot rank on macro at
all**, because four of the five features take one value per month shared by all
nine sectors. That claim is structural, so it is tested structurally: the macro
coefficients must be zero, the macro contributions must be zero, and rewriting
every macro value must leave the pooled rankings untouched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import MOMENTUM_LOCKED_LOOKBACK, momentum_column
from src.forecast_model import (
    EXPANDING_MIN_MONTHS,
    FORECAST_FEATURES,
    MACRO_FEATURES,
    MODEL_OPTIONS,
    MOMENTUM_FEATURE,
    RIDGE_ALPHAS,
    WINDOW_OPTIONS,
    ForecastSpec,
    attribution_reconciles,
    build_design,
    configuration_grid,
    walk_forward,
)


@pytest.fixture(scope="module")
def ridge_walk(pretest_panel, cfg):
    return walk_forward(pretest_panel, cfg, ForecastSpec(60, "ridge"))


@pytest.fixture(scope="module")
def ols_walk(pretest_panel, cfg):
    return walk_forward(pretest_panel, cfg, ForecastSpec(60, "ols"))


@pytest.fixture(scope="module")
def pooled_walk(pretest_panel, cfg):
    return walk_forward(pretest_panel, cfg, ForecastSpec(60, "pooled_ridge"))


# --------------------------------------------------------------------------
# §6.2 — the specification
# --------------------------------------------------------------------------


def test_the_feature_set_is_exactly_section_6_2(cfg):
    """Four macro features plus momentum, and momentum is the fifth (§6.2).

    The two models share their macro block and differ by exactly one term. That
    is the whole of §6.3's distinction expressed as a list, so it is asserted
    rather than left to two files agreeing by habit.
    """
    assert tuple(cfg.sensitivity_features) == MACRO_FEATURES
    assert FORECAST_FEATURES == (*MACRO_FEATURES, MOMENTUM_FEATURE)
    assert len(FORECAST_FEATURES) == 5


def test_the_forecast_feature_set_is_not_configurable(cfg):
    """§6.2 is locked (§7.4), so editing `config.yaml` must not be able to move it."""
    from dataclasses import replace

    from src import forecast_model

    contaminated = replace(cfg, sensitivity_features=["d_2y_bp"])
    assert forecast_model.MACRO_FEATURES == MACRO_FEATURES
    assert len(build_design(_tiny_panel(cfg), contaminated)[0].columns) == len(MACRO_FEATURES)


def test_design_matrices_split_shared_macro_from_per_sector_columns(pretest_panel, cfg):
    """Macro is one column per feature; momentum and targets are one per sector.

    The shape *is* §17.6's premise: macro carries no sector index, which is why a
    shared coefficient on it cannot separate sectors.
    """
    macro, momentum, targets = build_design(pretest_panel, cfg)

    assert list(macro.columns) == list(MACRO_FEATURES)
    assert list(momentum.columns) == list(cfg.sectors)
    assert list(targets.columns) == list(cfg.sectors)

    expected = pretest_panel[momentum_column("XLE", MOMENTUM_LOCKED_LOOKBACK)]
    pd.testing.assert_series_equal(momentum["XLE"], expected, check_names=False)


def test_build_design_rejects_a_panel_without_momentum(pretest_panel, cfg):
    """A panel missing §5 Feature 5 must fail loudly, not silently fit four features."""
    stripped = pretest_panel.drop(columns=[momentum_column(s, 3) for s in cfg.sectors])
    with pytest.raises(KeyError, match="momentum"):
        build_design(stripped, cfg)


# --------------------------------------------------------------------------
# §7.4 — the grid
# --------------------------------------------------------------------------


def test_the_grid_is_the_twelve_of_section_7_4():
    """4 windows x 3 models, and nothing else (§7.4). Not 192, which is §12."""
    grid = configuration_grid()

    assert len(grid) == 12
    assert {s.window for s in grid} == set(WINDOW_OPTIONS)
    assert {s.model for s in grid} == set(MODEL_OPTIONS)
    assert len({(s.window, s.model) for s in grid}) == 12


def test_momentum_lookback_is_locked_across_the_whole_grid():
    """L = 3 for every configuration (§7.4). It is an axis only in §12's grid."""
    assert {s.momentum_lookback for s in configuration_grid()} == {MOMENTUM_LOCKED_LOOKBACK}


def test_an_unknown_window_or_model_is_refused():
    with pytest.raises(ValueError, match="window"):
        ForecastSpec(48, "ols")
    with pytest.raises(ValueError, match="model"):
        ForecastSpec(60, "lasso")


# --------------------------------------------------------------------------
# §7.3 — the rolling window
# --------------------------------------------------------------------------


def test_a_fixed_window_always_trains_on_exactly_its_own_length(ridge_walk):
    """A 60-month configuration fits 60 pairs or does not fit (§7.3).

    Mirrors `historical_analysis.rolling_sensitivity`: a 60-month coefficient
    estimated on 41 months is a different statistic wearing the same label.
    """
    assert set(ridge_walk.predictions.n_train.unique()) == {60}


def test_an_expanding_window_grows_and_starts_at_its_minimum(pretest_panel, cfg):
    """Expanding trains on everything available, above `EXPANDING_MIN_MONTHS` (v2.7)."""
    walk = walk_forward(pretest_panel, cfg, ForecastSpec("expanding", "ols"))
    counts = walk.predictions.groupby("month").n_train.first()

    assert counts.iloc[0] == EXPANDING_MIN_MONTHS
    assert counts.is_monotonic_increasing
    assert counts.diff().dropna().eq(1).all(), "Each month should add exactly one pair."


def test_a_shorter_window_starts_predicting_earlier(pretest_panel, cfg):
    """Window length determines the burn-in, so 36 must reach further back than 120."""
    short = walk_forward(pretest_panel, cfg, ForecastSpec(36, "ols"))
    long = walk_forward(pretest_panel, cfg, ForecastSpec(120, "ols"))

    assert short.first_target < long.first_target
    assert short.n_months > long.n_months


def test_every_configuration_covers_the_whole_validation_period(pretest_panel, cfg):
    """§7.4's twelve must be compared on the same months, or they are not comparable.

    This is what makes v2.7's choice of `EXPANDING_MIN_MONTHS` non-binding: by
    2011-01 even the 120-month configuration has a full training sample.
    """
    start, end = cfg.period_bounds("validation")
    expected = len(pd.date_range(start, end, freq="ME"))

    for spec in configuration_grid():
        walk = walk_forward(pretest_panel, cfg, spec)
        months = walk.predictions.month.drop_duplicates()
        covered = months[(months >= start) & (months <= end)]
        assert len(covered) == expected, f"{spec.name} covers {len(covered)}/{expected} months."


# --------------------------------------------------------------------------
# §7.2 — Ridge selects lambda inside each training window
# --------------------------------------------------------------------------


def test_ridge_selects_its_penalty_from_the_specified_grid(ridge_walk):
    """Every chosen alpha comes from `np.logspace(-2, 3, 20)` (§7.2)."""
    chosen = ridge_walk.predictions.ridge_alpha.dropna().unique()

    assert len(chosen), "No penalty was recorded; RidgeCV did not run."
    assert np.isin(chosen, RIDGE_ALPHAS).all()


def test_the_penalty_adapts_across_windows_and_sectors(ridge_walk):
    """§7.2's stated benefit: lambda moves as relationships change.

    A single alpha everywhere would mean the in-window selection is not running,
    which is also the case §7.2's implementation note warns about — a fixed alpha
    is confounded with window length because `sklearn`'s penalty is not
    normalized by sample size.
    """
    assert ridge_walk.predictions.ridge_alpha.nunique() > 1


def test_ols_records_no_penalty(ols_walk):
    """OLS is the unregularized arm of §14's comparison; it has no lambda."""
    assert ols_walk.predictions.ridge_alpha.isna().all()


def test_ridge_shrinks_the_coefficient_vector_relative_to_ols(pretest_panel, cfg):
    """`||b_ridge|| <= ||b_ols||` on the same design, which is what a penalty means.

    Checked on the norm rather than elementwise: ridge can move an individual
    coefficient away from zero, but it cannot lengthen the whole vector.
    """
    ridge = walk_forward(pretest_panel, cfg, ForecastSpec(60, "ridge")).coefficients
    ols = walk_forward(pretest_panel, cfg, ForecastSpec(60, "ols")).coefficients

    def norms(frame):
        slopes = frame[frame.feature != "intercept"]
        return slopes.groupby(["asof_month", "sector"]).beta_standardized.apply(
            lambda values: float(np.linalg.norm(values))
        )

    ridge_norms, ols_norms = norms(ridge), norms(ols)
    assert (ridge_norms <= ols_norms + 1e-9).all()
    assert (ridge_norms < ols_norms - 1e-6).any(), "The penalty never bound anywhere."


# --------------------------------------------------------------------------
# §6.4 / §17.6 — the pooled variant carries no macro information
# --------------------------------------------------------------------------


def test_pooled_macro_coefficients_are_exactly_zero(pooled_walk):
    """§17.6, as arithmetic.

    Cross-sectional demeaning sends a sector-invariant column to zero, so its
    shared coefficient is zero. This is the finding, not a bug, and it is
    asserted so that a future change which quietly reintroduces a non-zero macro
    coefficient — by dropping the demeaning, say — shows up as a failure rather
    than as a suddenly interesting chart.
    """
    macro = pooled_walk.coefficients[pooled_walk.coefficients.feature.isin(MACRO_FEATURES)]

    assert len(macro)
    np.testing.assert_allclose(macro.beta_standardized.to_numpy(), 0.0, atol=1e-12)


def test_pooled_momentum_coefficient_is_not_zero(pooled_walk):
    """The control: momentum *does* vary across sectors, so it survives demeaning.

    Without this, the test above would also pass on a pooled model that had
    simply failed to fit anything.
    """
    momentum = pooled_walk.coefficients[pooled_walk.coefficients.feature == MOMENTUM_FEATURE]
    assert momentum.beta_standardized.abs().max() > 1e-6


def test_pooled_macro_contributions_are_zero_in_the_attribution(pooled_walk):
    """§18.3's chart for the pooled model shows zero macro contribution.

    Stated as a test so the empty bars are documented behaviour rather than
    something a reader has to guess about.
    """
    macro = pooled_walk.attribution[pooled_walk.attribution.feature.isin(MACRO_FEATURES)]
    np.testing.assert_allclose(macro.contribution.to_numpy(), 0.0, atol=1e-12)


def _scrambled_macro(panel: pd.DataFrame, seed: int = 3) -> pd.DataFrame:
    """The macro block permuted across months, keeping each column's distribution.

    A permutation rather than a rescaling, because **least squares is equivariant
    under an affine change of regressors**: multiplying every macro feature by a
    constant leaves the fitted predictions of an unpenalized model bit-identical,
    so a rescaling would show nothing about either model. Permuting destroys the
    month-to-month correspondence instead, which is what "carries information"
    means here.

    Only the complete rows are permuted, so the missing-month pattern is
    untouched and both models still predict exactly the same months.
    """
    tampered = panel.copy()
    columns = list(MACRO_FEATURES)
    complete = tampered[columns].notna().all(axis=1)

    rng = np.random.default_rng(seed)
    block = tampered.loc[complete, columns].to_numpy()
    tampered.loc[complete, columns] = block[rng.permutation(len(block))]
    return tampered


def test_scrambling_every_macro_value_cannot_change_a_pooled_ranking(pretest_panel, cfg):
    """§17.6's claim in its strongest form.

    If the macro features carried *any* ranking information in the pooled model,
    destroying their alignment with the returns would reorder something somewhere
    across 140 months. Nothing moves, because a shared coefficient on a
    sector-invariant feature adds the same number to all nine predictions.
    """
    spec = ForecastSpec(60, "pooled_ridge")
    baseline = walk_forward(pretest_panel, cfg, spec)
    perturbed = walk_forward(_scrambled_macro(pretest_panel), cfg, spec)

    def ordering(walk):
        return walk.predicted_frame().rank(axis=1, ascending=False, method="first")

    pd.testing.assert_frame_equal(ordering(baseline), ordering(perturbed))
    # Stronger than the ranking: the scores themselves are untouched.
    pd.testing.assert_frame_equal(baseline.predicted_frame(), perturbed.predicted_frame())


def test_the_same_scramble_does_move_a_per_sector_ranking(pretest_panel, cfg):
    """The control for the test above: per-sector models *can* use macro.

    Nine coefficient vectors mean the same Δ2Y move implies different responses
    for different sectors, which is exactly what pooling gives up.
    """
    spec = ForecastSpec(60, "ols")
    baseline = walk_forward(pretest_panel, cfg, spec).predicted_frame()
    perturbed = walk_forward(_scrambled_macro(pretest_panel), cfg, spec).predicted_frame()

    baseline_ranks = baseline.rank(axis=1, ascending=False, method="first")
    perturbed_ranks = perturbed.rank(axis=1, ascending=False, method="first")
    assert not baseline_ranks.equals(perturbed_ranks)


def test_pooled_predictions_sum_to_zero_across_sectors(pooled_walk):
    """A consequence of §6.4's demeaning: pooled scores are cross-sectional deviations.

    Both the fixed effects and the demeaned features sum to zero across sectors
    within a month, so the predictions must too. This is why v2.7 rules RMSE out
    as a cross-model comparison — the pooled model is not forecasting the level.
    """
    totals = pooled_walk.predicted_frame().sum(axis=1)
    np.testing.assert_allclose(totals.to_numpy(), 0.0, atol=1e-10)


def test_per_sector_predictions_do_not_sum_to_zero(ols_walk):
    """The contrast: per-sector models forecast levels, not deviations."""
    assert ols_walk.predicted_frame().sum(axis=1).abs().max() > 1e-6


# --------------------------------------------------------------------------
# §18.3 — prediction attribution
# --------------------------------------------------------------------------


@pytest.mark.parametrize("model", MODEL_OPTIONS)
def test_attribution_reconstructs_the_prediction_exactly(pretest_panel, cfg, model):
    """`y_hat = alpha + sum_j beta_j * Z_j` for every month and sector (§18.3).

    The contribution chart is §18.3's interpretability centrepiece, so it has to
    be the same arithmetic that produced the number it explains. A chart that
    only approximately sums to its own total is a decoration.
    """
    walk = walk_forward(pretest_panel, cfg, ForecastSpec(60, model))
    assert attribution_reconciles(walk)


def test_attribution_carries_one_row_per_feature_plus_the_intercept(ridge_walk):
    counts = ridge_walk.attribution.groupby(["month", "sector"]).size()
    assert counts.eq(len(FORECAST_FEATURES) + 1).all()


def test_raw_unit_coefficients_are_the_standardized_ones_divided_by_sigma(ridge_walk):
    """The stored raw-unit beta must be the only thing comparable across windows.

    §7.2's implementation note is about penalty strength; the same asymmetry
    applies to reporting. A standardized coefficient depends on the window's own
    dispersion, so two windows' standardized coefficients are not the same
    quantity, and the per-bp version is what a reader can compare.
    """
    slopes = ridge_walk.coefficients[ridge_walk.coefficients.feature != "intercept"]
    np.testing.assert_allclose(
        slopes.beta_raw.to_numpy(),
        (slopes.beta_standardized / slopes.feature_sd).to_numpy(),
        rtol=1e-10,
    )


# --------------------------------------------------------------------------
# §15 — the locked test window
# --------------------------------------------------------------------------


def test_walk_forward_stops_at_the_pre_test_boundary_by_default(ridge_walk, cfg):
    _, pretest_end = cfg.period_bounds("development_plus_validation")
    assert ridge_walk.last_target <= pretest_end


def test_walk_forward_refuses_the_locked_test_window_without_an_explicit_opt_in(
    pretest_panel, cfg
):
    """§15 as code, mirroring `stress_scenarios.realized_rotation`.

    Phase 5 passes `allow_test_window=True` once and logs it. Phase 3 must not
    be able to roll into 2016 by omission.
    """
    with pytest.raises(ValueError, match="pre-test boundary"):
        walk_forward(pretest_panel, cfg, ForecastSpec(60, "ols"), end="2016-06-30")


def test_a_holed_month_index_is_refused(pretest_panel, cfg):
    """The t -> t+1 pairing is positional, so a calendar hole would pair wrongly."""
    holed = pretest_panel.drop(index=pd.Timestamp("2005-06-30"))
    with pytest.raises(ValueError, match="contiguous"):
        walk_forward(holed, cfg, ForecastSpec(60, "ols"))


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _tiny_panel(cfg) -> pd.DataFrame:
    """A minimal well-formed panel, for tests that only need the design split."""
    index = pd.date_range("2020-01-31", periods=6, freq="ME")
    frame = pd.DataFrame(index=index)
    for feature in MACRO_FEATURES:
        frame[feature] = np.arange(len(index), dtype=float)
    for sector in cfg.sectors:
        frame[f"rrel_{sector}"] = 0.01
        for lookback in (1, 3, 6, 12):
            frame[momentum_column(sector, lookback)] = 0.02
    return frame
