"""Sanity tests (DESIGN.md §16.2).

§16.2 exists because look-ahead tests miss entire categories of bug. A pipeline
can be scrupulously free of future information and still be joining the wrong
sector to the wrong month, or reporting a relationship the estimator would have
produced from noise.

§16.2's five items are defined over the backtest engine, which Phase 4 completed.
**All five are now asserted.**

    §16.2 item                          status at Phase 4
    1  shuffled target                  LIVE against the sensitivity fit, and
                                         against the walk-forward out-of-sample
    2  random ranking                   LIVE, both halves — earns nothing AND
                                         still pays cost drag
                                         (tests/test_backtest.py)
    3  zero signal                      LIVE against the estimator
    4  cost monotonicity                LIVE (tests/test_costs.py)
    5  weight identity                  LIVE, parameterized by breadth
                                         (tests/test_portfolio_weights.py)

    Additional Phase 1 sanity checks, no §16.2 counterpart:
       scrambled month alignment destroys the oil relationship
       the oil relationship is specific to XLE, not shared by every sector
       relabelling sectors destroys it

The three additions target the one claim Phase 0 rests on: that XLE-on-oil at
t = 7.05 reflects real month-by-month alignment rather than an artifact of the
fitting code. A hard gate nothing can fail is not a gate.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.forecast_model import ForecastSpec, walk_forward
from src.metrics import ols_coefficients
from src.ranking import monthly_ranking_panel
from src.sensitivity_model import HARD_GATES, fit_sensitivity

FAST_BOOT = 10
GATE_PERIOD = "development_plus_validation"

# The observed XLE-on-oil t-statistic on the gate window is +7.05 (PHASE0_REPORT
# §3). Destroying the alignment must take it far below the gate's own bar.
XLE_OIL_GATE_T = next(g for g in HARD_GATES if g["sector"] == "XLE")["min_abs_t"]


def _oil_t_for(panel, cfg, sector: str = "XLE") -> float:
    """HC3 t-statistic of `sector`'s oil coefficient on the gate window."""
    results = fit_sensitivity(panel, cfg, GATE_PERIOD, n_boot=FAST_BOOT)
    row = results.coefficients[
        (results.coefficients.sector == sector) & (results.coefficients.feature == "oil_ret")
    ].iloc[0]
    return float(row.t_hc3)


# --------------------------------------------------------------------------
# §16.2 item 1 — shuffled target
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_shuffling_the_target_destroys_the_oil_relationship(pretest_panel, cfg, seed):
    """Permute XLE's returns against the features; the gate must collapse.

    §16.2 item 1 in the form Phase 1 can express it. If a shuffled target still
    produced t > 5, the relationship would be coming from the estimator or from
    a shared trend rather than from month-by-month correspondence, and Phase 0's
    hard gate would be measuring nothing.
    """
    tampered = pretest_panel.copy()
    rng = np.random.default_rng(seed)
    tampered["rrel_XLE"] = rng.permutation(tampered["rrel_XLE"].to_numpy())

    shuffled_t = _oil_t_for(tampered, cfg)
    assert abs(shuffled_t) < 3.0, (
        f"A shuffled target still gave t={shuffled_t:+.2f} on oil. The XLE gate "
        "would then not be evidence of alignment."
    )
    assert abs(shuffled_t) < XLE_OIL_GATE_T


def test_the_intact_target_does_pass_the_gate(pretest_panel, cfg):
    """The control for the test above: unshuffled, the same code clears the bar.

    Without this, a shuffled-target test could pass because the fitting path is
    broken in some way that returns a small t for every input.
    """
    assert _oil_t_for(pretest_panel, cfg) > XLE_OIL_GATE_T


# --------------------------------------------------------------------------
# §16.2 item 3 — zero signal
# --------------------------------------------------------------------------


def test_zero_features_reduce_the_prediction_to_the_intercept(pretest_panel, cfg):
    """With every feature zeroed, the fit must predict the sample mean and nothing else.

    §16.2 item 3. Any non-zero slope on an all-zero regressor, or an intercept
    away from the mean, means the estimator is reading something that is not in
    its design matrix.
    """
    window = pretest_panel[["rrel_XLE", *cfg.sensitivity_features]].dropna()
    zeroed = window.copy()
    zeroed[cfg.sensitivity_features] = 0.0

    coefficients = ols_coefficients(zeroed.to_numpy())
    intercept, slopes = coefficients[0], coefficients[1:]

    assert intercept == pytest.approx(window["rrel_XLE"].mean())
    np.testing.assert_allclose(slopes, 0.0, atol=1e-12)


def test_constant_features_carry_no_information_either(pretest_panel, cfg):
    """A non-zero constant is as uninformative as zero; only the intercept may move."""
    window = pretest_panel[["rrel_XLU", *cfg.sensitivity_features]].dropna()
    constant = window.copy()
    constant[cfg.sensitivity_features] = 7.0

    coefficients = ols_coefficients(constant.to_numpy())
    fitted = coefficients[0] + 7.0 * coefficients[1:].sum()

    assert fitted == pytest.approx(window["rrel_XLU"].mean())


# --------------------------------------------------------------------------
# Phase 1 additions — is the measured relationship actually about alignment?
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scrambling_month_alignment_destroys_the_oil_relationship(pretest_panel, cfg, seed):
    """Permute the feature block against the returns; the gate must collapse.

    The mirror image of the shuffled-target test, and the one that speaks
    directly to §4.3: if month-end alignment were wrong — an off-by-one anchor,
    a stale carry-forward, a misjoined index — the features would already be
    scrambled relative to returns, and this is what that looks like.
    """
    tampered = pretest_panel.copy()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tampered))
    tampered[cfg.sensitivity_features] = (
        tampered[cfg.sensitivity_features].to_numpy()[order]
    )

    scrambled_t = _oil_t_for(tampered, cfg)
    assert abs(scrambled_t) < 3.0, (
        f"Scrambled month alignment still gave t={scrambled_t:+.2f} on oil."
    )


def test_shifting_features_by_one_month_degrades_the_oil_relationship(pretest_panel, cfg):
    """An off-by-one month is the specific alignment bug §4.3 warns about.

    Lagging the features by a month turns the contemporaneous regression into a
    (backwards) predictive one, which §6.2 expects to be near-zero. If the
    shifted fit were as strong as the aligned one, the timestamps would not be
    carrying the information the Sensitivity Model claims.
    """
    shifted = pretest_panel.copy()
    shifted[cfg.sensitivity_features] = shifted[cfg.sensitivity_features].shift(1)

    aligned_t = _oil_t_for(pretest_panel, cfg)
    shifted_t = _oil_t_for(shifted, cfg)

    assert abs(shifted_t) < abs(aligned_t) / 2, (
        f"Lagging every feature one month barely changed the oil t-statistic "
        f"({aligned_t:+.2f} -> {shifted_t:+.2f}), which suggests the month "
        "labels are not doing the work they appear to be doing."
    )


def test_the_oil_relationship_is_specific_to_energy(pretest_panel, cfg):
    """XLE must be the standout on oil, not one of nine sectors that all load on it.

    A pipeline that broadcast one return series across every sector, or joined
    on position rather than label, would give all nine a similar oil
    coefficient. §6.1 calls XLE-on-oil "the single strongest macro-sector
    relationship in U.S. equities", so it should dominate.

    "Stands clear" is measured on the **coefficient**, not the t-statistic: a
    t conflates effect size with residual volatility, and other sectors have
    genuinely significant oil loadings — XLY at t = -3.5 is consumer
    discretionary being hurt by fuel costs, which is economics, not a bug. On
    the gate window XLE's oil beta is +0.289 against a next-largest magnitude of
    0.089, a factor of 3.2, so the bound below has real headroom.
    """
    results = fit_sensitivity(pretest_panel, cfg, GATE_PERIOD, n_boot=FAST_BOOT)
    oil = results.coefficients[results.coefficients.feature == "oil_ret"]
    ranked = oil.reindex(oil.beta_relative.abs().sort_values(ascending=False).index)

    assert ranked.iloc[0].sector == "XLE", (
        f"XLE is not the most oil-sensitive sector; {ranked.iloc[0].sector} is."
    )
    assert ranked.iloc[0].beta_relative > 0
    assert abs(ranked.iloc[0].beta_relative) > 2 * abs(ranked.iloc[1].beta_relative), (
        "XLE's oil loading does not stand clear of the next sector's, which is "
        "what a broadcast or positional-join bug would look like."
    )

    # Heterogeneous signs are the other half of the argument: a broadcast bug
    # gives every sector the *same* loading, so it cannot produce both.
    assert (oil.beta_relative > 0).any() and (oil.beta_relative < 0).any()


def test_relabelling_sectors_moves_the_result_with_the_label(pretest_panel, cfg):
    """Swap XLE's and XLU's return columns; the oil loading must follow the data.

    Proves the panel is joined by label. If XLE kept its high oil t-statistic
    after its returns were replaced by utilities', the model would be reading a
    column position rather than a sector.
    """
    swapped = pretest_panel.copy()
    swapped["rrel_XLE"] = pretest_panel["rrel_XLU"]
    swapped["rrel_XLU"] = pretest_panel["rrel_XLE"]

    assert abs(_oil_t_for(swapped, cfg, "XLE")) < XLE_OIL_GATE_T
    assert _oil_t_for(swapped, cfg, "XLU") == pytest.approx(_oil_t_for(pretest_panel, cfg, "XLE"))


def test_relative_returns_reconstruct_from_absolute_returns(pretest_panel, cfg):
    """`rrel_i = r_i - r_SPY` must hold in every month of the built panel.

    The identity the whole relative/absolute decomposition rests on (§6.1,
    v2.1). Cheap to check and it would catch a benchmark misalignment that no
    coefficient test would make obvious.
    """
    for sector in cfg.sectors:
        np.testing.assert_allclose(
            pretest_panel[f"rrel_{sector}"].to_numpy(dtype=float),
            (pretest_panel[f"r_{sector}"] - pretest_panel[f"r_{cfg.benchmark}"]).to_numpy(dtype=float),
            rtol=1e-8,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"rrel_{sector} is not r_{sector} - r_{cfg.benchmark}.",
        )


def test_absolute_beta_identity_holds_exactly(pretest_panel, cfg):
    """`beta_absolute = beta_relative + beta_SPY` (§6.1, v2.1).

    Derived rather than re-estimated, so this asserts the derivation rather than
    re-running nine regressions on absolute returns.
    """
    results = fit_sensitivity(pretest_panel, cfg, "development", n_boot=FAST_BOOT)
    coefficients = results.coefficients

    np.testing.assert_allclose(
        coefficients.beta_absolute.to_numpy(),
        (coefficients.beta_relative + coefficients.beta_benchmark).to_numpy(),
        rtol=1e-12,
    )


# --------------------------------------------------------------------------
# §16.2 items 2, 4, 5 — asserted in the Phase 4 files that own their machinery
# --------------------------------------------------------------------------
#
# Each lives next to the code it constrains rather than here, because a test
# that has to import three modules to state one property is a test nobody
# maintains. This block records where each one went so the status table above
# stays checkable:
#
#   item 2  tests/test_backtest.py::test_random_rankings_earn_nothing_but_still_pay_costs
#   item 4  tests/test_costs.py::test_net_return_is_strictly_decreasing_in_the_cost_parameter
#   item 5  tests/test_portfolio_weights.py::test_weight_identity_holds_in_every_month


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shuffled_training_targets_collapse_out_of_sample_performance(
    pretest_panel, cfg, seed
):
    """§16.2 item 1 against the walk-forward — the form it was written for.

    Permute the relative-return series across months, leaving the features where
    they are, then run the whole walk-forward and score it. The model now trains
    and is scored on a target that has no time correspondence with anything it
    can see, so its out-of-sample information coefficient must be
    indistinguishable from zero. If it is not, information is reaching the
    prediction through a path this project has not found — which is the only
    thing this test can tell you, and the reason §16.2 calls it out.

    **This is a leak detector, not a signal detector.** §6.2 says outright that
    the intact model's R² will be near zero, so "shuffled collapses relative to
    intact" is not available as a comparison and is not what is asserted. The
    bound is three standard errors of the mean IC under the shuffled null,
    computed from the shuffled series itself rather than chosen — a fixed
    constant here would be a threshold picked to be passed (§2.4).
    """
    tampered = pretest_panel.copy()
    rng = np.random.default_rng(seed)
    targets = [f"rrel_{s}" for s in cfg.sectors]

    # One permutation shared across sectors: the cross-sectional structure of a
    # month survives, only its correspondence to the features is destroyed.
    order = rng.permutation(len(tampered))
    tampered[targets] = tampered[targets].to_numpy()[order]

    walk = walk_forward(tampered, cfg, ForecastSpec(60, "ols"))
    panel = monthly_ranking_panel(walk)

    mean_ic = panel.ic.mean()
    standard_error = panel.ic.std(ddof=1) / np.sqrt(len(panel))

    assert abs(mean_ic) < 3 * standard_error, (
        f"Shuffled targets still gave a mean IC of {mean_ic:+.4f} against a "
        f"standard error of {standard_error:.4f}. Something is leaking."
    )


def test_every_section_16_2_item_is_accounted_for():
    """No §16.2 item may be silently absent from this file."""
    import tests.test_sanity as module

    docstring = module.__doc__ or ""
    for item in range(1, 6):
        assert f"\n    {item}  " in docstring, f"§16.2 item {item} is not listed in the status table."
