"""Beta/alpha decomposition (DESIGN.md §10, §16.1 item 8).

§10 exists because dollar-neutral is not beta-neutral, and §10.1 makes the danger
concrete: long XLK at beta 1.2 and short XLU at beta 0.5 is zero net dollars and
+0.175 net market exposure. Without this decomposition the headline Sharpe ratio
is uninterpretable.

The test that carries the most weight is `test_the_hedge_ratio_never_uses_the_
month_it_hedges`. §10.5's hedged variant is one of the most informative outputs
in the project precisely because it is a *counterfactual*: what would have
happened if the market exposure had been removed at the time. Sizing the hedge
with the month it hedges turns that into hindsight and would make the hedged
Sharpe look better than any achievable one — a leak that flatters the exact
comparison §10.5 exists to make honest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.risk_decomposition import (
    ALPHA_T_THRESHOLD,
    BETA_NEUTRALITY_THRESHOLD,
    ROLLING_BETA_MONTHS,
    factor_regression,
    hedged_variant,
    interpretation,
    rolling_beta_frame,
    single_factor_summary,
    trailing_beta,
)

FAST_BOOT = 200


@pytest.fixture
def synthetic(cfg):
    """A strategy built to a known beta and alpha, so the answer is checkable."""
    index = pd.date_range("2000-01-31", periods=180, freq="ME")
    rng = np.random.default_rng(17)

    market = pd.Series(rng.normal(0.007, 0.042, len(index)), index=index, name="market")

    # The noise is centred so the construction is exact. Left uncentred, its own
    # sample mean lands inside the intercept — on this seed about -23bp/month,
    # roughly two standard errors — and the test would be measuring the draw
    # rather than the estimator.
    noise = pd.Series(rng.normal(0.0, 0.015, len(index)), index=index)
    noise -= noise.mean()

    strategy = 0.004 + 0.60 * market + noise
    return strategy.rename("strategy"), market


# --------------------------------------------------------------------------
# §10.2 — the single-factor decomposition
# --------------------------------------------------------------------------


def test_the_regression_recovers_a_known_beta_and_alpha(synthetic, cfg):
    """Built at beta 0.60 and 0.4%/month; the fit must find them."""
    strategy, market = synthetic
    fit = factor_regression(strategy, market.to_frame(), cfg, "single", n_boot=FAST_BOOT)

    assert fit.coefficients.at["market", "beta"] == pytest.approx(0.60, abs=0.05)
    assert fit.alpha_monthly == pytest.approx(0.004, abs=0.002)
    assert fit.alpha_annual == pytest.approx(fit.alpha_monthly * 12)


def test_alpha_carries_an_interval_that_contains_its_own_estimate(synthetic, cfg):
    """§11.2: a bare point estimate is not a result, and the interval is joint.

    Strategy and factor rows are resampled together — the whole reason v2.1
    widened `bootstrap_ci` to accept 2-D input — so the interval describes the
    regression actually reported rather than two independently resampled series.
    """
    strategy, market = synthetic
    fit = factor_regression(strategy, market.to_frame(), cfg, "single", n_boot=FAST_BOOT)

    assert fit.alpha_ci[0] <= fit.alpha_annual <= fit.alpha_ci[1]
    for name in fit.factors:
        row = fit.coefficients.loc[name]
        assert row.ci_lower <= row.beta <= row.ci_upper


def test_the_alpha_t_statistic_uses_newey_west(synthetic, cfg):
    """§10.2 names `maxlags=6`, and it is not cosmetic on autocorrelated returns.

    An autocorrelated series makes plain OLS errors too small and the alpha
    t-statistic too large — and §10.2 says that t-statistic is "the number that
    determines whether there is a result". So a strongly autocorrelated strategy
    must produce a *different* t under the two conventions.
    """
    import statsmodels.api as sm

    index = pd.date_range("2000-01-31", periods=180, freq="ME")
    rng = np.random.default_rng(5)
    market = pd.Series(rng.normal(0.007, 0.042, len(index)), index=index, name="market")

    shock = rng.normal(0.0, 0.02, len(index))
    persistent = pd.Series(pd.Series(shock).ewm(alpha=0.2).mean().to_numpy() + 0.003, index=index)

    fit = factor_regression(persistent, market.to_frame(), cfg, "single", n_boot=FAST_BOOT)
    design = sm.add_constant(market)
    plain = sm.OLS(persistent, design).fit()

    assert fit.alpha_t_newey_west != pytest.approx(float(plain.tvalues["const"]), rel=1e-6)


def test_the_interpretation_rules_are_applied_not_left_to_the_reader(synthetic, cfg):
    """§10.2's stated rules: |t| > 2 and |beta| > 0.2."""
    strategy, market = synthetic
    fit = factor_regression(strategy, market.to_frame(), cfg, "single", n_boot=FAST_BOOT)
    reading = interpretation(fit)

    assert reading["realized_beta"] == pytest.approx(0.60, abs=0.05)
    # Beta 0.6 is far outside §10.2's neutrality band, so the reading must say so.
    assert not reading["market_neutral_in_practice"]
    assert "NOT market-neutral" in reading["beta_statement"]
    assert reading["alpha_distinguishable_from_zero"] == (
        abs(fit.alpha_t_newey_west) > ALPHA_T_THRESHOLD
    )


def test_a_zero_alpha_strategy_reads_as_indistinguishable_from_zero(cfg):
    """§10.2 is explicit that this is a legitimate finding, not a failure."""
    index = pd.date_range("2000-01-31", periods=180, freq="ME")
    rng = np.random.default_rng(23)
    market = pd.Series(rng.normal(0.007, 0.042, len(index)), index=index, name="market")
    strategy = 0.30 * market + pd.Series(rng.normal(0.0, 0.02, len(index)), index=index)

    fit = factor_regression(strategy, market.to_frame(), cfg, "single", n_boot=FAST_BOOT)
    reading = interpretation(fit)

    assert not reading["alpha_distinguishable_from_zero"]
    assert reading["alpha_statement"] == "alpha is statistically indistinguishable from zero"


# --------------------------------------------------------------------------
# §16.1 item 8 / §10.5 — the hedge uses trailing data only
# --------------------------------------------------------------------------


def test_the_hedge_ratio_never_uses_the_month_it_hedges(synthetic):
    """§16.1 item 8, stated as a perturbation.

    Rewriting the market return at month `t` must not move the beta applied *at*
    month `t`, because that beta was estimated on months strictly before it. A
    hedge sized with the month it hedges is hindsight, and it would flatter the
    one comparison §10.5 exists to make honest.
    """
    strategy, market = synthetic
    baseline = trailing_beta(strategy, market)

    target = strategy.index[100]
    tampered = market.copy()
    tampered.loc[target:] *= -9.0
    perturbed = trailing_beta(strategy, tampered)

    assert baseline.loc[target] == pytest.approx(perturbed.loc[target])
    assert baseline.loc[:target].equals(perturbed.loc[:target])
    # And the tampering does bite from the next month onward, or this is vacuous.
    following = strategy.index[101]
    assert baseline.loc[following] != pytest.approx(perturbed.loc[following])


def test_the_trailing_beta_is_the_contemporaneous_one_shifted_by_a_month(synthetic):
    """The shift *is* the no-look-ahead property, not a cosmetic alignment."""
    strategy, market = synthetic
    frame = rolling_beta_frame(strategy, market)

    pd.testing.assert_series_equal(
        frame.trailing_beta_usable_at_t.dropna(),
        frame.rolling_beta_through_t.shift(1).dropna(),
        check_names=False,
    )


def test_the_beta_is_nan_until_the_window_is_full(synthetic):
    """A hedge sized on a partial window is a made-up number."""
    strategy, market = synthetic
    beta = trailing_beta(strategy, market, window=ROLLING_BETA_MONTHS)

    assert beta.iloc[:ROLLING_BETA_MONTHS].isna().all()
    assert beta.iloc[ROLLING_BETA_MONTHS:].notna().all()


def test_hedging_removes_the_market_exposure_it_measured(synthetic, cfg):
    """§10.5's purpose: the hedged series must have a beta near zero.

    The synthetic strategy is 0.60 beta by construction, so if hedging does not
    take that out, the hedge is not working — and the hedged-versus-unhedged
    comparison §10.5 calls one of the project's most informative outputs would be
    meaningless.
    """
    strategy, market = synthetic
    variant = hedged_variant(strategy, market)

    unhedged = factor_regression(
        variant.unhedged, market.to_frame(), cfg, "unhedged", n_boot=FAST_BOOT
    )
    hedged = factor_regression(
        variant.hedged, market.to_frame(), cfg, "hedged", n_boot=FAST_BOOT
    )

    assert unhedged.coefficients.at["market", "beta"] == pytest.approx(0.60, abs=0.06)
    assert abs(hedged.coefficients.at["market", "beta"]) < BETA_NEUTRALITY_THRESHOLD
    assert variant.months_hedged == len(strategy) - ROLLING_BETA_MONTHS


def test_the_hedged_series_is_the_stated_arithmetic(synthetic):
    """`r_hedged = r_strategy - beta_trailing * r_SPY`, exactly (§10.5)."""
    strategy, market = synthetic
    variant = hedged_variant(strategy, market)

    expected = variant.unhedged - variant.beta_used * market.reindex(variant.unhedged.index)
    np.testing.assert_allclose(variant.hedged.to_numpy(), expected.to_numpy(), rtol=1e-12)


# --------------------------------------------------------------------------
# §10.3 — the nested ladder
# --------------------------------------------------------------------------


def test_adding_a_factor_cannot_reduce_r_squared(synthetic, cfg):
    """A sanity check on the ladder: nested models must explain weakly more."""
    strategy, market = synthetic
    rng = np.random.default_rng(31)
    extra = pd.Series(rng.normal(0, 0.03, len(strategy)), index=strategy.index, name="extra")

    one = factor_regression(strategy, market.to_frame(), cfg, "one", n_boot=FAST_BOOT)
    two = factor_regression(
        strategy, pd.concat([market, extra], axis=1), cfg, "two", n_boot=FAST_BOOT
    )
    assert two.r_squared >= one.r_squared - 1e-12


def test_alpha_vanishes_when_the_factor_driving_it_is_added(cfg):
    """§10.3's key comparison, on a case where the answer is known.

    A strategy that *is* a momentum position shows positive alpha against the
    market alone and none once momentum is controlled for. That is the exact
    reading §10.3 asks for: if alpha vanishes on adding momentum, the honest
    conclusion is that the macro features contribute nothing beyond it.
    """
    index = pd.date_range("2000-01-31", periods=180, freq="ME")
    rng = np.random.default_rng(41)

    market = pd.Series(rng.normal(0.007, 0.042, len(index)), index=index, name="market")
    momentum = pd.Series(rng.normal(0.006, 0.030, len(index)), index=index, name="momentum")
    strategy = 0.9 * momentum + pd.Series(rng.normal(0, 0.008, len(index)), index=index)

    market_only = factor_regression(strategy, market.to_frame(), cfg, "market", n_boot=FAST_BOOT)
    with_momentum = factor_regression(
        strategy, pd.concat([market, momentum], axis=1), cfg, "market+mom", n_boot=FAST_BOOT
    )

    assert market_only.alpha_annual > with_momentum.alpha_annual
    assert market_only.alpha_is_distinguishable_from_zero
    assert not with_momentum.alpha_is_distinguishable_from_zero


def test_a_regression_with_too_few_months_is_refused(cfg):
    index = pd.date_range("2000-01-31", periods=4, freq="ME")
    strategy = pd.Series([0.01, 0.02, -0.01, 0.0], index=index)
    factors = pd.DataFrame({"a": 1.0, "b": 2.0, "c": 3.0}, index=index)

    with pytest.raises(ValueError, match="cannot support"):
        factor_regression(strategy, factors, cfg, "too-small", n_boot=FAST_BOOT)


def test_the_nested_table_keeps_one_t_statistic_per_rung(synthetic, cfg):
    """§10.3's ladder must not be flattened by the §10.2 summary (v2.10).

    `interpretation()` describes the market-only rung. Broadcasting it across the
    nested table with `.assign(**reading)` overwrote every row's own
    `alpha_t_newey_west` with that one number, so the artifact showed five
    identical t-statistics and §10.3's key comparison — does alpha survive each
    rung — could not be read from it at all. The point estimates were untouched,
    which is why it survived: only the column §10.2 calls "the number that
    determines whether there is a result" was wrong.

    The fix is `single_factor_summary`, which drops the two colliding keys and
    scopes the rest. This test fails against the old writer.
    """
    strategy, market = synthetic
    rng = np.random.default_rng(77)
    momentum = pd.Series(rng.normal(0.006, 0.03, len(strategy)), index=strategy.index, name="mom")

    rungs = [
        factor_regression(strategy, market.to_frame(), cfg, "market", n_boot=FAST_BOOT),
        factor_regression(
            strategy, pd.concat([market, momentum], axis=1), cfg, "market+mom", n_boot=FAST_BOOT
        ),
    ]
    reading = interpretation(rungs[0])
    table = pd.DataFrame([rung.row() for rung in rungs]).assign(**single_factor_summary(reading))

    per_model = [rung.alpha_t_newey_west for rung in rungs]
    assert per_model[0] != pytest.approx(per_model[1]), "fixture must have distinct rungs"
    assert table.alpha_t_newey_west.tolist() == pytest.approx(per_model)

    # The single-factor reading survives, scoped so its scope is legible.
    assert "single_factor_alpha_statement" in table.columns
    assert table.single_factor_realized_beta.nunique() == 1

    # And it can no longer collide with a per-model column.
    assert not set(single_factor_summary(reading)) & set(rungs[0].row())
