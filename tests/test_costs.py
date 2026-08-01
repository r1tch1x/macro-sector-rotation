"""The cost model (DESIGN.md §9, §16.2 item 4).

§9's three components are simple arithmetic, which is exactly why they are worth
testing: an error here does not crash, it quietly moves the headline number.

The load-bearing test in this file is `test_a_funded_book_has_the_risk_free_rate
_subtracted`. §9.3 says to report the strategy as an excess return and then *not*
subtract the risk-free rate again when computing a Sharpe ratio — advice written
for a dollar-neutral book, and wrong for a funded long-only one. Over a window
spanning 0%-5.4% rates, applying the dollar-neutral rule to §14's equal-weight
baseline would hand it roughly 5%/yr for free and make the strategy look worse
than it is by comparison. Both directions of that error are checked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.costs import (
    BP,
    MONTHS_PER_YEAR,
    RETURN_BASIS_EXCESS,
    RETURN_BASIS_FUNDED,
    CostModel,
    excess_return,
)
from src.portfolio import LOCKED_BREADTH, Breadth, weights_from_ranks
from src.ranking import (
    DIAGNOSTIC_BORROW_COST_BP_PER_YEAR,
    DIAGNOSTIC_TRADING_COST_BP,
    rank_predictions,
)


@pytest.fixture
def model(cfg):
    return CostModel.from_config(cfg)


@pytest.fixture
def dollar_neutral_weights(cfg):
    months = pd.DatetimeIndex(["2012-01-31", "2012-02-29", "2012-03-31"], name="month")
    predicted = pd.DataFrame(
        [[9.0, 8, 7, 6, 5, 4, 3, 2, 1]] * 3, index=months, columns=cfg.sectors
    )
    return weights_from_ranks(rank_predictions(predicted), LOCKED_BREADTH)


# --------------------------------------------------------------------------
# The locked parameters
# --------------------------------------------------------------------------


def test_the_locked_parameters_are_section_9s(model):
    """`c = 5bp` (§9.1) and `b = 40bp/yr` (§9.2), from `config.yaml`."""
    assert model.trading_bp == 5.0
    assert model.borrow_bp_per_year == 40.0


def test_the_phase_3_diagnostic_constants_still_match_the_cost_model(model):
    """`ranking.py`'s cost-adjusted diagnostic predates `costs.py` and must agree.

    The §7.4 criterion is gross, and the diagnostic beside it was written before
    this module existed. Two copies of a locked parameter is one copy too many,
    so this asserts they have not drifted rather than trusting that nobody edited
    one of them.
    """
    assert DIAGNOSTIC_TRADING_COST_BP == model.trading_bp
    assert DIAGNOSTIC_BORROW_COST_BP_PER_YEAR == model.borrow_bp_per_year


# --------------------------------------------------------------------------
# §9.1 trading, §9.2 borrow
# --------------------------------------------------------------------------


def test_trading_cost_is_c_times_turnover(model):
    """§9.1 verbatim: `c * sum_i |w_i,t - w_i,t-1|`."""
    turnover = pd.Series([0.0, 1.0, 2.0, 0.5])
    charged = model.trading_cost(turnover)

    np.testing.assert_allclose(charged.to_numpy(), turnover.to_numpy() * 5.0 / BP)
    assert charged.iloc[0] == 0.0


def test_borrow_cost_is_charged_on_the_short_leg_only(model, dollar_neutral_weights):
    """§9.2: `(b/12) * sum_i max(0, -w_i,t)`, which is 50% for a neutral book."""
    charged = model.borrow_cost(dollar_neutral_weights)
    expected = 40.0 / BP / MONTHS_PER_YEAR * 0.5

    np.testing.assert_allclose(charged.to_numpy(), expected)


def test_a_long_only_book_borrows_nothing(cfg):
    """No shorts, no borrow. §12's `long-only-2` must not be charged for one."""
    months = pd.DatetimeIndex(["2012-01-31", "2012-02-29"], name="month")
    predicted = pd.DataFrame([[9.0, 8, 7, 6, 5, 4, 3, 2, 1]] * 2, index=months, columns=cfg.sectors)
    weights = weights_from_ranks(rank_predictions(predicted), Breadth(2, 0))

    assert CostModel().borrow_cost(weights).eq(0.0).all()


# --------------------------------------------------------------------------
# §9.3 collateral — recorded, never added
# --------------------------------------------------------------------------


def test_collateral_interest_is_computed_but_kept_out_of_the_net_return(
    model, dollar_neutral_weights
):
    """§9.3's whole point: the series must *be* an excess return.

    The interest is reported so a reader can see what was left out, and adding it
    would make every downstream Sharpe ratio a double-count once the risk-free
    rate is not subtracted again.
    """
    gross = pd.Series([0.01, -0.02, 0.03], index=dollar_neutral_weights.index)
    turnover = pd.Series([1.0, 0.0, 0.5], index=dollar_neutral_weights.index)
    risk_free = pd.Series([5.4, 5.4, 5.4], index=dollar_neutral_weights.index)

    components = model.apply(gross, turnover, dollar_neutral_weights, risk_free)

    np.testing.assert_allclose(
        components.net.to_numpy(),
        (gross - components.trading_cost - components.borrow_cost).to_numpy(),
    )
    assert (components.collateral_interest_excluded > 0).all()
    # A 5.4% annual rate on 100% capital is 45bp a month, which is large enough
    # that a mistaken inclusion would be unmissable — which is the point.
    np.testing.assert_allclose(
        components.collateral_interest_excluded.to_numpy(), 0.054 / 12, rtol=1e-12
    )


def test_net_is_gross_less_both_charged_components(model, dollar_neutral_weights):
    gross = pd.Series([0.02, 0.01, -0.01], index=dollar_neutral_weights.index)
    turnover = pd.Series([1.0, 0.5, 2.0], index=dollar_neutral_weights.index)
    components = model.apply(gross, turnover, dollar_neutral_weights)

    assert (components.net < components.gross).all(), "Costs must reduce the return."
    np.testing.assert_allclose(
        components.total_cost.to_numpy(),
        (components.trading_cost + components.borrow_cost).to_numpy(),
    )


# --------------------------------------------------------------------------
# §9.3's exception for funded books (v2.8)
# --------------------------------------------------------------------------


def test_a_dollar_neutral_series_is_left_alone(model):
    """Already an excess return — subtracting again is §9.3's named error."""
    returns = pd.Series([0.01, 0.02], index=pd.date_range("2012-01-31", periods=2, freq="ME"))
    risk_free = pd.Series([5.0, 5.0], index=returns.index)

    pd.testing.assert_series_equal(
        excess_return(returns, RETURN_BASIS_EXCESS, risk_free), returns.astype(float)
    )


def test_a_funded_book_has_the_risk_free_rate_subtracted():
    """The v2.8 exception, and the size of the error it prevents.

    A funded long-only book earns a total return and posts no collateral. Leaving
    the risk-free rate in would credit it with cash interest it never earned —
    about 5%/yr at the top of the test window's range — and §14's equal-weight
    baseline would beat the strategy on an accounting convention.
    """
    index = pd.date_range("2012-01-31", periods=12, freq="ME")
    returns = pd.Series(0.01, index=index)
    risk_free = pd.Series(5.4, index=index)

    converted = excess_return(returns, RETURN_BASIS_FUNDED, risk_free)

    np.testing.assert_allclose(converted.to_numpy(), 0.01 - 0.054 / 12, rtol=1e-12)
    annual_gap = (returns.mean() - converted.mean()) * 12
    assert annual_gap == pytest.approx(0.054, rel=1e-9)


def test_a_funded_book_without_a_risk_free_series_is_refused():
    """Silently skipping the subtraction is the error; failing loudly is not."""
    returns = pd.Series([0.01], index=pd.date_range("2012-01-31", periods=1, freq="ME"))
    with pytest.raises(ValueError, match="needs the risk-free rate"):
        excess_return(returns, RETURN_BASIS_FUNDED, None)


def test_an_unknown_return_basis_is_refused():
    returns = pd.Series([0.01], index=pd.date_range("2012-01-31", periods=1, freq="ME"))
    with pytest.raises(ValueError, match="Unknown return basis"):
        excess_return(returns, "whatever", None)


# --------------------------------------------------------------------------
# §16.2 item 4 — cost monotonicity
# --------------------------------------------------------------------------


@pytest.mark.parametrize("trading_bp", [0, 5, 10, 20])
def test_the_trading_sweep_values_are_all_usable(cfg, trading_bp):
    """§9.1 says the app can test 0/5/10/20bp; all four must build a model."""
    assert trading_bp in cfg.costs["trading_bp_sweep"]
    assert CostModel.from_config(cfg, trading_bp=trading_bp).trading_bp == float(trading_bp)


def test_net_return_is_strictly_decreasing_in_the_cost_parameter(cfg, dollar_neutral_weights):
    """§16.2 item 4, on the cost model directly.

    Strictly decreasing, not merely non-increasing — with non-zero turnover a
    higher `c` must actually cost something. A net return that ignored `c` would
    pass a non-strict check.
    """
    gross = pd.Series([0.02, 0.01, -0.01], index=dollar_neutral_weights.index)
    turnover = pd.Series([1.0, 0.5, 2.0], index=dollar_neutral_weights.index)

    means = []
    for trading_bp in cfg.costs["trading_bp_sweep"]:
        model = CostModel.from_config(cfg, trading_bp=trading_bp)
        means.append(model.apply(gross, turnover, dollar_neutral_weights).net.mean())

    assert all(later < earlier for earlier, later in zip(means, means[1:])), means


def test_zero_cost_leaves_the_gross_return_intact_apart_from_borrow(
    cfg, dollar_neutral_weights
):
    """At `c = 0` only §9.2's borrow charge remains, which is the correct floor."""
    gross = pd.Series([0.02, 0.01, -0.01], index=dollar_neutral_weights.index)
    turnover = pd.Series([1.0, 0.5, 2.0], index=dollar_neutral_weights.index)

    model = CostModel.from_config(cfg, trading_bp=0)
    components = model.apply(gross, turnover, dollar_neutral_weights)

    assert components.trading_cost.eq(0.0).all()
    assert (components.borrow_cost > 0).all()


def test_annualized_drag_reports_the_components_separately(model, dollar_neutral_weights):
    """§9.4: trading, borrow, turnover and total cost drag as separate numbers."""
    gross = pd.Series([0.02, 0.01, -0.01], index=dollar_neutral_weights.index)
    turnover = pd.Series([1.0, 0.5, 2.0], index=dollar_neutral_weights.index)
    risk_free = pd.Series([2.0, 2.0, 2.0], index=dollar_neutral_weights.index)

    drag = model.annualized_drag(model.apply(gross, turnover, dollar_neutral_weights, risk_free))

    assert drag["total_cost_annual"] == pytest.approx(
        drag["trading_cost_annual"] + drag["borrow_cost_annual"]
    )
    assert drag["turnover_annual"] == pytest.approx(drag["turnover_monthly_mean"] * 12)
    assert drag["collateral_interest_annual_excluded"] == pytest.approx(0.02, rel=1e-9)
