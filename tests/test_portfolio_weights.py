"""Portfolio construction (DESIGN.md §8, §16.2 item 5).

§8 locks one portfolio and §12 varies its breadth over four values, one of which
— `long-only-2` — is not dollar-neutral. v2.1 item 12 recorded that fact *before*
any of this was written, precisely so the grid and the invariant tests would not
be discovered to be in conflict at runtime. This file is where that promise is
kept: the weight identity is parameterized by breadth, and the funded breadth
asserts its own identity rather than failing the dollar-neutral one.

The other thing asserted here is the equivalence v2.8 relies on: for a
dollar-neutral book, valuing the portfolio on absolute sector returns and on
relative ones gives **the same number**, because the benchmark terms cancel. One
code path is only safe if that is true, so it is checked rather than argued.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio import (
    BREADTH_GRID,
    GROSS_EXPOSURE,
    LOCKED_BREADTH,
    NEUTRAL_LEG_WEIGHT,
    Breadth,
    equal_weight_long_only,
    expected_identity,
    portfolio_returns,
    random_weights,
    turnover,
    weight_identity,
    weights_from_ranks,
)
from src.ranking import rank_predictions


@pytest.fixture
def toy_ranks(cfg):
    """Three months of unambiguous rankings, 1 = best."""
    months = pd.DatetimeIndex(["2012-01-31", "2012-02-29", "2012-03-31"], name="month")
    predicted = pd.DataFrame(
        [
            [9.0, 8, 7, 6, 5, 4, 3, 2, 1],
            [9.0, 8, 7, 6, 5, 4, 3, 2, 1],
            [1.0, 2, 3, 4, 5, 6, 7, 8, 9],
        ],
        index=months,
        columns=cfg.sectors,
    )
    return rank_predictions(predicted)


# --------------------------------------------------------------------------
# §8 — the locked portfolio
# --------------------------------------------------------------------------


def test_the_locked_breadth_is_section_8s_table(toy_ranks, cfg):
    """+25%, +25%, five zeros, −25%, −25% — §8 exactly."""
    weights = weights_from_ranks(toy_ranks, LOCKED_BREADTH)
    row = weights.iloc[0]

    assert sorted(row.round(12).unique()) == [-0.25, 0.0, 0.25]
    assert (row > 0).sum() == 2 and (row < 0).sum() == 2 and (row == 0).sum() == 5
    assert row[cfg.sectors[0]] == pytest.approx(0.25)
    assert row[cfg.sectors[-1]] == pytest.approx(-0.25)


def test_gross_exposure_is_one_hundred_percent_at_every_breadth(toy_ranks):
    """100% gross is the constant across §12's breadth axis; the split is not."""
    for breadth in BREADTH_GRID:
        weights = weights_from_ranks(toy_ranks, breadth)
        assert weights.abs().sum(axis=1).round(12).eq(GROSS_EXPOSURE).all(), breadth.name


# --------------------------------------------------------------------------
# §16.2 item 5 — the weight identity, parameterized by breadth (v2.1 item 12)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("breadth", BREADTH_GRID, ids=lambda b: b.name)
def test_weight_identity_holds_in_every_month(toy_ranks, breadth):
    """Each breadth asserts **its own** identity, not the dollar-neutral one.

    Dollar-neutral: long +0.5, short −0.5, absolute 1.0, net 0.
    `long-only-2`:  long +1.0, no shorts, absolute 1.0, net 1.0.

    A single hard-coded expectation would fail on `long-only-2` by construction,
    which is exactly the conflict v2.1 item 12 wrote down in advance.
    """
    weights = weights_from_ranks(toy_ranks, breadth)
    identity = weight_identity(weights, breadth)
    expected = expected_identity(breadth)

    for column, value in expected.items():
        assert identity[column].round(12).eq(value).all(), (
            f"{breadth.name}: {column} is not {value} in every month "
            f"(saw {sorted(identity[column].round(12).unique())})."
        )


def test_the_funded_breadth_is_marked_as_such(cfg):
    """`long-only-2` must declare a funded return basis, not an excess one (§9.3, v2.8)."""
    assert Breadth(2, 0).return_basis == "total_funded"
    assert Breadth(2, 2).return_basis == "excess_dollar_neutral"
    assert not Breadth(2, 0).dollar_neutral
    assert Breadth(2, 2).dollar_neutral


def test_a_breadth_that_would_overlap_the_legs_is_refused(toy_ranks):
    with pytest.raises(ValueError, match="overlapping"):
        weights_from_ranks(toy_ranks, Breadth(5, 5))


def test_a_degenerate_breadth_is_refused():
    with pytest.raises(ValueError, match="not a portfolio"):
        Breadth(0, 2)


# --------------------------------------------------------------------------
# v2.8 — absolute and relative returns agree for a dollar-neutral book
# --------------------------------------------------------------------------


@pytest.mark.parametrize("breadth", [b for b in BREADTH_GRID if b.dollar_neutral],
                         ids=lambda b: b.name)
def test_dollar_neutral_returns_are_identical_on_absolute_and_relative(
    pretest_panel, cfg, breadth
):
    """The equivalence v2.8's single code path rests on.

    `0.25(rrel_1 + rrel_2 − rrel_8 − rrel_9) = 0.25(r_1 + r_2 − r_8 − r_9)`,
    because the four benchmark terms cancel `+1 +1 −1 −1 = 0`. True for any
    dollar-neutral breadth, not just 2/2 — which is why this is parameterized.
    """
    months = pretest_panel.index[-60:]
    rng = np.random.default_rng(4)
    predicted = pd.DataFrame(
        rng.normal(size=(len(months), len(cfg.sectors))), index=months, columns=cfg.sectors
    )
    weights = weights_from_ranks(rank_predictions(predicted), breadth)

    absolute = pretest_panel.loc[months, [f"r_{s}" for s in cfg.sectors]]
    absolute.columns = list(cfg.sectors)
    relative = pretest_panel.loc[months, [f"rrel_{s}" for s in cfg.sectors]]
    relative.columns = list(cfg.sectors)

    pd.testing.assert_series_equal(
        portfolio_returns(weights, absolute),
        portfolio_returns(weights, relative),
        check_names=False,
        rtol=1e-12,
        atol=1e-15,
    )


def test_a_funded_book_is_not_invariant_to_that_choice(pretest_panel, cfg):
    """The control: for `long-only-2` the benchmark terms do **not** cancel.

    Without this, the test above would look like a general property of the
    engine rather than a property of dollar-neutrality, and the v2.8 decision to
    value everything on absolute returns would look arbitrary.
    """
    months = pretest_panel.index[-60:]
    rng = np.random.default_rng(4)
    predicted = pd.DataFrame(
        rng.normal(size=(len(months), len(cfg.sectors))), index=months, columns=cfg.sectors
    )
    weights = weights_from_ranks(rank_predictions(predicted), Breadth(2, 0))

    absolute = pretest_panel.loc[months, [f"r_{s}" for s in cfg.sectors]]
    absolute.columns = list(cfg.sectors)
    relative = pretest_panel.loc[months, [f"rrel_{s}" for s in cfg.sectors]]
    relative.columns = list(cfg.sectors)

    difference = portfolio_returns(weights, absolute) - portfolio_returns(weights, relative)
    # The difference is exactly the benchmark return, every month.
    np.testing.assert_allclose(
        difference.to_numpy(),
        pretest_panel.loc[months, f"r_{cfg.benchmark}"].to_numpy(),
        rtol=1e-12,
    )


# --------------------------------------------------------------------------
# Turnover (§9.1's charging basis)
# --------------------------------------------------------------------------


def test_establishing_the_book_counts_as_turnover(toy_ranks):
    """§16.1 item 5: a cost is due whenever weights change, including from nothing."""
    weights = weights_from_ranks(toy_ranks, LOCKED_BREADTH)
    moves = turnover(weights)

    assert moves.iloc[0] == pytest.approx(1.0)
    assert moves.iloc[1] == pytest.approx(0.0)  # unchanged month
    assert moves.iloc[2] == pytest.approx(2.0)  # full reversal


def test_equal_weight_long_only_holds_everything_and_trades_once(cfg):
    """§14's trivial alternative: 1/n everywhere, no turnover after month one."""
    months = pd.date_range("2012-01-31", periods=4, freq="ME")
    weights = equal_weight_long_only(months, list(cfg.sectors))

    assert weights.sum(axis=1).round(12).eq(1.0).all()
    assert (weights < 0).sum().sum() == 0
    assert turnover(weights).iloc[0] == pytest.approx(1.0)
    assert turnover(weights).iloc[1:].eq(0.0).all()


def test_random_books_obey_the_same_identities(cfg):
    """§16.2 item 2's baseline must go through the same engine, or it tests nothing."""
    months = pd.date_range("2012-01-31", periods=24, freq="ME")
    weights = random_weights(months, list(cfg.sectors), LOCKED_BREADTH, seed=1)
    identity = weight_identity(weights, LOCKED_BREADTH)

    assert identity.long_sum.round(12).eq(NEUTRAL_LEG_WEIGHT).all()
    assert identity.short_sum.round(12).eq(-NEUTRAL_LEG_WEIGHT).all()
    assert identity.gross.round(12).eq(1.0).all()
    # And it really does move around, or it is not a random ranking.
    assert turnover(weights).iloc[1:].mean() > 0.5


def test_a_missing_sector_return_is_an_error_not_a_silent_zero(cfg):
    """A positional join or a hole would value a held position at nothing."""
    months = pd.date_range("2012-01-31", periods=3, freq="ME")
    weights = pd.DataFrame(1.0 / 9, index=months, columns=cfg.sectors)

    returns = pd.DataFrame(0.01, index=months, columns=cfg.sectors)
    returns.iloc[1, 0] = np.nan
    with pytest.raises(ValueError, match="Missing returns"):
        portfolio_returns(weights, returns)

    with pytest.raises(KeyError, match="No return series"):
        portfolio_returns(weights, returns.drop(columns=[cfg.sectors[0]]))
