"""Portfolio construction from rankings (DESIGN.md §8).

§8 locks one portfolio: with nine sectors, long the top two at +25% each, short
the bottom two at −25% each, five zeros in the middle. 100% gross, 0% net,
monthly rebalance, equal weight within each leg.

    r_gross,t+1 = 0.25*(r_1 + r_2 - r_8 - r_9)

Breadth is **parameterized rather than hard-coded**, because §12's
specification-uncertainty grid varies it over {1/1, 2/2, 3/3, long-only-2} and
v2.1 item 12 recorded, before any of this was written, that `long-only-2` breaks
two invariants: it is not dollar-neutral, so §16.2 item 5's weight identity must
be stated per breadth, and it carries a market beta near 1 with a different
§9.3 collateral treatment. Both are handled explicitly here.

**Returns are computed from absolute sector returns** *(v2.8)*. For every
dollar-neutral breadth this is provably identical to using relative returns —
the benchmark terms cancel, `0.25(rrel_1+rrel_2-rrel_8-rrel_9)` equals
`0.25(r_1+r_2-r_8-r_9)` exactly — and for `long-only-2` and §14's equal-weight
baseline, which are not dollar-neutral, only the absolute version is correct.
One path that is provably the same thing for the locked breadth beats two paths
that agree until they do not. `tests/test_portfolio_weights.py` asserts the
equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .costs import RETURN_BASIS_EXCESS, RETURN_BASIS_FUNDED

# §8: 100% gross exposure. A dollar-neutral book splits that 50/50 across the
# legs; a funded long-only book puts all of it on the long side.
GROSS_EXPOSURE = 1.0
NEUTRAL_LEG_WEIGHT = GROSS_EXPOSURE / 2.0


@dataclass(frozen=True)
class Breadth:
    """How many names each leg holds. `n_short = 0` is §12's `long-only-2`."""

    n_long: int
    n_short: int

    def __post_init__(self) -> None:
        if self.n_long < 1 or self.n_short < 0:
            raise ValueError(f"Breadth({self.n_long}, {self.n_short}) is not a portfolio.")

    @property
    def dollar_neutral(self) -> bool:
        return self.n_short > 0

    @property
    def name(self) -> str:
        return f"{self.n_long}/{self.n_short}" if self.dollar_neutral else f"long-only-{self.n_long}"

    @property
    def return_basis(self) -> str:
        """Which §9.3 convention this breadth's returns follow (v2.8).

        A dollar-neutral book's return is already an excess return and the
        risk-free rate must not be subtracted from it again. A funded long-only
        book's is a total return and the risk-free rate must be.
        """
        return RETURN_BASIS_EXCESS if self.dollar_neutral else RETURN_BASIS_FUNDED


# §7.4's locked breadth. Not an axis of the selection grid — fixed a priori on
# economic grounds, and an axis only in §12's 192-configuration space.
LOCKED_BREADTH = Breadth(2, 2)

# §12's breadth axis, in the order §12 lists it.
BREADTH_GRID = (Breadth(1, 1), Breadth(2, 2), Breadth(3, 3), Breadth(2, 0))


def weights_from_ranks(ranks: pd.DataFrame, breadth: Breadth = LOCKED_BREADTH) -> pd.DataFrame:
    """Month-by-month portfolio weights implied by a ranking (§8).

    `ranks` is months x sectors with 1 = highest predicted relative return.

    At the locked 2/2 breadth on nine sectors this is §8's table exactly:
    +25%, +25%, five zeros, −25%, −25%. At `long-only-2` the long leg carries the
    whole 100% gross and there are no shorts, which is the identity v2.1 item 12
    requires that configuration to assert instead of §16.2 item 5's.
    """
    n_sectors = ranks.shape[1]
    if breadth.n_long + breadth.n_short > n_sectors:
        raise ValueError(
            f"Breadth {breadth.name} does not fit {n_sectors} sectors without overlapping legs."
        )

    weights = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
    long_leg = NEUTRAL_LEG_WEIGHT if breadth.dollar_neutral else GROSS_EXPOSURE

    weights[ranks <= breadth.n_long] = long_leg / breadth.n_long
    if breadth.dollar_neutral:
        weights[ranks > n_sectors - breadth.n_short] = -NEUTRAL_LEG_WEIGHT / breadth.n_short
    return weights


def equal_weight_long_only(index: pd.Index, sectors: list[str]) -> pd.DataFrame:
    """§14's trivial alternative: 1/n in every sector, every month.

    The baseline any investor actually has. Funded, so its returns are total
    returns (§9.3, v2.8) and its turnover is zero after the first month.
    """
    return pd.DataFrame(GROSS_EXPOSURE / len(sectors), index=index, columns=sectors)


def turnover(weights: pd.DataFrame) -> pd.Series:
    """`sum_i |w_i,t - w_i,t-1|`, the quantity §9.1 charges against.

    The first month is measured against an empty book, so it carries the cost of
    *establishing* the position. That is real — a strategy that has to be put on
    pays for putting it on — and §16.1 item 5 requires a cost whenever weights
    change, which includes the change from nothing.
    """
    previous = weights.shift(1).fillna(0.0)
    return (weights - previous).abs().sum(axis=1)


def portfolio_returns(weights: pd.DataFrame, absolute_returns: pd.DataFrame) -> pd.Series:
    """Gross portfolio return, `sum_i w_i,t * r_i,t` (§8).

    `absolute_returns` are total sector returns `r_i`, not relative ones — see
    the module docstring. Columns are aligned by label; a missing sector is an
    error rather than a silent zero, because a positional join would produce a
    plausible wrong answer.
    """
    missing = [c for c in weights.columns if c not in absolute_returns.columns]
    if missing:
        raise KeyError(f"No return series for {missing}; cannot value the portfolio.")

    aligned = absolute_returns.reindex(index=weights.index, columns=weights.columns)
    if aligned.isna().any().any():
        holes = aligned.columns[aligned.isna().any()].tolist()
        raise ValueError(
            f"Missing returns for {holes} in months the portfolio holds positions. "
            "A NaN here would silently value a position at zero."
        )
    return (weights * aligned).sum(axis=1)


def weight_identity(weights: pd.DataFrame, breadth: Breadth = LOCKED_BREADTH) -> pd.DataFrame:
    """Per-month leg sums and gross exposure, for §16.2 item 5.

    Returned rather than asserted so a caller can report the whole picture; the
    assertion lives in `tests/test_portfolio_weights.py`, parameterized by
    breadth as v2.1 item 12 requires.
    """
    return pd.DataFrame(
        {
            "long_sum": weights.clip(lower=0.0).sum(axis=1),
            "short_sum": weights.clip(upper=0.0).sum(axis=1),
            "gross": weights.abs().sum(axis=1),
            "net": weights.sum(axis=1),
            "n_long": (weights > 0).sum(axis=1),
            "n_short": (weights < 0).sum(axis=1),
        }
    )


def expected_identity(breadth: Breadth = LOCKED_BREADTH) -> dict[str, float]:
    """What `weight_identity` must show for `breadth` (§16.2 item 5, v2.1)."""
    if breadth.dollar_neutral:
        return {
            "long_sum": NEUTRAL_LEG_WEIGHT,
            "short_sum": -NEUTRAL_LEG_WEIGHT,
            "gross": GROSS_EXPOSURE,
            "net": 0.0,
            "n_long": float(breadth.n_long),
            "n_short": float(breadth.n_short),
        }
    return {
        "long_sum": GROSS_EXPOSURE,
        "short_sum": 0.0,
        "gross": GROSS_EXPOSURE,
        "net": GROSS_EXPOSURE,
        "n_long": float(breadth.n_long),
        "n_short": 0.0,
    }


def random_weights(
    index: pd.Index, sectors: list[str], breadth: Breadth, seed: int
) -> pd.DataFrame:
    """§14/§16.2's random-ranking baseline: shuffle the ranking every month.

    Uses the same `weights_from_ranks` path as the model, so the resulting book
    is subject to the same identities and the same §9 costs. That is the point of
    §16.2 item 2 — random rankings must earn nothing *and still pay cost drag*,
    which only tests the engine if they go through the engine.
    """
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame(
        rng.random((len(index), len(sectors))), index=index, columns=sectors
    )
    return weights_from_ranks(draws.rank(axis=1, ascending=False, method="first"), breadth)
