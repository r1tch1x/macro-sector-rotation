"""The full cost model (DESIGN.md §9).

v1 charged only a spread. A real dollar-neutral long-short book pays three
things, and §9 says so:

    §9.1  trading    c * sum_i |w_i,t - w_i,t-1|            c = 5bp, locked
    §9.2  borrow     (b/12) * sum_i max(0, -w_i,t)          b = 40bp/yr, locked
    §9.3  collateral the risk-free rate on posted capital   recorded, NOT added

**The §9.3 rule is the one to get right.** A dollar-neutral book posts collateral
that earns roughly the risk-free rate, and over 2016-2025 that ranged from ~0% to
~5.4% — a large, time-varying contribution with nothing to do with model skill.
§9 resolves this by reporting the strategy return as an **excess** return, i.e.
excluding collateral interest, and then **not subtracting the risk-free rate
again** when computing a Sharpe ratio. The interest is still computed and
reported here, so a reader can see what was left out.

**And the exception to it** *(v2.8)*. That rule is written for a dollar-neutral
book. `long-only-2` in §12's grid and §14's equal-weight baseline are **funded**:
100% long, no offsetting short, no collateral posted. Their returns are total
returns, so for those the risk-free rate **is** subtracted before a Sharpe ratio.
Over a window spanning 0%-5.4% rates, applying the dollar-neutral rule to a
funded comparison would hand it roughly 5%/yr for free — §9.3's own error in the
opposite direction. `RETURN_BASIS_*` records which treatment a series received
and travels with it into every artifact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config

BP = 10_000.0
MONTHS_PER_YEAR = 12

# Which convention a return series was built under (v2.8). Carried in a
# `return_basis` column so a Sharpe ratio can never be compared across the two
# without the difference being visible.
RETURN_BASIS_EXCESS = "excess_dollar_neutral"
RETURN_BASIS_FUNDED = "total_funded"


@dataclass(frozen=True)
class CostModel:
    """§9's locked parameters and the arithmetic that applies them.

    Locked defaults come from `config.yaml: costs`, which exists so the app can
    display them and §9.1's `trading_bp` sweep can vary one leg. Changing a
    locked value is a design change, not a configuration tweak (CLAUDE.md).
    """

    trading_bp: float = 5.0
    borrow_bp_per_year: float = 40.0
    collateral_capital: float = 1.0

    @classmethod
    def from_config(cls, cfg: Config, trading_bp: float | None = None) -> "CostModel":
        costs = cfg.costs
        return cls(
            trading_bp=float(costs["trading_bp"] if trading_bp is None else trading_bp),
            borrow_bp_per_year=float(costs["borrow_bp_per_year"]),
            collateral_capital=float(costs["collateral_capital"]),
        )

    # ---- §9.1 ----------------------------------------------------------------

    def trading_cost(self, turnover: pd.Series) -> pd.Series:
        """`c * sum_i |w_i,t - w_i,t-1|`, charged in the month the weights move.

        Turnover is supplied rather than derived so the caller owns the
        definition of "what changed" — including the first month, where the cost
        of *establishing* the book is real and is charged (§16.1 item 5).
        """
        return (self.trading_bp / BP) * turnover.astype(float)

    # ---- §9.2 ----------------------------------------------------------------

    def borrow_cost(self, weights: pd.DataFrame) -> pd.Series:
        """`(b/12) * sum_i max(0, -w_i,t)` — the annual rate on the short leg.

        Zero for a long-only book, which borrows nothing. Sector SPDRs are liquid
        and generally easy to borrow; §9.2 calls 30-60bp reasonable and locks 40.
        """
        short_notional = weights.clip(upper=0.0).abs().sum(axis=1)
        return (self.borrow_bp_per_year / BP / MONTHS_PER_YEAR) * short_notional

    # ---- §9.3 ----------------------------------------------------------------

    def collateral_interest(self, risk_free_annual_pct: pd.Series) -> pd.Series:
        """Interest the posted collateral would have earned — **reported, not added**.

        `risk_free_annual_pct` is `DGS3MO` in percent, as it arrives from FRED.
        This is deliberately never folded into the net return: §9.3 wants the
        strategy series to *be* an excess return so that the Sharpe ratio does not
        double-subtract. Computing it anyway is what lets the Methodology page say
        how large the thing left out was.
        """
        return (risk_free_annual_pct.astype(float) / 100.0 / MONTHS_PER_YEAR) * self.collateral_capital

    # ---- §9.4 ----------------------------------------------------------------

    def apply(
        self,
        gross: pd.Series,
        turnover: pd.Series,
        weights: pd.DataFrame,
        risk_free_annual_pct: pd.Series | None = None,
    ) -> pd.DataFrame:
        """All components plus the net return, one row per month.

        `net = gross - trading - borrow`. Collateral interest appears as its own
        column and is **not** in `net`, per §9.3.
        """
        trading = self.trading_cost(turnover)
        borrow = self.borrow_cost(weights)
        frame = pd.DataFrame(
            {
                "gross": gross.astype(float),
                "trading_cost": trading,
                "borrow_cost": borrow,
                "total_cost": trading + borrow,
                "net": gross.astype(float) - trading - borrow,
                "turnover": turnover.astype(float),
            }
        )
        frame["collateral_interest_excluded"] = (
            self.collateral_interest(risk_free_annual_pct.reindex(frame.index))
            if risk_free_annual_pct is not None
            else np.nan
        )
        return frame

    # ---- Reporting -----------------------------------------------------------

    def annualized_drag(self, components: pd.DataFrame) -> dict[str, float]:
        """§9.4's separate annualized numbers: trading, borrow, total, turnover."""
        return {
            "trading_cost_annual": float(components.trading_cost.mean() * MONTHS_PER_YEAR),
            "borrow_cost_annual": float(components.borrow_cost.mean() * MONTHS_PER_YEAR),
            "total_cost_annual": float(components.total_cost.mean() * MONTHS_PER_YEAR),
            "turnover_monthly_mean": float(components.turnover.mean()),
            "turnover_annual": float(components.turnover.mean() * MONTHS_PER_YEAR),
            "collateral_interest_annual_excluded": float(
                components.collateral_interest_excluded.mean() * MONTHS_PER_YEAR
            ),
            "trading_bp": self.trading_bp,
            "borrow_bp_per_year": self.borrow_bp_per_year,
        }


def excess_return(
    returns: pd.Series, basis: str, risk_free_annual_pct: pd.Series | None = None
) -> pd.Series:
    """Convert a return series to an excess basis for Sharpe-ratio purposes (v2.8).

    - `RETURN_BASIS_EXCESS` — already excess (§9.3). Returned unchanged. Passing
      a risk-free series here would be the double-subtraction §9.3 warns about,
      so it is ignored rather than quietly applied.
    - `RETURN_BASIS_FUNDED` — a funded long-only book. The risk-free rate is
      subtracted, and it is an error to ask for this without supplying one.
    """
    if basis == RETURN_BASIS_EXCESS:
        return returns.astype(float)

    if basis != RETURN_BASIS_FUNDED:
        raise ValueError(
            f"Unknown return basis {basis!r}; expected {RETURN_BASIS_EXCESS!r} "
            f"or {RETURN_BASIS_FUNDED!r}."
        )
    if risk_free_annual_pct is None:
        raise ValueError(
            "A funded long-only series needs the risk-free rate subtracted before a "
            "Sharpe ratio (§9.3, v2.8), but none was supplied. Not subtracting would "
            "credit the book with the cash rate it never earned."
        )

    monthly = risk_free_annual_pct.reindex(returns.index).astype(float) / 100.0 / MONTHS_PER_YEAR
    return returns.astype(float) - monthly
