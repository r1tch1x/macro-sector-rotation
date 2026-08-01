"""Beta/alpha decomposition (DESIGN.md §10).

§10.1 states the problem in one sentence: the strategy is dollar-neutral but not
beta-neutral. XLK's market beta is roughly 1.2 and XLU's roughly 0.5, so a book
that is long tech and short utilities holds zero net dollars and meaningfully
positive net market exposure. With the market compounding through the sample,
that residual beta alone produces a positive Sharpe ratio that has nothing to do
with macro variables.

**Without this decomposition the headline Sharpe ratio is uninterpretable.**

Four exhibits, in the order §10 asks for them:

    §10.2  single-factor   alpha, beta, Newey-West t(alpha), R^2
    §10.3  multi-factor    nested: market -> +momentum -> +size, value
    §10.4  rolling beta    36-month, to show exposure drifting
    §10.5  hedged variant  short SPY at the trailing beta; does alpha survive?

**Two market definitions, deliberately.** §10.2's equation is written on the raw
benchmark return, `r_strategy = alpha + beta*r_SPY + e`, and that is what the
§10.1 argument is about — this project's own benchmark, the one relative returns
are measured against. §10.3's factor model uses the Ken French `Mkt-RF` excess
market factor, because that is what SMB, HML and MOM are constructed alongside
and mixing conventions inside one regression would be an error. For a
dollar-neutral book the two differ by `beta * rf`, which is small when beta is
small and is exactly the quantity §10.5 is testing, so both are reported rather
than one being asserted to stand in for the other.

**On the momentum control** (§10.3). The key comparison is whether alpha survives
adding a momentum factor: momentum is one of the five §6.2 features, so a
strategy whose alpha vanishes once momentum is controlled for is a momentum
strategy wearing a macro coat. Two momentum controls are reported, because they
are different things — French's `MOM` is cross-sectional *single-stock* momentum,
while the strategy's own feature is *relative sector* momentum. §10.3 offers the
panel-derived proxy as an offline fallback; here it is a second control, and if
the two disagree that disagreement is the finding.

**No look-ahead in the hedge** (§10.5, §16.1 item 8). The hedge ratio applied in
month `t+1` is estimated on months through `t` and never includes `t+1` itself.
`trailing_beta` enforces that by construction and `tests/test_no_lookahead.py`
asserts it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import Config
from .metrics import bootstrap_ci, ols_coefficients

# §10.2: Newey-West standard errors with `maxlags=6` on the alpha t-statistic,
# which is "the number that determines whether there is a result".
NEWEY_WEST_LAGS = 6

# §10.4 and §10.5 both use a 36-month trailing window.
ROLLING_BETA_MONTHS = 36

MONTHS_PER_YEAR = 12

# §10.2's interpretation rules, stated in the README and applied here so a
# caller does not have to remember them.
ALPHA_T_THRESHOLD = 2.0
BETA_NEUTRALITY_THRESHOLD = 0.2


def load_factors(cfg: Config, months: pd.DatetimeIndex) -> pd.DataFrame:
    """The §10.3 factor snapshot, aligned to the panel's months.

    The alignment carries one documented approximation (v2.8): French's months
    are calendar months and this project's are anchored on the last SPY trading
    day (§4.3). For monthly equity returns the two coincide, because CRSP monthly
    returns also run last-trading-day to last-trading-day, so the join is on the
    month-end label and the residual mismatch is at most one session. Recorded
    rather than asserted.
    """
    from .data_loader import load_snapshot

    factors, _ = load_snapshot("factors", cfg)
    aligned = factors.reindex(pd.DatetimeIndex(months))

    missing = aligned.isna().any(axis=1)
    if missing.any():
        gap = aligned.index[missing]
        raise ValueError(
            f"No factor observations for {len(gap)} month(s), first {gap[0].date()}. "
            "The French library publishes with a lag; a strategy month with no factor "
            "month cannot be decomposed and must not be silently dropped."
        )
    return aligned


def sector_momentum_factor(monthly_ranking_spread: pd.Series) -> pd.Series:
    """§10.3's panel-derived control: the return of a sector-momentum book.

    Built from the same nine ETFs the strategy trades, by the momentum-only
    baseline of §14 — long the top-ranked sectors by trailing relative momentum,
    short the bottom, same breadth and same costs path. That makes it the control
    that actually matches the strategy's own momentum feature, which French's
    single-stock `MOM` does not.
    """
    return monthly_ranking_spread.rename("sector_momentum")


# --------------------------------------------------------------------------
# §10.2 / §10.3 — factor regressions
# --------------------------------------------------------------------------


@dataclass
class FactorRegression:
    """One decomposition of a strategy return series onto a factor block."""

    name: str
    factors: list[str]
    coefficients: pd.DataFrame
    alpha_monthly: float
    alpha_annual: float
    alpha_t_newey_west: float
    alpha_ci: tuple[float, float]
    r_squared: float
    n_obs: int

    @property
    def alpha_is_distinguishable_from_zero(self) -> bool:
        """§10.2's rule: |t| > 2, on Newey-West errors."""
        return abs(self.alpha_t_newey_west) > ALPHA_T_THRESHOLD

    def row(self) -> dict:
        return {
            "model": self.name,
            "factors": "+".join(self.factors),
            "n_obs": self.n_obs,
            "alpha_monthly": self.alpha_monthly,
            "alpha_annual": self.alpha_annual,
            "alpha_annual_ci_lower": self.alpha_ci[0],
            "alpha_annual_ci_upper": self.alpha_ci[1],
            "alpha_t_newey_west": self.alpha_t_newey_west,
            "alpha_distinguishable_from_zero": self.alpha_is_distinguishable_from_zero,
            "r_squared": self.r_squared,
            **{f"beta_{name}": self.coefficients.at[name, "beta"] for name in self.factors},
            **{f"t_{name}": self.coefficients.at[name, "t_newey_west"] for name in self.factors},
        }


def factor_regression(
    strategy: pd.Series,
    factors: pd.DataFrame,
    cfg: Config,
    name: str,
    n_boot: int | None = None,
) -> FactorRegression:
    """Regress a strategy return series on a factor block (§10.2, §10.3).

    Standard errors are Newey-West with `maxlags=6` per §10.2 — monthly strategy
    returns are autocorrelated and plain OLS errors would overstate the alpha
    t-statistic, which is the one number §10.2 says determines whether there is a
    result.

    The interval on alpha comes from §11.2's stationary bootstrap over jointly
    resampled rows: strategy and factor returns must be drawn together or the
    regression being bootstrapped is not the regression being reported. That
    joint requirement is why v2.1 widened `bootstrap_ci` to accept 2-D input.
    """
    aligned = pd.concat([strategy.rename("strategy"), factors], axis=1).dropna()
    if len(aligned) < len(factors.columns) + 3:
        raise ValueError(
            f"{len(aligned)} complete months cannot support a {len(factors.columns)}-factor "
            "regression."
        )

    names = list(factors.columns)
    design = sm.add_constant(aligned[names], has_constant="add")
    fit = sm.OLS(aligned["strategy"], design).fit(
        cov_type="HAC", cov_kwds={"maxlags": NEWEY_WEST_LAGS}
    )

    ci = bootstrap_ci(
        aligned[["strategy", *names]],
        ols_coefficients,
        n_boot=n_boot if n_boot is not None else int(cfg.bootstrap["n_boot"]),
        block_len=int(cfg.bootstrap["block_len"]),
        alpha=float(cfg.bootstrap["alpha"]),
        seed=int(cfg.bootstrap["seed"]),
    )

    coefficients = pd.DataFrame(
        {
            "beta": [float(fit.params[n]) for n in names],
            "se_newey_west": [float(fit.bse[n]) for n in names],
            "t_newey_west": [float(fit.tvalues[n]) for n in names],
            "ci_lower": [float(np.asarray(ci.lower)[i + 1]) for i in range(len(names))],
            "ci_upper": [float(np.asarray(ci.upper)[i + 1]) for i in range(len(names))],
        },
        index=names,
    )

    return FactorRegression(
        name=name,
        factors=names,
        coefficients=coefficients,
        alpha_monthly=float(fit.params["const"]),
        alpha_annual=float(fit.params["const"]) * MONTHS_PER_YEAR,
        alpha_t_newey_west=float(fit.tvalues["const"]),
        alpha_ci=(
            float(np.asarray(ci.lower)[0]) * MONTHS_PER_YEAR,
            float(np.asarray(ci.upper)[0]) * MONTHS_PER_YEAR,
        ),
        r_squared=float(fit.rsquared),
        n_obs=int(fit.nobs),
    )


def nested_decompositions(
    strategy: pd.Series,
    market: pd.Series,
    french: pd.DataFrame,
    sector_momentum: pd.Series,
    cfg: Config,
    n_boot: int | None = None,
) -> list[FactorRegression]:
    """§10.2 and §10.3's nested ladder, in the order the table reports it.

    §10.3's key comparison is what survives each rung:

    | Alpha measured against          | What survival means                    |
    |---------------------------------|----------------------------------------|
    | market only                     | not just market exposure               |
    | market + momentum               | macro adds beyond the momentum signal  |
    | market + momentum + size, value | not a disguised style tilt             |

    Two momentum rungs are reported rather than one, because French's MOM and the
    panel-derived sector-momentum factor are different controls and the second is
    the one that matches the strategy's own feature.
    """
    blocks = [
        ("market_only_spy", pd.DataFrame({"spy": market})),
        ("market_only_ff", french[["mkt_rf"]]),
        ("market_momentum_ff", french[["mkt_rf", "mom"]]),
        ("market_momentum_sector", pd.concat([french[["mkt_rf"]], sector_momentum], axis=1)),
        (
            "market_momentum_size_value",
            french[["mkt_rf", "mom", "smb", "hml"]],
        ),
    ]
    return [factor_regression(strategy, block, cfg, name, n_boot) for name, block in blocks]


# --------------------------------------------------------------------------
# §10.4 / §10.5 — rolling beta and the hedged variant
# --------------------------------------------------------------------------


def trailing_beta(
    strategy: pd.Series, market: pd.Series, window: int = ROLLING_BETA_MONTHS
) -> pd.Series:
    """Market beta at month `t` estimated on months **strictly before** `t`.

    This is the hedge ratio §10.5 applies, and the strictness is the whole point
    (§16.1 item 8): a hedge sized using the month it hedges is not a hedge, it is
    hindsight, and it would make the hedged variant look better than any real one
    could. The value at `t` uses the `window` months ending at `t-1`, and is
    `NaN` until that many exist.

    `pandas.rolling(...).cov` computes through `t` inclusive, so the result is
    shifted by one month — the shift is the no-look-ahead property, not a
    cosmetic alignment.
    """
    aligned = pd.concat([strategy.rename("s"), market.rename("m")], axis=1).dropna()
    covariance = aligned["s"].rolling(window, min_periods=window).cov(aligned["m"])
    variance = aligned["m"].rolling(window, min_periods=window).var()
    through_t = covariance / variance
    return through_t.shift(1).reindex(strategy.index).rename("trailing_beta")


def rolling_beta_frame(
    strategy: pd.Series, market: pd.Series, window: int = ROLLING_BETA_MONTHS
) -> pd.DataFrame:
    """§10.4's diagnostic series, for the Diagnostics page.

    Reports the trailing (usable) beta alongside the contemporaneous rolling beta
    that a chart would naturally show. They differ by one month, and the
    distinction matters: only the trailing one could have been acted on.
    """
    aligned = pd.concat([strategy.rename("s"), market.rename("m")], axis=1).dropna()
    contemporaneous = (
        aligned["s"].rolling(window, min_periods=window).cov(aligned["m"])
        / aligned["m"].rolling(window, min_periods=window).var()
    )
    return pd.DataFrame(
        {
            "rolling_beta_through_t": contemporaneous,
            "trailing_beta_usable_at_t": trailing_beta(strategy, market, window),
            "window_months": window,
        }
    )


@dataclass
class HedgedVariant:
    """§10.5's beta-hedged strategy and the comparison it exists to support."""

    hedged: pd.Series
    unhedged: pd.Series
    beta_used: pd.Series
    months_hedged: int

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "unhedged": self.unhedged,
                "hedged": self.hedged,
                "beta_used": self.beta_used,
            }
        )


def hedged_variant(
    strategy: pd.Series,
    market: pd.Series,
    window: int = ROLLING_BETA_MONTHS,
) -> HedgedVariant:
    """`r_hedged,t+1 = r_strategy,t+1 - beta_trailing,t * r_SPY,t+1` (§10.5).

    §10.5 calls this one of the most informative outputs in the project, and it
    is: if the hedged Sharpe collapses toward zero while the unhedged one looked
    healthy, the unhedged result was market exposure wearing a strategy's name.

    Months before the trailing window is full are dropped rather than hedged at
    an assumed beta — an assumed hedge ratio is a made-up number in the one place
    the project is trying to measure something.
    """
    beta = trailing_beta(strategy, market, window)
    usable = beta.notna() & strategy.notna() & market.reindex(strategy.index).notna()

    hedged = strategy[usable] - beta[usable] * market.reindex(strategy.index)[usable]
    return HedgedVariant(
        hedged=hedged.rename("hedged"),
        unhedged=strategy[usable].rename("unhedged"),
        beta_used=beta[usable],
        months_hedged=int(usable.sum()),
    )


def interpretation(single_factor: FactorRegression) -> dict:
    """§10.2's interpretation rules, applied rather than left to the reader.

    - `|t(alpha)| > 2` -> alpha is statistically distinguishable from zero
    - `|t(alpha)| < 2` -> the correct statement is "indistinguishable from zero",
      which §10.2 is explicit is a legitimate finding rather than a failure
    - `|beta| > 0.2`   -> the strategy is not market-neutral in practice; say so
      plainly and report the hedged variant
    """
    beta = float(single_factor.coefficients.iloc[0]["beta"])
    distinguishable = single_factor.alpha_is_distinguishable_from_zero
    return {
        "alpha_t_newey_west": single_factor.alpha_t_newey_west,
        "alpha_distinguishable_from_zero": distinguishable,
        "alpha_statement": (
            "alpha is statistically distinguishable from zero"
            if distinguishable
            else "alpha is statistically indistinguishable from zero"
        ),
        "realized_beta": beta,
        "market_neutral_in_practice": abs(beta) <= BETA_NEUTRALITY_THRESHOLD,
        "beta_statement": (
            f"realized beta {beta:+.3f} is within {BETA_NEUTRALITY_THRESHOLD}; "
            "the book is market-neutral in practice"
            if abs(beta) <= BETA_NEUTRALITY_THRESHOLD
            else f"realized beta {beta:+.3f} exceeds {BETA_NEUTRALITY_THRESHOLD}; "
            "the strategy is NOT market-neutral in practice and the hedged variant governs"
        ),
    }


# Keys of `interpretation()` that also exist per-model on `FactorRegression.row()`.
# Broadcasting these across the nested ladder replaces five different numbers with
# one, which is the specific way this went wrong before v2.10.
_COLLIDES_WITH_PER_MODEL = ("alpha_t_newey_west", "alpha_distinguishable_from_zero")


def single_factor_summary(reading: dict) -> dict:
    """`interpretation()` rescoped so it can be broadcast across the nested table.

    `interpretation()` describes **one** regression — the market-only rung, which
    is where §10.2's β and its neutrality rule are defined. The nested table has
    five rows, and `.assign(**reading)` writes that one regression's numbers into
    all of them. Two of its keys have per-model counterparts already emitted by
    `FactorRegression.row()`, so the broadcast silently replaced §10.3's entire
    point — *does alpha survive each rung* — with the first rung's t-statistic
    repeated five times.

    This drops those two and prefixes what remains, so every column in
    `risk_decomposition.csv` says which regression it belongs to. §10.3's ladder
    is the primary §11.3 metric; a column that reads as per-model and is not is
    worse than no column.
    """
    return {
        f"single_factor_{key}": value
        for key, value in reading.items()
        if key not in _COLLIDES_WITH_PER_MODEL
    }
