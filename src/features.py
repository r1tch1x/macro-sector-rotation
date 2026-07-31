"""Month-end alignment and feature construction (DESIGN.md §4.3, §5).

The alignment rule in §4.3 is small and will silently destroy the signal if it
is handled wrong, so it is implemented literally and tested directly:

    For each calendar month M:
      1. anchor_date(M) = the last date on which SPY traded in month M
      2. ETF price      = adjusted close on anchor_date(M)
      3. Macro level    = last available observation on or BEFORE anchor_date(M),
                          searching back at most 7 calendar days
      4. If no macro observation exists in that window, the month is flagged
         INCOMPLETE and excluded, with the exclusion logged.

Nothing here looks forward. Every value at month `t` is a function of data
observed on or before `anchor_date(t)`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config, SpreadSpec

logger = logging.getLogger(__name__)

# Basis points per percentage point. FRED yields and spreads are in percent.
BP_PER_PCT = 100.0

# §5 Feature 5. L = 3 is locked for the Forecast Model (§7.4) and is the only
# lookback any headline result may use. The other three exist solely to populate
# the §12 specification-uncertainty grid and must never be selected on.
MOMENTUM_LOCKED_LOOKBACK = 3
MOMENTUM_LOOKBACKS = (1, 3, 6, 12)

# Any column matching this belongs to the Forecast Model. The Sensitivity Model
# is contemporaneous and must never see one (§6.1).
MOMENTUM_PREFIX = "mom"


@dataclass
class Panel:
    """The monthly research panel plus its provenance and exclusion log."""

    monthly: pd.DataFrame
    exclusions: pd.DataFrame
    sources: dict[str, str]

    @property
    def anchors(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.monthly["anchor_date"])


# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------


def spy_anchor_dates(prices: pd.DataFrame, benchmark: str) -> pd.Series:
    """Last date the benchmark traded in each calendar month (§4.3 step 1).

    Indexed by month-end period timestamp; the value is the actual trading date,
    which is what every other series is sampled on.
    """
    traded = prices[benchmark].dropna()
    if traded.empty:
        raise ValueError(f"No price history for benchmark {benchmark!r}.")

    by_month = traded.index.to_series().groupby(traded.index.to_period("M")).max()
    by_month.index = by_month.index.to_timestamp("M")
    by_month.index.name = "month"
    by_month.name = "anchor_date"
    return by_month


def align_prices_to_anchors(prices: pd.DataFrame, anchors: pd.Series) -> pd.DataFrame:
    """Adjusted close for every ticker on each anchor date (§4.3 step 2).

    The anchor is a real trading day for the benchmark, and these ETFs trade on
    the same exchange calendar, so a missing print means a broken pull rather
    than a market event — assert rather than fill.
    """
    aligned = prices.reindex(anchors.to_numpy())
    aligned.index = anchors.index

    missing = aligned.columns[aligned.isna().any()].tolist()
    if missing:
        first_bad = {
            col: aligned.index[aligned[col].isna()][0].date() for col in missing
        }
        raise ValueError(
            "Missing month-end price on an anchor date for "
            f"{first_bad}. The anchor is a benchmark trading day, so these ETFs "
            "should have printed; this indicates a bad pull, not a market event."
        )
    return aligned


def align_macro_to_anchors(
    macro: pd.DataFrame,
    anchors: pd.Series,
    lookback_days: int,
    required: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last macro observation on or before each anchor, within `lookback_days`.

    Implemented on an explicit daily calendar so the lookback cap is exact in
    *calendar* days (§4.3 step 3) rather than approximated in observations.

    Returns `(levels, exclusions)`. A month whose series has no observation in
    the window gets `NaN` and one row in `exclusions` — it is never carried
    forward from a stale value (§4.4, v2.1).

    `required` limits which series can flag a month INCOMPLETE. Robustness
    series with deliberately short history (the ICE BofA OAS series, which FRED
    serves only for a rolling ~3-year window) must not mark two decades of
    otherwise complete months as excluded.
    """
    if lookback_days < 0:
        raise ValueError("lookback_days must be non-negative.")

    anchor_dates = pd.DatetimeIndex(anchors.to_numpy())
    calendar = pd.date_range(macro.index.min(), max(macro.index.max(), anchor_dates.max()), freq="D")

    # limit=lookback_days carries a value forward at most that many calendar
    # days, so an observation older than the cap simply never reaches the anchor.
    daily = macro.reindex(calendar).ffill(limit=lookback_days)

    levels = daily.reindex(anchor_dates)
    levels.index = anchors.index

    gated = set(macro.columns) if required is None else (required & set(macro.columns))

    records = []
    for month, anchor in anchors.items():
        for series_id in sorted(gated):
            if pd.isna(levels.at[month, series_id]):
                records.append(
                    {
                        "month": month,
                        "anchor_date": anchor,
                        "series": series_id,
                        "reason": f"no observation within {lookback_days} calendar days of anchor",
                    }
                )

    exclusions = pd.DataFrame(records, columns=["month", "anchor_date", "series", "reason"])
    for _, row in exclusions.iterrows():
        logger.info(
            "INCOMPLETE %s: %s has no observation within %d days of %s",
            row["month"].date(),
            row["series"],
            lookback_days,
            row["anchor_date"].date(),
        )
    return levels, exclusions


# --------------------------------------------------------------------------
# Features (§5)
# --------------------------------------------------------------------------


def required_series(cfg: Config) -> set[str]:
    """FRED series that must be present for a month to be usable.

    The §5 feature inputs and nothing else. Robustness-only series are excluded
    so their short history cannot invalidate months.
    """
    return {"DGS2", "DGS10", "DCOILWTICO", *cfg.credit_primary.series_ids}


def build_spread(levels: pd.DataFrame, spec: SpreadSpec) -> pd.Series:
    """Compute a credit spread level in percent from its legs."""
    missing = [s for s in spec.series_ids if s not in levels.columns]
    if missing:
        raise KeyError(f"Spread {spec.name!r} needs {missing}, absent from the macro snapshot.")

    spread = levels[spec.long_leg].copy()
    if spec.short_leg:
        spread = spread - levels[spec.short_leg]
    spread.name = spec.name
    return spread


def build_features(levels: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Construct §5 features 1-4 from month-end macro levels.

    Feature 5 (momentum) is deliberately absent: it is a forecasting variable
    and has no place in a same-month sensitivity measurement (§6.1). It belongs
    to `forecast_model.py`.
    """
    features = pd.DataFrame(index=levels.index)

    # Feature 1 — 2-year yield change, basis points.
    features["d_2y_bp"] = levels["DGS2"].diff() * BP_PER_PCT

    # Feature 2 — curve slope change, basis points. The slope is constructed
    # first and differenced second; differencing the legs separately and
    # subtracting is algebraically identical but loses a month at each leg's
    # own first observation, so build the level then diff it.
    slope = levels["DGS10"] - levels["DGS2"]
    features["slope_pct"] = slope
    features["d_slope_bp"] = slope.diff() * BP_PER_PCT

    # Feature 3 — credit spread change, basis points.
    primary = build_spread(levels, cfg.credit_primary)
    features["credit_pct"] = primary
    features["d_credit_bp"] = primary.diff() * BP_PER_PCT

    for spec in cfg.credit_robustness:
        if all(s in levels.columns for s in spec.series_ids):
            robust = build_spread(levels, spec)
            features[f"d_credit_{spec.name}_bp"] = robust.diff() * BP_PER_PCT

    # Feature 4 — oil return, guarded against non-positive prices (§4.4).
    oil = levels["DCOILWTICO"]
    valid = oil.where(oil > 0)
    features["oil_usd"] = oil
    features["oil_ret"] = valid / valid.shift(1) - 1.0

    # Recorded for §9.3 collateral interest; unused in Phase 0.
    if "DGS3MO" in levels.columns:
        features["rf_3m_pct"] = levels["DGS3MO"]

    return features


def momentum_column(ticker: str, lookback: int) -> str:
    """Column name for a sector's `lookback`-month relative momentum."""
    return f"{MOMENTUM_PREFIX}{lookback}m_{ticker}"


def is_momentum_column(name: str) -> bool:
    """Whether a column is a momentum feature, and so Forecast-Model-only."""
    return name.lower().startswith(MOMENTUM_PREFIX)


def build_momentum(
    returns: pd.DataFrame,
    cfg: Config,
    lookbacks: tuple[int, ...] = MOMENTUM_LOOKBACKS,
) -> pd.DataFrame:
    """§5 Feature 5 — relative momentum, defined as a **difference**.

        Mom_{i,t} = prod_{k=0}^{L-1}(1 + r_{i,t-k})
                    - prod_{k=0}^{L-1}(1 + r_SPY,t-k)

    v1 offered a ratio form as well; §5 deletes it, so only the difference is
    computed here. Both legs are compounded over the same L months and then
    subtracted — subtracting the monthly returns first and compounding the
    difference is a *different* quantity and is not what §5 specifies.

    The window is **inclusive of t and reaches only backwards**: momentum at
    month `t` is a function of returns through `t` and nothing later, which is
    what makes it legitimate as a month-`t` conditioning variable for a month
    `t+1` forecast (§6.2). Enforced by `tests/test_no_lookahead.py`.

    Returned with `NaN` for the first L months of each series — `min_periods`
    is the full window, so a partial product is never emitted.
    """
    if any(lookback < 1 for lookback in lookbacks):
        raise ValueError(f"Momentum lookbacks must be >= 1, got {lookbacks}.")

    # Compounding in log space: prod(1 + r) = exp(sum(log1p(r))). `expm1` of the
    # rolling sum gives prod - 1 for each leg, and the two -1s cancel in the
    # difference, so this is exactly the §5 expression with less rounding error.
    growth = np.log1p(returns[[f"r_{t}" for t in cfg.all_tickers]])
    growth.columns = cfg.all_tickers

    momentum = pd.DataFrame(index=returns.index)
    for lookback in lookbacks:
        compounded = np.expm1(growth.rolling(lookback, min_periods=lookback).sum())
        benchmark = compounded[cfg.benchmark]
        for ticker in cfg.sectors:
            momentum[momentum_column(ticker, lookback)] = compounded[ticker] - benchmark
    return momentum


def build_returns(prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Monthly total returns and relative (excess-vs-benchmark) returns.

    `auto_adjust=True` at fetch time means these include dividends (§4.1).
    """
    returns = prices.pct_change()
    benchmark = returns[cfg.benchmark]

    out = pd.DataFrame(index=prices.index)
    out[f"r_{cfg.benchmark}"] = benchmark
    for ticker in cfg.sectors:
        out[f"r_{ticker}"] = returns[ticker]
        out[f"rrel_{ticker}"] = returns[ticker] - benchmark
    return out


def build_panel(prices: pd.DataFrame, macro: pd.DataFrame, cfg: Config, sources: dict[str, str]) -> Panel:
    """Assemble the full monthly research panel.

    Built over the entire available history regardless of which period will be
    estimated on, so the §4.4 validation gates are meaningful (v2.1).

    The panel carries momentum columns (§5 Feature 5) alongside the four
    contemporaneous features. They are named `mom{L}m_{ticker}` and are consumed
    only by the Forecast Model; `cfg.sensitivity_features` never lists one, and
    `sensitivity_model.fit_sensitivity` refuses one outright (§6.1).
    """
    anchors = spy_anchor_dates(prices, cfg.benchmark)
    aligned_prices = align_prices_to_anchors(prices, anchors)
    levels, exclusions = align_macro_to_anchors(
        macro, anchors, cfg.macro_lookback_days, required=required_series(cfg)
    )

    returns = build_returns(aligned_prices, cfg)
    monthly = pd.concat(
        [
            anchors.to_frame(),
            returns,
            levels.add_prefix("lvl_"),
            build_features(levels, cfg),
            build_momentum(returns, cfg),
        ],
        axis=1,
    )
    monthly.index.name = "month"
    return Panel(monthly=monthly, exclusions=exclusions, sources=sources)
