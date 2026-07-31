"""Event studies on extreme macro months (DESIGN.md §13.1).

The question: in months where a macro variable moved unusually far, what did
each sector do **next** month?

The whole analysis turns on one definitional choice, which §13.1 singles out:

> Percentile definition must use an expanding window. Defining "largest decile"
> over the full sample uses future information to label past months.

**This module uses expanding-window percentiles.** A month is in the largest
decile of 2-year yield increases if its Δ2Y sits in the top 10% of Δ2Y values
observed *up to and including that month* — never of the full sample. The
distinction is not pedantic: the full-sample version would label March 2020 as
extreme using knowledge from 2021, and the same labelling logic is what a
trading rule would need at the time. §13.1 permits a full-sample version if it
is clearly marked descriptive-only; this module does not offer one, because a
correctly-labelled study makes the concession unnecessary.

Two consequences follow, and both are visible in the output:

1. Early months carry no label at all. A percentile needs history, so labelling
   starts once `MIN_HISTORY_MONTHS` observations exist.
2. Early thresholds are noisier than late ones — the decile boundary at month 61
   is estimated from 61 observations. `event_labels` reports the threshold in
   force at each month so this is inspectable rather than implicit.

**Window discipline** (§15): the study runs on the pre-test window and a month
is only an event if its *outcome* month also lies inside that window, so no
label reaches across the boundary into the locked test period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .metrics import bootstrap_ci, mean_median_share_positive

# Decile, per §13.1. Both tails of each feature.
UPPER_DECILE = 0.90
LOWER_DECILE = 0.10

# Months of history required before a percentile is defined. Set to §7.3's
# locked 60-month estimation window: the project's standing answer to "how much
# history is a regime" applies here too, and reusing it means the number was not
# chosen by looking at how many events each alternative produced (§2.4).
MIN_HISTORY_MONTHS = 60

# §13.1's eight categories: both tails of each of the four features.
EVENT_CATEGORIES = [
    {"name": "rates_up", "feature": "d_2y_bp", "direction": "upper",
     "description": "Largest decile of 2-year yield increases"},
    {"name": "rates_down", "feature": "d_2y_bp", "direction": "lower",
     "description": "Largest decile of 2-year yield decreases"},
    {"name": "curve_steepening", "feature": "d_slope_bp", "direction": "upper",
     "description": "Largest decile of curve steepening"},
    {"name": "curve_flattening", "feature": "d_slope_bp", "direction": "lower",
     "description": "Largest decile of curve flattening"},
    {"name": "credit_widening", "feature": "d_credit_bp", "direction": "upper",
     "description": "Largest decile of credit spread widening"},
    {"name": "credit_tightening", "feature": "d_credit_bp", "direction": "lower",
     "description": "Largest decile of credit spread tightening"},
    {"name": "oil_up", "feature": "oil_ret", "direction": "upper",
     "description": "Largest decile of oil moves up"},
    {"name": "oil_down", "feature": "oil_ret", "direction": "lower",
     "description": "Largest decile of oil moves down"},
]


def expanding_percentile_rank(
    series: pd.Series, min_history: int = MIN_HISTORY_MONTHS
) -> pd.Series:
    """Each observation's percentile rank within the history up to and including it.

    `rank_t = #{s <= t : x_s <= x_t} / #{s <= t : x_s observed}`, so the largest
    value seen so far ranks 1.0 and the smallest ranks `1/n`. Missing months are
    skipped rather than counted, and the result is `NaN` until `min_history`
    observations exist.

    Nothing after `t` enters `rank_t`. That is the entire point (§13.1), and
    `tests/test_no_lookahead.py` asserts it by rewriting the future.
    """
    if min_history < 1:
        raise ValueError(f"min_history must be >= 1, got {min_history}.")

    values = series.to_numpy(dtype=float)
    ranks = np.full(len(values), np.nan)

    observed: list[float] = []
    for index, value in enumerate(values):
        if np.isnan(value):
            continue
        observed.append(value)
        if len(observed) >= min_history:
            ranks[index] = float(np.sum(np.asarray(observed) <= value)) / len(observed)

    return pd.Series(ranks, index=series.index, name=f"pctile_{series.name}")


def expanding_threshold(
    series: pd.Series, quantile: float, min_history: int = MIN_HISTORY_MONTHS
) -> pd.Series:
    """The expanding-window `quantile` of `series`, as it stood at each month.

    Reported alongside the labels so a reader can see the decile boundary move
    as history accumulates, rather than inferring it from which months got
    flagged. Uses the same inclusive-of-`t` history as the rank.

    Selection is by rank, not by this threshold. They can differ by a hair at
    the boundary because pandas interpolates between order statistics while a
    rank does not, and a month sitting exactly on the decile is a labelling
    convention rather than a fact. Selecting on the rank keeps the convention in
    one place; this column is for reading.
    """
    return (
        series.expanding(min_periods=min_history)
        .quantile(quantile)
        .rename(f"threshold_{series.name}")
    )


def event_labels(
    monthly: pd.DataFrame,
    cfg: Config,
    period_name: str | None = None,
    min_history: int = MIN_HISTORY_MONTHS,
) -> pd.DataFrame:
    """Flag every month that falls in a §13.1 category, with its rank and threshold.

    Percentiles are computed on the **period's own history** — labelling starts
    at the period's start and expands from there, so no month is ranked against
    data the period excludes.

    A month is an event only if its outcome month `t+1` also lies inside the
    period. Without that condition the last pre-test month would reach into the
    locked test window for its outcome (§15).
    """
    period_name = period_name or cfg.scenario_lab_period
    start, end = cfg.period_bounds(period_name)
    window = monthly.loc[start:end]
    if window.empty:
        raise ValueError(f"Period {period_name!r} contains no months.")

    outcome_available = pd.Series(
        np.append(np.ones(len(window) - 1, dtype=bool), False), index=window.index
    )

    rows = []
    for category in EVENT_CATEGORIES:
        feature = category["feature"]
        series = window[feature]
        rank = expanding_percentile_rank(series, min_history)

        if category["direction"] == "upper":
            threshold = expanding_threshold(series, UPPER_DECILE, min_history)
            selected = rank >= UPPER_DECILE
        else:
            threshold = expanding_threshold(series, LOWER_DECILE, min_history)
            selected = rank <= LOWER_DECILE

        selected = selected & rank.notna() & outcome_available

        for month in window.index[selected]:
            rows.append(
                {
                    "category": category["name"],
                    "feature": feature,
                    "direction": category["direction"],
                    "month": month,
                    "feature_value": float(series.at[month]),
                    "expanding_pctile": float(rank.at[month]),
                    "expanding_threshold": float(threshold.at[month]),
                    "outcome_month": window.index[window.index.get_loc(month) + 1],
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "category", "feature", "direction", "month", "feature_value",
            "expanding_pctile", "expanding_threshold", "outcome_month",
        ],
    ).assign(fit_period=period_name, min_history_months=min_history)


def event_study(
    monthly: pd.DataFrame,
    cfg: Config,
    period_name: str | None = None,
    min_history: int = MIN_HISTORY_MONTHS,
    n_boot: int | None = None,
) -> pd.DataFrame:
    """Next-month relative return by sector for each §13.1 event category.

    Reports mean, median, share positive, observation count, and a
    stationary-bootstrap interval on all three statistics (§11.2). One bootstrap
    per category resamples the event months jointly across sectors, so the nine
    sectors' intervals describe the same resampled set of episodes and can be
    compared with each other.

    On block resampling a scattered subset: the event months are not contiguous,
    so the expected-length-6 blocks of §11.2 no longer straddle calendar months.
    They still capture real dependence, because extreme macro months cluster —
    credit widening arrives in runs — so consecutive rows of the event subset are
    frequently consecutive months. The interval is honest but approximate, and
    with roughly a decile of a 200-month window there are only about 20 events
    per category. These are wide intervals on small samples, and the `n_events`
    column is there to keep that in view.
    """
    period_name = period_name or cfg.scenario_lab_period
    start, end = cfg.period_bounds(period_name)
    window = monthly.loc[start:end]

    labels = event_labels(monthly, cfg, period_name, min_history)
    sectors = list(cfg.sectors)

    # Outcome = the relative return of the month *after* the event month.
    outcomes = window[[f"rrel_{s}" for s in sectors]].shift(-1)

    n_boot = n_boot if n_boot is not None else int(cfg.bootstrap["n_boot"])
    rows = []

    for category in EVENT_CATEGORIES:
        months = pd.DatetimeIndex(labels.loc[labels.category == category["name"], "month"])
        sample = outcomes.loc[months].dropna()

        statistics = _statistics_with_intervals(sample, cfg, n_boot)
        for index, sector in enumerate(sectors):
            rows.append(
                {
                    "category": category["name"],
                    "description": category["description"],
                    "feature": category["feature"],
                    "direction": category["direction"],
                    "sector": sector,
                    "n_events": len(sample),
                    **{key: value[index] for key, value in statistics.items()},
                }
            )

    return pd.DataFrame(rows).assign(
        fit_period=period_name,
        min_history_months=min_history,
        percentile_window="expanding",
        period_start=window.index.min(),
        period_end=window.index.max(),
    )


def _statistics_with_intervals(sample: pd.DataFrame, cfg: Config, n_boot: int) -> dict:
    """Mean, median and share-positive per column, each with a bootstrap interval.

    Returns `NaN` intervals when there are too few events to resample — one
    observation has no sampling distribution. Reporting the point estimate
    without an interval is not an option (§11.2), so the columns exist and are
    empty, which reads as "not estimable" rather than as a precise number.
    """
    width = sample.shape[1]
    names = ["mean_next_rrel", "median_next_rrel", "share_positive"]

    if len(sample) < 2:
        point = (
            mean_median_share_positive(sample.to_numpy())
            if len(sample) == 1
            else np.full(3 * width, np.nan)
        )
        blocks = np.asarray(point, dtype=float).reshape(3, width)
        out = {}
        for row, name in enumerate(names):
            out[name] = blocks[row]
            out[f"{name}_ci_lower"] = np.full(width, np.nan)
            out[f"{name}_ci_upper"] = np.full(width, np.nan)
        return out

    ci = bootstrap_ci(
        sample,
        mean_median_share_positive,
        n_boot=n_boot,
        block_len=int(cfg.bootstrap["block_len"]),
        alpha=float(cfg.bootstrap["alpha"]),
        seed=int(cfg.bootstrap["seed"]),
    )
    point = np.asarray(ci.point).reshape(3, width)
    lower = np.asarray(ci.lower).reshape(3, width)
    upper = np.asarray(ci.upper).reshape(3, width)

    out = {}
    for row, name in enumerate(names):
        out[name] = point[row]
        out[f"{name}_ci_lower"] = lower[row]
        out[f"{name}_ci_upper"] = upper[row]
    return out
