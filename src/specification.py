"""How much the answer depends on the choices (DESIGN.md §12, §12.1, §11.5).

Three exhibits, all asking a version of the same question — *how much of the
result is the data and how much is the researcher?*

    §12    192 configurations   the dispersion of out-of-sample Sharpe
    §12.1  permutation null     what best-of-twelve produces from pure noise
    §11.5  feature ablations    what each feature contributes, with intervals

§12's framing is worth repeating: presenting one configuration as though it were
the obvious choice hides the fragility; quantifying it turns a weakness into a
result. If the locked configuration sits in the middle of a distribution that
straddles zero, the correct conclusion is that the strategy's performance is not
robust to specification choices — and that is more informative than any single
Sharpe ratio.

**No individual intervals on the 192** *(v2.8)*. They are point estimates on the
same months, and the exhibit measures their dispersion *under specification
choice*, not sampling error. Attaching a sampling interval to each would invite
the exact misreading §12 exists to prevent — that the top of the distribution is
a result. The locked configuration keeps its full interval elsewhere, and §12.1
supplies the inferential counterpart.

**A common month set** *(v2.8)*. The 48 fits do not all cover the same months —
a 120-month training window cannot predict until five years after a 36-month one
— so the primary exhibit scores every configuration on the months they all
share, and the coverage is reported. Mixing "different specification" with
"different sample" inside one histogram would make the dispersion partly an
artifact of the calendar. On the Phase 5 test window this does not bind, because
by 2016 every window length has ample history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .backtest import (
    align_to_common_months,
    backtest_predictions,
    summarize,
)
from .config import Config
from .costs import CostModel
from .forecast_model import (
    FORECAST_FEATURES,
    ForecastSpec,
    configuration_grid,
    specification_grid,
    walk_forward,
)
from .metrics import bootstrap_ci
from .portfolio import BREADTH_GRID, LOCKED_BREADTH, Breadth
from .ranking import SELECTION_CRITERION, monthly_ranking_panel, select_configuration
from .risk_decomposition import NEWEY_WEST_LAGS

MONTHS_PER_YEAR = 12

# §12.1, pre-registered in v2.8 before the test was run so the count cannot be
# extended until the answer improves (§2.4).
SELECTION_NULL_DRAWS = 500


# --------------------------------------------------------------------------
# §12 — the 192-configuration distribution
# --------------------------------------------------------------------------


def specification_distribution(
    monthly: pd.DataFrame,
    cfg: Config,
    absolute_returns: pd.DataFrame,
    cost_model: CostModel,
    risk_free_annual_pct: pd.Series | None,
    market: pd.Series,
    locked_spec: ForecastSpec,
    locked_breadth: Breadth = LOCKED_BREADTH,
    end: pd.Timestamp | str | None = None,
    allow_test_window: bool = False,
    start: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """§12's full space: 4 windows x 3 models x 4 lookbacks x 4 breadths = 192.

    Only **48** walk-forwards are run. Breadth changes how a fitted model's
    predictions are turned into a book, not the fit itself, so each of the 48
    fits is scored at four breadths — the same 192 numbers for a quarter of the
    work.

    Each row carries net Sharpe, net annualized return, single-factor alpha and
    its Newey-West t-statistic, turnover, and whether it is the locked
    configuration. `long-only-2` rows are marked `dollar_neutral = False` and
    scored on a funded basis (§9.3, v2.8), which is why their Sharpe ratios are
    not directly comparable to the rest and why the column says so.

    `start` bounds the **target** months, so §12's exhibit can be produced "across
    the test period" as §12 words it rather than across every month a 36-month
    window can reach. It is `walk_forward`'s own `start`, which bounds which
    months are predicted and cannot change any prediction it does emit — a
    training window is defined by the month it ends at, not by where the loop
    began. Phase 4 leaves it `None` and gets its whole pre-test record; Phase 5
    passes the test-window start (v2.9).
    """
    fits = {}
    for spec in specification_grid():
        fits[spec.name] = walk_forward(
            monthly, cfg, spec, start=start, end=end, allow_test_window=allow_test_window
        )

    common = None
    for walk in fits.values():
        months = pd.DatetimeIndex(walk.predicted_frame().index)
        common = months if common is None else common.intersection(months)

    rows = []
    for spec in specification_grid():
        predicted = fits[spec.name].predicted_frame().reindex(common)
        for breadth in BREADTH_GRID:
            result = backtest_predictions(
                predicted, absolute_returns, cost_model, risk_free_annual_pct,
                f"{spec.name}__{breadth.name}", breadth,
            )
            rows.append(
                _score_configuration(result, spec, breadth, market, locked_spec, locked_breadth,
                                     risk_free_annual_pct)
            )

    frame = pd.DataFrame(rows)
    frame.attrs["n_months"] = len(common)
    return frame


def _score_configuration(
    result, spec, breadth, market, locked_spec, locked_breadth, risk_free_annual_pct
) -> dict:
    """One §12 row: point estimates only, deliberately (v2.8 item 6)."""
    from .costs import excess_return

    returns = excess_return(result.net, result.return_basis, risk_free_annual_pct)
    deviation = returns.std(ddof=1)

    aligned = pd.concat([returns.rename("s"), market.rename("m")], axis=1).dropna()
    fit = sm.OLS(aligned["s"], sm.add_constant(aligned["m"])).fit(
        cov_type="HAC", cov_kwds={"maxlags": NEWEY_WEST_LAGS}
    )

    return {
        "configuration": result.name,
        "model": spec.model,
        "window": str(spec.window),
        "momentum_lookback": spec.momentum_lookback,
        "breadth": breadth.name,
        "dollar_neutral": breadth.dollar_neutral,
        "return_basis": result.return_basis,
        "n_months": len(returns),
        "ann_return_net": float(returns.mean() * MONTHS_PER_YEAR),
        "ann_sharpe_net": float(returns.mean() / deviation * np.sqrt(MONTHS_PER_YEAR))
        if deviation > 0
        else np.nan,
        "alpha_annual": float(fit.params["const"]) * MONTHS_PER_YEAR,
        "alpha_t_newey_west": float(fit.tvalues["const"]),
        "beta_market": float(fit.params["m"]),
        "turnover_monthly_mean": float(result.monthly.turnover.mean()),
        "total_cost_annual": float(result.monthly.total_cost.mean() * MONTHS_PER_YEAR),
        "is_locked": bool(
            spec.window == locked_spec.window
            and spec.model == locked_spec.model
            and spec.momentum_lookback == locked_spec.momentum_lookback
            and breadth.name == locked_breadth.name
        ),
    }


def specification_summary(distribution: pd.DataFrame) -> dict:
    """§12's three required numbers, plus where the locked configuration sits.

    §12 asks for a histogram of out-of-sample Sharpe with the locked
    configuration marked, the fraction of configurations with positive alpha, and
    the interquartile range of Sharpe. The dollar-neutral subset is reported
    separately because `long-only-2` is scored on a funded basis and a Sharpe
    ratio computed one way is not comparable to one computed the other (v2.8).
    """
    neutral = distribution[distribution.dollar_neutral]
    locked = distribution[distribution.is_locked]

    def block(frame: pd.DataFrame, label: str) -> dict:
        sharpe = frame.ann_sharpe_net.dropna()
        return {
            f"{label}_n": int(len(frame)),
            f"{label}_sharpe_median": float(sharpe.median()),
            f"{label}_sharpe_q1": float(sharpe.quantile(0.25)),
            f"{label}_sharpe_q3": float(sharpe.quantile(0.75)),
            f"{label}_sharpe_iqr": float(sharpe.quantile(0.75) - sharpe.quantile(0.25)),
            f"{label}_share_sharpe_positive": float((sharpe > 0).mean()),
            f"{label}_share_alpha_positive": float((frame.alpha_annual > 0).mean()),
            f"{label}_share_alpha_significant": float(
                (frame.alpha_t_newey_west.abs() > 2).mean()
            ),
        }

    summary = {**block(distribution, "all"), **block(neutral, "dollar_neutral")}
    if len(locked) == 1:
        row = locked.iloc[0]
        sharpe = distribution.ann_sharpe_net.dropna()
        summary.update(
            {
                "locked_configuration": row.configuration,
                "locked_sharpe": float(row.ann_sharpe_net),
                "locked_alpha_annual": float(row.alpha_annual),
                "locked_percentile_within_grid": float((sharpe < row.ann_sharpe_net).mean()),
            }
        )
    return summary


# --------------------------------------------------------------------------
# §12.1 — a permutation null for the selection procedure
# --------------------------------------------------------------------------


def permuted_panel(monthly: pd.DataFrame, cfg: Config, seed: int) -> pd.DataFrame:
    """The panel with relative returns permuted across months, features in place.

    One permutation shared across sectors, so each month's cross-section survives
    intact and only its correspondence to the features is destroyed. Every
    configuration fitted on this panel is skill-free by construction, which is
    what makes the maximum over the grid a draw from the null.

    **Only the fully observed rows are permuted.** The panel's first months carry
    no returns, and shuffling those holes into the middle of the sample would
    break the contiguity a fixed training window requires — the 120-month
    configuration would silently stop producing predictions and drop out of the
    grid, turning a best-of-twelve null into a best-of-eleven one. Holding the
    missing-value pattern fixed keeps every draw a draw from the same procedure.
    """
    tampered = monthly.copy()
    targets = [f"rrel_{s}" for s in cfg.sectors]
    complete = tampered[targets].notna().all(axis=1)

    rng = np.random.default_rng(seed)
    block = tampered.loc[complete, targets].to_numpy()
    tampered.loc[complete, targets] = block[rng.permutation(len(block))]
    return tampered


def selection_null_distribution(
    monthly: pd.DataFrame,
    cfg: Config,
    n_draws: int = SELECTION_NULL_DRAWS,
    period_name: str = "validation",
    breadth: Breadth = LOCKED_BREADTH,
    progress: callable | None = None,
) -> pd.DataFrame:
    """§12.1: what Sharpe does *best-of-twelve* produce under a true null?

    For each draw, permute the target panel, run all twelve §7.4 configurations
    walk-forward, score each on the selection period, and record both the maximum
    and the full set. The maximum is the statistic that matters: selecting the
    largest of twelve noisy estimates biases it upward, and no bootstrap around
    the selected winner corrects for that, because the bootstrap resamples months
    rather than the selection.

    Returns one row per draw with the max, the median, and the winning
    configuration. `n_draws` is pre-registered at 500 (v2.8) and should not be
    extended after seeing the result (§2.4).

    Only the selection period's months are fitted — `walk_forward`'s `start`
    bound makes that a pure speedup, asserted in `tests/test_forecast_model.py`.
    """
    start, end = cfg.period_bounds(period_name)
    grid = configuration_grid()
    rows = []

    for draw in range(n_draws):
        tampered = permuted_panel(monthly, cfg, seed=draw)

        sharpes = {}
        for spec in grid:
            walk = walk_forward(tampered, cfg, spec, start=start, end=end)
            spread = monthly_ranking_panel(walk, breadth).loc[start:end, "spread"]
            deviation = spread.std(ddof=1)
            sharpes[spec.name] = (
                float(spread.mean() / deviation * np.sqrt(MONTHS_PER_YEAR))
                if deviation > 0
                else np.nan
            )

        series = pd.Series(sharpes)
        rows.append(
            {
                "draw": draw,
                "max_sharpe": float(series.max()),
                "median_sharpe": float(series.median()),
                "min_sharpe": float(series.min()),
                "argmax_configuration": str(series.idxmax()),
                **{f"sharpe_{name}": value for name, value in sharpes.items()},
            }
        )
        if progress is not None:
            progress(draw + 1, n_draws)

    return pd.DataFrame(rows)


def selection_null_summary(null: pd.DataFrame, observed_sharpe: float) -> dict:
    """Where the observed best-of-twelve sits inside its own null distribution.

    The percentile is the headline. If the observed value sits in the body of the
    null, the honest statement is that the §7.4 procedure produced a number
    indistinguishable from what it produces on noise — a stronger and more useful
    claim than any single Sharpe with an interval, and one that says nothing
    about whether the locked configuration will work out-of-sample. It is a
    statement about the *procedure*, not the strategy.
    """
    draws = null.max_sharpe.dropna()

    # Which configuration won each draw is a diagnostic — it says whether the
    # procedure has a favourite even under the null — but the summary's headline
    # numbers do not depend on it, so its absence is not an error.
    winners = (
        null.argmax_configuration.value_counts().to_dict()
        if "argmax_configuration" in null.columns
        else {}
    )

    return {
        "n_draws": int(len(draws)),
        "observed_max_sharpe": float(observed_sharpe),
        "null_median": float(draws.median()),
        "null_p90": float(draws.quantile(0.90)),
        "null_p95": float(draws.quantile(0.95)),
        "null_max": float(draws.max()),
        "observed_percentile": float((draws < observed_sharpe).mean()),
        "empirical_p_value": float((draws >= observed_sharpe).mean()),
        "null_share_positive": float((draws > 0).mean()),
        "argmax_configuration_counts": winners,
    }


# --------------------------------------------------------------------------
# §11.5 — feature ablations
# --------------------------------------------------------------------------


def _paired_statistics(matrix: np.ndarray) -> np.ndarray:
    """`[base, ablated, market]` -> the differences §11.5 asks for.

    Returns `[d_sharpe, d_ann_return, d_alpha_annual]`, each as *ablated minus
    base*, computed on the same resampled months for both series. Paired
    resampling is the point: the two strategies share their months and most of
    their shocks, so the difference is estimated far more precisely than the
    difference of two independently resampled estimates would be.
    """
    base, ablated, market = matrix[:, 0], matrix[:, 1], matrix[:, 2]

    def sharpe(series: np.ndarray) -> float:
        deviation = series.std(ddof=1)
        return series.mean() / deviation * np.sqrt(MONTHS_PER_YEAR) if deviation > 0 else np.nan

    design = np.column_stack([np.ones(len(market)), market])
    alpha_base = np.linalg.lstsq(design, base, rcond=None)[0][0]
    alpha_ablated = np.linalg.lstsq(design, ablated, rcond=None)[0][0]

    return np.array(
        [
            sharpe(ablated) - sharpe(base),
            (ablated.mean() - base.mean()) * MONTHS_PER_YEAR,
            (alpha_ablated - alpha_base) * MONTHS_PER_YEAR,
        ]
    )


def feature_ablations(
    monthly: pd.DataFrame,
    cfg: Config,
    locked_spec: ForecastSpec,
    absolute_returns: pd.DataFrame,
    cost_model: CostModel,
    risk_free_annual_pct: pd.Series | None,
    market: pd.Series,
    breadth: Breadth = LOCKED_BREADTH,
    n_boot: int | None = None,
    end: pd.Timestamp | str | None = None,
    allow_test_window: bool = False,
    start: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """§11.5: rerun the backtest with each feature removed in turn.

    Reports the change in Sharpe and alpha **with intervals**, because §11.5 is
    explicit that ablation differences on a small sample are themselves noisy and
    reporting them as point estimates overstates precision.

    Every ablation is scored on the months the base and the ablated model share.
    Dropping momentum lets a specification use earlier months — momentum needs
    three to warm up — and comparing a longer record against a shorter one would
    put a calendar difference into a column labelled "effect of removing
    momentum".

    `start` bounds the target months, so a Phase 5 ablation is scored on the test
    window rather than on every month a 36-month training window can reach
    (v2.9). Same argument as `specification_distribution`'s.
    """
    base_walk = walk_forward(
        monthly, cfg, locked_spec, start=start, end=end, allow_test_window=allow_test_window
    )
    rows = []

    for feature in locked_spec.features:
        ablated_spec = locked_spec.without(feature)
        ablated_walk = walk_forward(
            monthly, cfg, ablated_spec, start=start, end=end, allow_test_window=allow_test_window
        )

        common = pd.DatetimeIndex(base_walk.predicted_frame().index).intersection(
            pd.DatetimeIndex(ablated_walk.predicted_frame().index)
        )

        base = backtest_predictions(
            base_walk.predicted_frame().reindex(common), absolute_returns, cost_model,
            risk_free_annual_pct, locked_spec.name, breadth,
        )
        ablated = backtest_predictions(
            ablated_walk.predicted_frame().reindex(common), absolute_returns, cost_model,
            risk_free_annual_pct, ablated_spec.name, breadth,
        )

        paired = pd.concat(
            [
                base.net.rename("base"),
                ablated.net.rename("ablated"),
                market.reindex(common).rename("market"),
            ],
            axis=1,
        ).dropna()

        ci = bootstrap_ci(
            paired,
            _paired_statistics,
            n_boot=n_boot if n_boot is not None else int(cfg.bootstrap["n_boot"]),
            block_len=int(cfg.bootstrap["block_len"]),
            alpha=float(cfg.bootstrap["alpha"]),
            seed=int(cfg.bootstrap["seed"]),
        )

        names = ("delta_sharpe", "delta_ann_return", "delta_alpha_annual")
        row = {
            "removed_feature": feature,
            "configuration": ablated_spec.name,
            "n_months": len(paired),
            "base_ann_sharpe": float(
                base.net.mean() / base.net.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR)
            ),
            "ablated_ann_sharpe": float(
                ablated.net.mean() / ablated.net.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR)
            ),
        }
        for index, statistic in enumerate(names):
            row[statistic] = float(np.asarray(ci.point)[index])
            row[f"{statistic}_ci_lower"] = float(np.asarray(ci.lower)[index])
            row[f"{statistic}_ci_upper"] = float(np.asarray(ci.upper)[index])
            row[f"{statistic}_excludes_zero"] = bool(
                np.sign(np.asarray(ci.lower)[index]) == np.sign(np.asarray(ci.upper)[index])
            )
        rows.append(row)

    return pd.DataFrame(rows)
