"""The walk-forward backtest engine and §14's baselines (DESIGN.md §8, §9, §14).

Takes a month-by-month ranking, turns it into a book (§8), charges it (§9), and
scores what is left (§11.3). Nothing here fits anything — the predictions arrive
already made, by `forecast_model.walk_forward`, from training windows that
strictly precede the months they predict.

**Everything is scored on a common month set.** §14 compares six baselines
against the model, and they do not all start in the same month: a specification
that drops momentum can use months momentum has not warmed up for, and a
120-month window starts five years after a 36-month one. Comparing an
eleven-year record against a fourteen-year one and calling the difference a
result would be an error of exactly the kind this project is built to avoid, so
`align_to_common_months` intersects them first and the count is reported.

**§9.3's two conventions.** A dollar-neutral book's return is already an excess
return and the risk-free rate is never subtracted from it again. §14's
equal-weight long-only baseline and §12's `long-only-2` are funded, so theirs is
a total return and the risk-free rate **is** subtracted before a Sharpe ratio
(v2.8). Which treatment a series received travels with it in `return_basis`, and
`summarize` reads that field rather than assuming.

**Window discipline** (§15). This module reads whatever months its inputs carry.
Phase 4 supplies pre-test months only, because `walk_forward` refuses to produce
anything later without an explicit opt-in; Phase 5 opts in, once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .costs import (
    RETURN_BASIS_EXCESS,
    RETURN_BASIS_FUNDED,
    CostModel,
    excess_return,
)
from .features import momentum_column
from .forecast_model import ForecastSpec, WalkForward, walk_forward
from .metrics import (
    PERFORMANCE_STATISTICS,
    bootstrap_ci,
    path_statistics,
    performance_statistics,
)
from .portfolio import (
    LOCKED_BREADTH,
    Breadth,
    equal_weight_long_only,
    portfolio_returns,
    random_weights,
    turnover,
    weights_from_ranks,
)
from .ranking import rank_predictions

# §14's random-ranking baseline. 1,000 seeds, as §14 specifies: the point is a
# null *distribution*, not a single draw.
RANDOM_RANKING_SEEDS = 1_000


@dataclass
class BacktestResult:
    """One strategy's monthly record, its book, and how to read its returns."""

    name: str
    monthly: pd.DataFrame
    weights: pd.DataFrame
    breadth: Breadth
    return_basis: str

    @property
    def net(self) -> pd.Series:
        return self.monthly["net"]

    @property
    def gross(self) -> pd.Series:
        return self.monthly["gross"]

    @property
    def months(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.monthly.index)


def backtest_weights(
    weights: pd.DataFrame,
    absolute_returns: pd.DataFrame,
    cost_model: CostModel,
    risk_free_annual_pct: pd.Series | None,
    name: str,
    breadth: Breadth,
) -> BacktestResult:
    """Value a book month by month and charge §9's costs against it.

    `absolute_returns` are total sector returns. For a dollar-neutral book this
    is identical to using relative returns — the benchmark terms cancel — and for
    a funded one it is the only correct choice (v2.8, §8).
    """
    gross = portfolio_returns(weights, absolute_returns)
    components = cost_model.apply(
        gross=gross,
        turnover=turnover(weights),
        weights=weights,
        risk_free_annual_pct=risk_free_annual_pct,
    )
    return BacktestResult(
        name=name,
        monthly=components,
        weights=weights,
        breadth=breadth,
        return_basis=breadth.return_basis,
    )


def backtest_predictions(
    predicted: pd.DataFrame,
    absolute_returns: pd.DataFrame,
    cost_model: CostModel,
    risk_free_annual_pct: pd.Series | None,
    name: str,
    breadth: Breadth = LOCKED_BREADTH,
) -> BacktestResult:
    """Rank, size, value and charge — §8 and §9 end to end from predictions."""
    weights = weights_from_ranks(rank_predictions(predicted), breadth)
    return backtest_weights(
        weights, absolute_returns, cost_model, risk_free_annual_pct, name, breadth
    )


def _restricted(result: BacktestResult, months: pd.DatetimeIndex, cost_model, absolute_returns,
                risk_free_annual_pct) -> BacktestResult:
    """Re-run `result`'s book over `months` only, re-costing from scratch."""
    weights = result.weights.reindex(months).dropna(how="all")
    return backtest_weights(
        weights, absolute_returns, cost_model, risk_free_annual_pct, result.name, result.breadth
    )


def align_to_common_months(
    results: dict[str, BacktestResult],
    absolute_returns: pd.DataFrame,
    cost_model: CostModel,
    risk_free_annual_pct: pd.Series | None,
) -> tuple[dict[str, BacktestResult], pd.DatetimeIndex]:
    """Restrict every result to the months they all cover, re-costing each book.

    §14's table is only a comparison if the rows describe the same period. The
    books are rebuilt rather than sliced so that each one pays to establish its
    position in the first common month — otherwise the strategies that happened
    to start earlier would enter the comparison already invested and uncharged.
    """
    if not results:
        raise ValueError("No backtests to align.")

    common = results[next(iter(results))].months
    for result in results.values():
        common = common.intersection(result.months)
    if len(common) < 2:
        raise ValueError(
            f"The {len(results)} strategies share only {len(common)} months; "
            "there is nothing to compare."
        )

    aligned = {
        name: _restricted(result, common, cost_model, absolute_returns, risk_free_annual_pct)
        for name, result in results.items()
    }
    return aligned, common


# --------------------------------------------------------------------------
# Scoring (§11.3)
# --------------------------------------------------------------------------


def summarize(
    result: BacktestResult,
    cfg: Config,
    risk_free_annual_pct: pd.Series | None = None,
    n_boot: int | None = None,
    on: str = "net",
) -> dict:
    """§11.3's statistics for one backtest, each with a §11.2 interval.

    `on` selects the return column — `net` for the headline, `gross` when the
    question is what costs did.

    The series is converted to an excess basis **once**, here, according to
    `result.return_basis`: a dollar-neutral book is already excess and is left
    alone; a funded long-only book has the risk-free rate subtracted. Every
    statistic downstream then treats its input the same way, which is what makes
    a Sharpe ratio comparable across the two.
    """
    returns = excess_return(result.monthly[on], result.return_basis, risk_free_annual_pct)

    ci = bootstrap_ci(
        returns.to_frame(),
        performance_statistics,
        n_boot=n_boot if n_boot is not None else int(cfg.bootstrap["n_boot"]),
        block_len=int(cfg.bootstrap["block_len"]),
        alpha=float(cfg.bootstrap["alpha"]),
        seed=int(cfg.bootstrap["seed"]),
    )

    summary: dict = {
        "strategy": result.name,
        "breadth": result.breadth.name,
        "return_basis": result.return_basis,
        "return_column": on,
        "period_start": result.months.min(),
        "period_end": result.months.max(),
    }
    for index, statistic in enumerate(PERFORMANCE_STATISTICS):
        summary[statistic] = float(np.asarray(ci.point)[index])
        summary[f"{statistic}_ci_lower"] = float(np.asarray(ci.lower)[index])
        summary[f"{statistic}_ci_upper"] = float(np.asarray(ci.upper)[index])

    # Path statistics carry no interval, deliberately — see `path_statistics`.
    summary.update(path_statistics(returns))
    summary.update(CostModelSummary(result).as_dict())
    return summary


class CostModelSummary:
    """§9.4's separate annualized cost numbers, pulled off a backtest result."""

    def __init__(self, result: BacktestResult):
        self.result = result

    def as_dict(self) -> dict:
        monthly = self.result.monthly
        months_per_year = 12
        return {
            "turnover_monthly_mean": float(monthly.turnover.mean()),
            "trading_cost_annual": float(monthly.trading_cost.mean() * months_per_year),
            "borrow_cost_annual": float(monthly.borrow_cost.mean() * months_per_year),
            "total_cost_annual": float(monthly.total_cost.mean() * months_per_year),
            "collateral_interest_annual_excluded": float(
                monthly.collateral_interest_excluded.mean() * months_per_year
            ),
            "gross_ann_return": float(monthly.gross.mean() * months_per_year),
        }


# --------------------------------------------------------------------------
# §14 baselines
# --------------------------------------------------------------------------


def momentum_only_predictions(
    monthly: pd.DataFrame, cfg: Config, target_months: pd.DatetimeIndex, lookback: int
) -> pd.DataFrame:
    """§14's hardest baseline: rank by trailing relative momentum alone.

    No model, no fitting — the ranking *is* the feature. Momentum at month `t`
    ranks the sectors for month `t+1`, so the frame returned is indexed by the
    **target** month and holds month `t`'s momentum, matching how every model's
    predictions are indexed.

    §14 calls this the hardest baseline to beat, and §10.3 explains why it
    matters: momentum is one of the five features, so a strategy that beats
    nothing else must still beat this before "the macro variables add something"
    is a defensible sentence.
    """
    columns = [momentum_column(s, lookback) for s in cfg.sectors]
    signal = monthly[columns].copy()
    signal.columns = list(cfg.sectors)

    # Shift forward by one month: the value observed at t ranks t+1.
    shifted = signal.shift(1)
    return shifted.reindex(target_months).dropna(how="any")


def build_baselines(
    monthly: pd.DataFrame,
    cfg: Config,
    locked_spec: ForecastSpec,
    absolute_returns: pd.DataFrame,
    cost_model: CostModel,
    risk_free_annual_pct: pd.Series | None,
    target_months: pd.DatetimeIndex,
    end: pd.Timestamp | str | None = None,
    allow_test_window: bool = False,
    start: pd.Timestamp | str | None = None,
) -> dict[str, BacktestResult]:
    """§14's six baselines, all through the same engine as the model.

    Running them through the same path is the point: §16.2 item 2 requires random
    rankings to earn nothing *and still pay cost drag*, which only tests the
    engine if the random book is costed by the engine.

    The random-ranking baseline returns its **median** seed by net mean return so
    that the table has a representative row; the full 1,000-seed distribution is
    produced separately by `random_ranking_distribution`, because §14 wants the
    null distribution and a single draw is not one.

    `start` bounds the target months of the three fitted baselines, exactly as it
    does for the model itself (v2.9). It is a speedup and a scoping convenience,
    not a change of estimate: `align_to_common_months` would intersect to the same
    months anyway, and `walk_forward`'s `start` cannot alter a prediction it emits.
    """
    baselines: dict[str, BacktestResult] = {}

    def add(name: str, predicted: pd.DataFrame, breadth: Breadth = LOCKED_BREADTH) -> None:
        baselines[name] = backtest_predictions(
            predicted, absolute_returns, cost_model, risk_free_annual_pct, name, breadth
        )

    # 1. Momentum-only — no model at all.
    add(
        "momentum_only",
        momentum_only_predictions(monthly, cfg, target_months, locked_spec.momentum_lookback),
    )

    # 2. Macro-only — the locked model with momentum removed.
    macro_only = walk_forward(
        monthly, cfg, locked_spec.without("momentum"),
        start=start, end=end, allow_test_window=allow_test_window,
    )
    add("macro_only", macro_only.predicted_frame())

    # 3. OLS — same features, no regularization, same window.
    unregularized = walk_forward(
        monthly, cfg, ForecastSpec(locked_spec.window, "ols", locked_spec.momentum_lookback),
        start=start, end=end, allow_test_window=allow_test_window,
    )
    add("ols", unregularized.predicted_frame())

    # 4. Historical average — predict each sector's training-window mean.
    average = walk_forward(
        monthly,
        cfg,
        ForecastSpec(locked_spec.window, "historical_average", locked_spec.momentum_lookback, ()),
        start=start,
        end=end,
        allow_test_window=allow_test_window,
    )
    add("historical_average", average.predicted_frame())

    # 5. Random ranking — the median seed stands in the table.
    baselines["random_ranking_median_seed"] = _median_random_seed(
        target_months, cfg, absolute_returns, cost_model, risk_free_annual_pct
    )

    # 6. Equal-weight long-only — the trivial alternative, and funded (§9.3).
    equal = equal_weight_long_only(target_months, list(cfg.sectors))
    baselines["equal_weight_long_only"] = backtest_weights(
        equal, absolute_returns, cost_model, risk_free_annual_pct,
        "equal_weight_long_only", Breadth(len(cfg.sectors), 0),
    )

    return baselines


def _median_random_seed(
    target_months, cfg, absolute_returns, cost_model, risk_free_annual_pct
) -> BacktestResult:
    """The seed whose net mean return is the median of a small screening sweep.

    A representative draw for §14's table. Chosen by median rather than by any
    performance criterion, so it cannot flatter or damn the baseline; the honest
    object is the distribution, which `random_ranking_distribution` produces.
    """
    sample = []
    for seed in range(51):
        weights = random_weights(target_months, list(cfg.sectors), LOCKED_BREADTH, seed)
        result = backtest_weights(
            weights, absolute_returns, cost_model, risk_free_annual_pct,
            f"random_ranking_seed{seed}", LOCKED_BREADTH,
        )
        sample.append((float(result.net.mean()), seed, result))

    sample.sort(key=lambda row: row[0])
    chosen = sample[len(sample) // 2][2]
    return BacktestResult(
        name="random_ranking_median_seed",
        monthly=chosen.monthly,
        weights=chosen.weights,
        breadth=chosen.breadth,
        return_basis=chosen.return_basis,
    )


def random_ranking_distribution(
    target_months: pd.DatetimeIndex,
    cfg: Config,
    absolute_returns: pd.DataFrame,
    cost_model: CostModel,
    risk_free_annual_pct: pd.Series | None,
    n_seeds: int = RANDOM_RANKING_SEEDS,
) -> pd.DataFrame:
    """§14's null distribution: shuffle the ranking every month, `n_seeds` times.

    Establishes what "no skill" looks like *through this engine, with these
    costs*. §16.2 item 2's requirement falls straight out of the result: the mean
    net return across seeds must sit near minus the cost drag, not near zero —
    random rankings earn nothing and still pay to trade.
    """
    rows = []
    for seed in range(n_seeds):
        weights = random_weights(target_months, list(cfg.sectors), LOCKED_BREADTH, seed)
        result = backtest_weights(
            weights, absolute_returns, cost_model, risk_free_annual_pct,
            f"random_seed_{seed}", LOCKED_BREADTH,
        )
        net = result.net
        deviation = net.std(ddof=1)
        rows.append(
            {
                "seed": seed,
                "mean_net_monthly": float(net.mean()),
                "ann_net_return": float(net.mean() * 12),
                "ann_sharpe": float(net.mean() / deviation * np.sqrt(12)) if deviation > 0 else np.nan,
                "mean_gross_monthly": float(result.gross.mean()),
                "total_cost_annual": float(result.monthly.total_cost.mean() * 12),
                "turnover_monthly_mean": float(result.monthly.turnover.mean()),
            }
        )
    return pd.DataFrame(rows)


def absolute_return_frame(monthly: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Total sector returns `r_i`, the quantity §8's portfolio is valued on."""
    frame = monthly[[f"r_{s}" for s in cfg.sectors]].copy()
    frame.columns = list(cfg.sectors)
    return frame


def risk_free_series(monthly: pd.DataFrame, cfg: Config) -> pd.Series | None:
    """`DGS3MO` in percent, for §9.3's collateral figure and funded-book Sharpes."""
    column = "rf_3m_pct"
    if column not in monthly.columns:
        return None
    return monthly[column]
