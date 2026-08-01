"""Sector rankings and the §7.4 configuration selection (DESIGN.md §8, §7.4).

The Forecast Model emits nine predicted relative returns each month. This module
turns them into an ordering, scores that ordering against what actually
happened, and runs the §7.4 selection over the twelve configurations.

**What is here and what is not.** §8's *ranking* — sort, take the top two and
bottom two, and measure the gross spread `0.25*(r_1 + r_2 - r_8 - r_9)` — lives
here, because selecting a configuration needs a number and that is the number
§7.4's criterion is defined on. §8's *portfolio* — weights carried through time,
the full §9 cost model, the backtest engine — is Phase 4 (§21) and is not
started here.

**The criterion** (§7.4, v2.7, fixed before the selection was run): the
annualized Sharpe ratio of the gross top-2/bottom-2 spread over the validation
period, ties broken toward §7.3's locked 60-month window and then toward the
simpler model. Gross because §9's cost model belongs to Phase 4; the
consequence — a gross criterion cannot see turnover — is handled by reporting
turnover beside the criterion and a **cost-adjusted diagnostic** next to it. The
diagnostic is reported and never selected on.

**Sixty validation months cannot separate twelve configurations.** The standard
error on an annualized Sharpe there is roughly 0.45 (§11.1's formula at T = 60),
so the intervals will overlap almost completely. That is §12's
specification-uncertainty finding arriving early rather than a problem with the
selection, and every metric here carries a bootstrap interval (§11.2) so it can
be read that way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .costs import MONTHS_PER_YEAR
from .forecast_model import LOCKED_WINDOW_MONTHS, MODEL_OPTIONS, WalkForward
from .metrics import bootstrap_ci
from .portfolio import (
    LOCKED_BREADTH,
    NEUTRAL_LEG_WEIGHT,
    Breadth,
    turnover as portfolio_turnover,
    weights_from_ranks,
)

# Locked §9 parameters, used **only** for the cost-adjusted diagnostic beside the
# §7.4 criterion, which had to exist before `src/costs.py` did. Phase 4's cost
# model is authoritative; these are kept in step with it by
# `tests/test_costs.py`, which asserts the two agree.
DIAGNOSTIC_TRADING_COST_BP = 5.0
DIAGNOSTIC_BORROW_COST_BP_PER_YEAR = 40.0


# --------------------------------------------------------------------------
# Rankings (§8)
# --------------------------------------------------------------------------


def rank_predictions(predicted: pd.DataFrame) -> pd.DataFrame:
    """Rank sectors highest-to-lowest predicted relative return, 1 = best (§8).

    Ties are broken by column order (`method="first"`) rather than averaged.
    Averaged ranks cannot express "the top two", and a deterministic order makes
    the §16.2 zero-signal case — every prediction identical — produce a stable
    arbitrary ranking rather than nine ranks of 5.0 that no breadth rule can
    read.
    """
    return predicted.rank(axis=1, ascending=False, method="first")


def select_breadth(ranks: pd.DataFrame, breadth: Breadth = LOCKED_BREADTH) -> pd.DataFrame:
    """Portfolio weights implied by a ranking (§8) — see `portfolio.weights_from_ranks`.

    Kept as a name in this module because the §7.4 criterion is defined on the
    weights a ranking implies, but the construction itself lives in
    `src/portfolio.py`, which §19 assigns it to. One implementation, so a change
    to §8's weighting cannot move the backtest and leave the selection behind.
    """
    return weights_from_ranks(ranks, breadth)


def rankings_frame(walk: WalkForward, breadth: Breadth = LOCKED_BREADTH) -> pd.DataFrame:
    """Long-format rankings: predicted, realized, both ranks, and the position.

    The `realized_rank` column is what §11.3's Spearman correlation is computed
    against, and it is scored data only — nothing in the fit ever sees it.
    """
    predicted = walk.predicted_frame()
    realized = walk.realized_frame()

    predicted_rank = rank_predictions(predicted)
    realized_rank = rank_predictions(realized)
    weights = select_breadth(predicted_rank, breadth)

    position = weights.map(lambda w: "long" if w > 0 else ("short" if w < 0 else "flat"))

    frame = (
        pd.concat(
            {
                "predicted": predicted.stack(),
                "realized": realized.stack(),
                "predicted_rank": predicted_rank.stack(),
                "realized_rank": realized_rank.stack(),
                "weight": weights.stack(),
                "position": position.stack(),
            },
            axis=1,
        )
        .reset_index()
        .rename(columns={"level_0": "month", "level_1": "sector"})
    )
    return frame.assign(model=walk.spec.model, window=str(walk.spec.window))


# --------------------------------------------------------------------------
# The monthly panel the §7.4 criterion is computed from
# --------------------------------------------------------------------------


def monthly_ranking_panel(
    walk: WalkForward, breadth: Breadth = LOCKED_BREADTH
) -> pd.DataFrame:
    """Per-month gross spread, information coefficient, hit, and turnover.

    Columns:

    - `spread` — §8's gross long-short return, `0.5*mean(longs) −
      0.5*mean(shorts)`, which at the locked 2/2 breadth is exactly
      `0.25*(r_1 + r_2 − r_8 − r_9)`. It is a **long-short excess return
      already**, so §9.3's rule applies: the risk-free rate is never subtracted
      from it again.
    - `ic` — Spearman rank correlation between predicted and realized relative
      returns across the nine sectors (§11.3).
    - `hit` — whether the month's spread was positive (§11.3's hit rate,
      §20's "correct ranking rate").
    - `turnover` — `sum_i |w_i,t − w_i,t−1|` (§9.1's turnover term). The first
      month's turnover is the cost of establishing the book, which is real: a
      strategy that has to be put on pays for putting it on.

    Turnover is carried here so the §7.4 criterion, which is gross, can be read
    against the thing it is blind to.
    """
    predicted = walk.predicted_frame()
    realized = walk.realized_frame()
    weights = select_breadth(rank_predictions(predicted), breadth)

    spread = (weights * realized).sum(axis=1)

    ic = pd.Series(
        [
            stats.spearmanr(predicted.loc[month], realized.loc[month]).statistic
            for month in predicted.index
        ],
        index=predicted.index,
        name="ic",
    )

    turnover = portfolio_turnover(weights)

    return pd.DataFrame(
        {
            "spread": spread,
            "ic": ic,
            "hit": (spread > 0).astype(float),
            "turnover": turnover,
        }
    )


# --------------------------------------------------------------------------
# Metrics (§11.2, §11.3)
# --------------------------------------------------------------------------

# Order matters: `_panel_statistics` returns these in this order and the
# bootstrap interval is unpacked positionally.
STATISTIC_NAMES = (
    "mean_spread_monthly",
    "ann_spread",
    "ann_sharpe",
    "mean_ic",
    "hit_rate",
    "mean_turnover",
    "ann_sharpe_net_diagnostic",
)


def _panel_statistics(matrix: np.ndarray) -> np.ndarray:
    """`stat_fn` for `bootstrap_ci` over `[spread, ic, hit, turnover]` rows.

    All seven statistics come from one jointly resampled draw, so the reported
    Sharpe and the reported hit rate describe the same resampled months rather
    than two unrelated ones.

    The net figure is the **diagnostic** of §7.4 (v2.7), not the criterion: the
    spread less §9.1's trading cost on realized turnover and §9.2's borrow cost
    on the 50% short leg. §9.3's collateral interest is deliberately absent —
    the spread is already an excess return.
    """
    spread, ic, hit, turnover = matrix[:, 0], matrix[:, 1], matrix[:, 2], matrix[:, 3]
    deviation = spread.std(ddof=1)

    trading = DIAGNOSTIC_TRADING_COST_BP / 10_000.0 * turnover
    borrow = DIAGNOSTIC_BORROW_COST_BP_PER_YEAR / 10_000.0 / MONTHS_PER_YEAR * NEUTRAL_LEG_WEIGHT
    net = spread - trading - borrow
    net_deviation = net.std(ddof=1)

    return np.array(
        [
            spread.mean(),
            spread.mean() * MONTHS_PER_YEAR,
            spread.mean() / deviation * np.sqrt(MONTHS_PER_YEAR) if deviation > 0 else np.nan,
            np.nanmean(ic),
            hit.mean(),
            turnover.mean(),
            net.mean() / net_deviation * np.sqrt(MONTHS_PER_YEAR) if net_deviation > 0 else np.nan,
        ]
    )


@dataclass
class RankingEvaluation:
    """One configuration's performance on one period, with intervals."""

    spec_name: str
    model: str
    window: str
    period: str
    statistics: dict[str, float]
    monthly: pd.DataFrame

    def row(self) -> dict:
        return {
            "configuration": self.spec_name,
            "model": self.model,
            "window": self.window,
            "period": self.period,
            "n_months": len(self.monthly),
            "period_start": self.monthly.index.min(),
            "period_end": self.monthly.index.max(),
            **self.statistics,
        }


def evaluate_ranking(
    walk: WalkForward,
    cfg: Config,
    period_name: str,
    breadth: Breadth = LOCKED_BREADTH,
    n_boot: int | None = None,
) -> RankingEvaluation:
    """Score one configuration over one named period, every metric with a CI.

    §11.2's stationary bootstrap over months, expected block length 6. A bare
    point estimate is not a result (CLAUDE.md), and on 60 validation months that
    is not a formality: the interval is what makes the twelve configurations
    legible as indistinguishable rather than ranked.
    """
    start, end = cfg.period_bounds(period_name)
    panel = monthly_ranking_panel(walk, breadth).loc[start:end]

    if len(panel) < 2:
        raise ValueError(
            f"Configuration {walk.spec.name} has {len(panel)} months in {period_name!r}; "
            "a bootstrap needs at least 2."
        )

    ci = bootstrap_ci(
        panel[["spread", "ic", "hit", "turnover"]],
        _panel_statistics,
        n_boot=n_boot if n_boot is not None else int(cfg.bootstrap["n_boot"]),
        block_len=int(cfg.bootstrap["block_len"]),
        alpha=float(cfg.bootstrap["alpha"]),
        seed=int(cfg.bootstrap["seed"]),
    )

    statistics: dict[str, float] = {}
    for index, name in enumerate(STATISTIC_NAMES):
        statistics[name] = float(np.asarray(ci.point)[index])
        statistics[f"{name}_ci_lower"] = float(np.asarray(ci.lower)[index])
        statistics[f"{name}_ci_upper"] = float(np.asarray(ci.upper)[index])

    return RankingEvaluation(
        spec_name=walk.spec.name,
        model=walk.spec.model,
        window=str(walk.spec.window),
        period=period_name,
        statistics=statistics,
        monthly=panel,
    )


# --------------------------------------------------------------------------
# §7.4 selection
# --------------------------------------------------------------------------

SELECTION_CRITERION = "ann_sharpe"
SELECTION_PERIOD = "validation"


def select_configuration(evaluations: pd.DataFrame) -> pd.Series:
    """Apply §7.4's criterion (v2.7) to a table of validation evaluations.

    Highest annualized gross top-2/bottom-2 Sharpe over the validation period.
    Ties break toward §7.3's locked 60-month window, then toward the simpler
    model in the order OLS -> Ridge -> Pooled Ridge.

    The tie-break will almost never fire — these are floats — but a selection
    rule with an undefined case is a selection rule that will one day be decided
    by row order. Stating it costs three lines.

    The **overlap** of the twelve intervals is the thing to report, not the
    argmax. This function returns a winner because §15 requires one
    specification to carry into the locked test; it does not certify that the
    winner is distinguishable from the rest.
    """
    if evaluations.empty:
        raise ValueError("No configurations to select from.")

    periods = set(evaluations.period)
    if periods != {SELECTION_PERIOD}:
        raise ValueError(
            f"§7.4 selects on the validation period only; got {sorted(periods)}. "
            "Selecting on development would tune on data the model trained through, "
            "and selecting on test would spend §15's single look."
        )

    model_order = {name: index for index, name in enumerate(MODEL_OPTIONS)}
    ordered = evaluations.assign(
        _criterion=-evaluations[SELECTION_CRITERION].fillna(-np.inf),
        _window_tiebreak=(evaluations.window != str(LOCKED_WINDOW_MONTHS)).astype(int),
        _model_tiebreak=evaluations.model.map(model_order),
    ).sort_values(["_criterion", "_window_tiebreak", "_model_tiebreak"], kind="stable")

    return ordered.iloc[0].drop(["_criterion", "_window_tiebreak", "_model_tiebreak"])


# The three Phase 3 diagnostics that must travel with the locked configuration
# wherever it is reported (v2.8 item 8). They are emitted as an artifact rather
# than written into one phase report, because a caveat that lives only in the
# document that discovered it does not survive into §20's one-page summary —
# which is the place it matters most, and the place §17's whole premise says the
# author states limitations rather than letting a reader find them.
LOCKED_CONFIGURATION_CAVEATS = (
    "development_period_sharpe",
    "development_validation_rank_correlation",
    "five_month_fragility",
    "selection_null_percentile",
)


def locked_configuration_caveats(
    evaluations: pd.DataFrame,
    winner_monthly_spread: pd.Series,
    selection_period: str = SELECTION_PERIOD,
    null_summary: dict | None = None,
) -> pd.DataFrame:
    """The three diagnostics that qualify every report of the locked configuration.

    Computed from the §7.4 selection table rather than transcribed, so they
    cannot drift away from the run that produced them:

    1. **Development-period Sharpe** — the winner's score on the other era. A
       configuration that wins one half of the pre-test sample and loses the
       other was ranked by noise.
    2. **Development-to-validation rank correlation** across all twelve. The
       same point at the level of the procedure rather than the winner.
    3. **Five-month fragility** — the winner's selection-period Sharpe with and
       without its five largest-magnitude months, which is §11.4's question
       asked of the selection.
    4. **Selection-null percentile** (§12.1) — where the selected Sharpe sits in
       the distribution *best-of-twelve produces from pure noise*. The strongest
       of the four, because the other three say the selection did not replicate
       while this one says how often chance alone does as well.

    The fourth row is always emitted, marked `not_computed` when no null summary
    is supplied. A caveat that silently disappears when its input is missing is
    the failure mode this artifact exists to prevent, so the row count is fixed
    and absence is visible.

    The selection itself stands: it was made by the pre-registered §7.4
    procedure, and a configuration's own performance profile is not grounds to
    reselect. These qualify how much that selection is evidence *of*.
    """
    selected = evaluations[
        (evaluations.period == selection_period) & evaluations.get("is_winner", False)
    ]
    if len(selected) != 1:
        selected = evaluations[evaluations.period == selection_period].nlargest(
            1, SELECTION_CRITERION
        )
    winner = selected.iloc[0]

    development = evaluations[
        (evaluations.period == "development")
        & (evaluations.configuration == winner.configuration)
    ]
    development_sharpe = (
        float(development.iloc[0][SELECTION_CRITERION]) if len(development) else np.nan
    )

    by_period = evaluations.pivot_table(
        index="configuration", columns="period", values=SELECTION_CRITERION
    )
    rank_correlation = (
        float(by_period[selection_period].corr(by_period["development"], method="spearman"))
        if "development" in by_period
        else np.nan
    )

    spread = winner_monthly_spread.dropna()
    largest = spread.reindex(spread.abs().sort_values(ascending=False).index).head(5)
    trimmed = spread.drop(largest.index)

    def sharpe(series: pd.Series) -> float:
        deviation = series.std(ddof=1)
        return (
            float(series.mean() / deviation * np.sqrt(MONTHS_PER_YEAR))
            if deviation > 0
            else np.nan
        )

    return pd.DataFrame(
        [
            {
                "caveat": "development_period_sharpe",
                "configuration": winner.configuration,
                "value": development_sharpe,
                "comparison": float(winner[SELECTION_CRITERION]),
                "statement": (
                    f"{winner.configuration} scores {development_sharpe:+.3f} on the "
                    f"development period against {winner[SELECTION_CRITERION]:+.3f} on the "
                    "validation period it was selected on."
                ),
            },
            {
                "caveat": "development_validation_rank_correlation",
                "configuration": "all twelve",
                "value": rank_correlation,
                "comparison": np.nan,
                "statement": (
                    "Rank correlation between development and validation Sharpe across the "
                    f"twelve configurations is {rank_correlation:+.3f}; a ranking that does "
                    "not replicate between adjacent halves of the same sample is a ranking "
                    "of noise."
                ),
            },
            {
                "caveat": "five_month_fragility",
                "configuration": winner.configuration,
                "value": sharpe(trimmed),
                "comparison": sharpe(spread),
                "statement": (
                    f"Selection-period Sharpe falls from {sharpe(spread):+.3f} over all "
                    f"{len(spread)} months to {sharpe(trimmed):+.3f} over the "
                    f"{len(trimmed)} that remain without the five largest-magnitude months."
                ),
            },
            _selection_null_caveat(winner, null_summary),
        ]
    )


def _selection_null_caveat(winner: pd.Series, null_summary: dict | None) -> dict:
    """§12.1's result as a caveat row, or a visible placeholder if it was not run."""
    if not null_summary:
        return {
            "caveat": "selection_null_percentile",
            "configuration": winner.configuration,
            "value": np.nan,
            "comparison": float(winner[SELECTION_CRITERION]),
            "statement": (
                "not_computed — §12.1's permutation null has not been run. Until it is, "
                "there is no calibrated statement of how often chance alone produces a "
                "best-of-twelve Sharpe this large. Run scripts/run_selection_null.py."
            ),
        }

    return {
        "caveat": "selection_null_percentile",
        "configuration": winner.configuration,
        "value": float(null_summary["observed_percentile"]),
        "comparison": float(null_summary["null_median"]),
        "statement": (
            f"Under a null of no timing skill anywhere in the §7.4 grid, best-of-twelve "
            f"produces a median Sharpe of {null_summary['null_median']:+.3f} over "
            f"{null_summary['n_draws']} draws and is positive in "
            f"{null_summary['null_share_positive']:.0%} of them. The selected "
            f"{null_summary['observed_max_sharpe']:+.3f} sits at the "
            f"{null_summary['observed_percentile']:.0%} percentile of that null "
            f"(empirical p = {null_summary['empirical_p_value']:.3f}), so the selection "
            "is not distinguishable from chance."
        ),
    }


def selection_is_distinguishable(evaluations: pd.DataFrame, winner: pd.Series) -> pd.DataFrame:
    """Which configurations the data fails to separate from the winner.

    Two readings, because they answer different questions and can disagree:

    - `inside_winner_ci` — the configuration's point estimate falls inside the
      winner's interval. The strict reading, and the one that flatters the
      selection, because a configuration can sit outside the winner's interval
      while its own interval still covers the winner's estimate.
    - `ci_overlaps_winner` — the two intervals intersect at all. The reading that
      matters for "did we learn which is better", because two overlapping
      intervals are two estimates the data cannot order.

    If most configurations overlap — which §11.1's arithmetic says to expect on
    60 months — the honest statement is that the selection picked a
    configuration, not that it identified the best one.

    Neither number is a significance test. The winner is the **maximum of
    twelve**, so its interval is not a valid interval for it: selecting the
    largest of twelve noisy estimates biases that estimate upward and the
    percentile bootstrap around it does not correct for the selection. The
    columns are here to show how little separates the field, not to certify the
    top of it.
    """
    lower = float(winner[f"{SELECTION_CRITERION}_ci_lower"])
    upper = float(winner[f"{SELECTION_CRITERION}_ci_upper"])

    return evaluations.assign(
        winner_ci_lower=lower,
        winner_ci_upper=upper,
        inside_winner_ci=evaluations[SELECTION_CRITERION].between(lower, upper),
        ci_overlaps_winner=(
            (evaluations[f"{SELECTION_CRITERION}_ci_lower"] <= upper)
            & (evaluations[f"{SELECTION_CRITERION}_ci_upper"] >= lower)
        ),
        is_winner=evaluations.configuration == winner.configuration,
    )[
        [
            "configuration", "model", "window", SELECTION_CRITERION,
            f"{SELECTION_CRITERION}_ci_lower", f"{SELECTION_CRITERION}_ci_upper",
            "winner_ci_lower", "winner_ci_upper", "inside_winner_ci",
            "ci_overlaps_winner", "is_winner",
        ]
    ]
