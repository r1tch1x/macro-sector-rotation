"""Page 3 — Backtest (DESIGN.md §18.2).

**Reading order is the design here.** §12.1 says what the §7.4 selection is
worth, and it says it about the *procedure* rather than about the strategy:

> If the observed value sits in the body of the null, the correct statement is
> that the selection procedure produced a number indistinguishable from what it
> would produce on noise — which is a stronger and more useful claim than any
> single Sharpe with an interval.

A Sharpe ratio shown first and qualified afterwards is read as a result that has
some caveats. The same numbers in the other order are read as what they are. So
this page renders, in order:

1. the four locked-configuration caveats, above the fold and not in an expander;
2. the interval, and §12.1's permutation-null statement;
3. only then the point estimate.

Everything after that is §18.2's list: cumulative return, monthly returns,
drawdown, selections over time, turnover, cost decomposition, all six §14
baselines, the with-and-without-2020 toggle, and the five largest months
annotated on the equity curve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import app_data as data

from . import components as ui
from . import theme

LOCKED = "ridge_36"

BASELINE_LABELS = {
    "ridge_36": "Locked model (ridge, 36-month window)",
    "momentum_only": "Momentum-only",
    "macro_only": "Macro-only (no momentum)",
    "ols": "OLS (no regularization)",
    "historical_average": "Historical average",
    "equal_weight_long_only": "Equal-weight long-only (funded)",
    "random_ranking_median": "Random ranking (median seed)",
}


def _locked_row(window: str) -> pd.Series:
    summary = data.performance_summary(window)
    return summary[summary.strategy == LOCKED].iloc[0]


def render() -> None:
    st.title("Backtest")
    ui.model_banner("forecast")

    window = ui.window_selector("backtest_window")
    locked = _locked_row(window)

    # ---- 1. The caveats, first -------------------------------------------
    ui.caveat_block(window)
    st.divider()

    # ---- 2. The interval and the null, before the number ------------------
    _lead_with_the_null(locked, window)
    st.divider()

    # ---- 3. Now the point estimate ----------------------------------------
    _headline(locked, window)

    st.divider()
    _equity_curve(window)
    _monthly_and_drawdown(window)
    _selections(window)
    _costs_and_turnover(window)
    _baselines(window)
    _concentration(window)

    ui.artifact_note(
        f"outputs/{'test_window/' if window == data.TEST else ''}performance_summary.csv",
        "portfolio_returns.csv",
        "baselines.csv",
        "cost_summary.csv",
        "locked_configuration_caveats.csv",
        "outputs/selection_null.csv",
    )
    ui.provenance_footer(
        5 if window == data.TEST else 4,
        "The locked test window was evaluated once (§15). Every look at it, including the "
        "ones that were not this backtest, is recorded in RUN_LOG.md — readable in full on "
        "the Methodology page.",
    )


# --------------------------------------------------------------------------
# The lead
# --------------------------------------------------------------------------


def _lead_with_the_null(locked: pd.Series, window: str) -> None:
    """§12.1's statement, and the interval, before the Sharpe ratio itself."""
    null = data.selection_null()
    observed = float(data.provenance(4)["selection_null"]["observed_max_sharpe"])
    median = float(null.max_sharpe.median())
    p90, p95 = null.max_sharpe.quantile([0.90, 0.95])
    percentile = float((null.max_sharpe <= observed).mean())
    share_positive = float((null.max_sharpe > 0).mean())

    st.markdown("### What this result is evidence of")

    st.markdown(
        f"""
The configuration behind every number on this page was chosen as the **best of twelve**
(§7.4). §12.1 asks the question that decides what such a choice is worth: *how large a
best-of-twelve Sharpe would pure noise produce?* It was answered by simulation —
**{len(null)} draws, pre-registered at 500 with seeds 0–499**, each one permuting the
return panel across months so that every configuration in the grid is skill-free by
construction, then running the identical §7.4 selection.

Under that null, best-of-twelve returns a median Sharpe of **{median:+.3f}**, a 90th
percentile of **{p90:+.3f}**, and a positive number in **{share_positive:.0%}** of draws.
The selection actually returned **{observed:+.3f}**, which sits at the
**{percentile:.0%} percentile** of the null — empirical **p = {1 - percentile:.3f}**.

> **This result is indistinguishable from what pure noise produces via this selection
> procedure.** Noise beats it roughly one time in nine.
"""
    )

    st.caption(
        "§12.1 is precise about scope: this is a statement about the **procedure**, not a "
        "prediction about the locked configuration's out-of-sample behaviour. It says what the "
        "*selection* is evidence of. What the configuration then did out-of-sample is the "
        "interval below."
    )

    _null_figure(null, observed, percentile)

    st.markdown("#### And here is the interval it earned out of sample")
    left, right = st.columns([1, 2])
    with left:
        ui.interval_metric(
            f"Annualized Sharpe — {data.WINDOW_LABELS[window]}",
            locked.ann_sharpe, locked.ann_sharpe_ci_lower, locked.ann_sharpe_ci_upper,
            help_text="Stationary bootstrap, expected block length 6, 10,000 replications (§11.2).",
        )
    with right:
        st.markdown(
            f"{ui.verdict(locked.ann_sharpe_ci_lower, locked.ann_sharpe_ci_upper, 'The Sharpe')}"
            f"\n\nOver **{int(locked.n_months)} months** the standard error on an annualized "
            "Sharpe is roughly **0.32** (§11.1), which is why an interval this wide is the "
            "expected outcome of measuring a small effect on a short sample rather than a "
            "defect of the measurement."
        )


def _null_figure(null: pd.DataFrame, observed: float, percentile: float) -> None:
    """The null distribution with the observed value marked — emphasis, not categorical."""
    fig = theme.figure(height=280)
    fig.add_trace(
        go.Histogram(
            x=null.max_sharpe, nbinsx=44,
            marker=dict(color=theme.CONTEXT, line=dict(color=theme.SURFACE, width=1)),
            name="Best-of-twelve under the null",
            hovertemplate="Sharpe %{x:.2f}<br>%{y} of 500 draws<extra></extra>",
        )
    )
    fig.add_vline(
        x=observed, line=dict(color=theme.CRITICAL, width=2),
        annotation_text=f"  observed {observed:+.3f} ({percentile:.0%} pctile)",
        annotation_position="top right",
        annotation_font=dict(color=theme.CRITICAL, size=12),
    )
    fig.add_vline(
        x=float(null.max_sharpe.median()), line=dict(color=theme.MUTED, width=1, dash="dash"),
        annotation_text=f"null median {null.max_sharpe.median():+.3f}  ",
        annotation_position="top left",
        annotation_font=dict(color=theme.MUTED, size=12),
    )
    fig.update_layout(
        title=dict(
            text="Best-of-twelve validation Sharpe under a null of no skill anywhere in the grid",
            font=dict(size=14, color=theme.INK_SECONDARY),
        ),
        hovermode="closest",
        bargap=0.02,
    )
    fig.update_xaxes(title_text="Annualized Sharpe")
    fig.update_yaxes(title_text="Draws")
    st.plotly_chart(fig, width="stretch")


# --------------------------------------------------------------------------
# The result
# --------------------------------------------------------------------------


def _headline(locked: pd.Series, window: str) -> None:
    st.markdown("### Headline metrics")

    columns = st.columns(4)
    with columns[0]:
        ui.interval_metric(
            "Annualized Sharpe", locked.ann_sharpe,
            locked.ann_sharpe_ci_lower, locked.ann_sharpe_ci_upper,
        )
    with columns[1]:
        ui.interval_metric(
            "Annualized net return", locked.ann_return,
            locked.ann_return_ci_lower, locked.ann_return_ci_upper, pct=True,
        )
    with columns[2]:
        ui.interval_metric(
            "Hit rate", locked.hit_rate, locked.hit_rate_ci_lower, locked.hit_rate_ci_upper,
            pct=True, help_text="Share of months with a positive net return.",
        )
    with columns[3]:
        st.metric("Months", f"{int(locked.n_months)}")
        st.caption(f"{locked.period_start} → {locked.period_end}")

    gross, net = float(locked.gross_ann_return), float(locked.ann_return)
    if gross < 0:
        cost_reading = (
            f"Gross of costs the strategy returned **{gross:+.2%}/yr**, so the "
            f"**{float(locked.total_cost_annual):.2%}/yr** cost drag deepened a loss rather than "
            "consuming a gain. Describing this as *costs ate the edge* would be more flattering "
            "than the data supports."
        )
    else:
        share = float(locked.total_cost_annual) / gross if gross else float("nan")
        cost_reading = (
            f"Gross **{gross:+.2%}/yr**, net **{net:+.2%}/yr** — §9's charges take "
            f"**{float(locked.total_cost_annual):.2%}/yr**, or {share:.0%} of the gross."
        )
    st.markdown(cost_reading)

    st.caption(
        f"Median monthly return **{float(locked.median_monthly):+.4f}** against a mean of "
        f"**{float(locked.mean_monthly):+.4f}** (§11.4 asks for both). Maximum drawdown "
        f"**{float(locked.max_drawdown):.2%}**, worst month **{float(locked.worst_month):+.2%}**, "
        f"best month **{float(locked.best_month):+.2%}**. Annualized volatility "
        f"**{float(locked.ann_vol):.2%}** "
        f"[{float(locked.ann_vol_ci_lower):.2%}, {float(locked.ann_vol_ci_upper):.2%}]."
    )


# --------------------------------------------------------------------------
# §18.2's exhibits
# --------------------------------------------------------------------------


def _returns(window: str, strategy: str = LOCKED) -> pd.DataFrame:
    frame = data.portfolio_returns(window)
    return frame[frame.strategy == strategy].sort_values("month").reset_index(drop=True)


def _equity_curve(window: str) -> None:
    st.markdown("### Cumulative return")

    returns = _returns(window)
    exclude_2020 = st.toggle(
        "Exclude calendar 2020 (§11.4)", value=False, key=f"ex2020_{window}",
        help="§11.4 requires every headline metric with and without 2020. On the test window "
             "the answer inverts — removing 2020 makes the result worse.",
    )
    series = returns[returns.month.dt.year != 2020] if exclude_2020 else returns

    curve = (1.0 + series.net).cumprod() - 1.0
    largest = series.reindex(series.net.abs().sort_values(ascending=False).index).head(5)

    fig = theme.figure(height=380, showlegend=True)
    fig.add_trace(
        go.Scatter(
            x=series.month, y=curve, mode="lines", name="Locked model, net of costs",
            line=dict(color=theme.ACCENT, width=2),
            hovertemplate="%{x|%b %Y}<br>cumulative %{y:+.2%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=largest.month, y=curve.loc[largest.index], mode="markers+text",
            name="Five largest-magnitude months (§11.4)",
            marker=dict(color=theme.CRITICAL, size=9, line=dict(color=theme.SURFACE, width=2)),
            text=[m.strftime("%b %y") for m in largest.month],
            textposition="top center",
            textfont=dict(size=11, color=theme.INK_SECONDARY),
            hovertemplate="%{x|%b %Y}<br>month return %{customdata:+.2%}<extra></extra>",
            customdata=largest.net,
        )
    )
    theme.zero_line(fig, "h")
    fig.update_yaxes(tickformat="+.0%", title_text="Cumulative net return")
    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Net of §9's trading and borrow charges. Collateral interest is excluded from the "
        "series — the dollar-neutral book's return is already an excess return, so the "
        "risk-free rate is not subtracted again when computing its Sharpe (§9.3)."
    )


def _monthly_and_drawdown(window: str) -> None:
    returns = _returns(window)
    left, right = st.columns(2)

    with left:
        st.markdown("##### Monthly net returns")
        fig = theme.figure(height=260)
        fig.add_trace(
            go.Bar(
                x=returns.month, y=returns.net,
                marker=dict(color=theme.diverging_colors(returns.net)),
                hovertemplate="%{x|%b %Y}<br>%{y:+.2%}<extra></extra>",
                name="Net monthly return",
            )
        )
        fig.update_yaxes(tickformat="+.0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Diverging by sign: blue above zero, red below, neutral at zero.")

    with right:
        st.markdown("##### Drawdown")
        curve = (1.0 + returns.net).cumprod()
        drawdown = curve / curve.cummax() - 1.0
        fig = theme.figure(height=260)
        fig.add_trace(
            go.Scatter(
                x=returns.month, y=drawdown, mode="lines", fill="tozeroy",
                line=dict(color=theme.CRITICAL, width=1.5),
                fillcolor="rgba(208,59,59,0.14)",
                hovertemplate="%{x|%b %Y}<br>%{y:.2%}<extra></extra>",
                name="Drawdown",
            )
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Peak-to-trough loss from the running high of the net equity curve.")


def _selections(window: str) -> None:
    """Which sectors the book held, month by month.

    Nine sectors is above the categorical ceiling, so this is an emphasis chart:
    long and short are the two roles that carry meaning, the flat middle five are
    context, and the y-axis names the sector so identity never rests on hue.
    """
    st.markdown("### Long / short selections over time")

    if window == data.TEST:
        frame = data.predictions(data.TEST)
        st.caption(
            "Phase 5's `forecast_rankings.csv` is per month rather than per sector-month, so "
            "the selection grid is rebuilt from `predictions.csv` by the §8 rule — rank on the "
            "predicted relative return, long the top two, short the bottom two."
        )
        ranks = frame.groupby("month").predicted.rank(ascending=False, method="first")
        frame = frame.assign(predicted_rank=ranks)
        n = frame.groupby("month").sector.transform("size")
        frame["position"] = np.select(
            [frame.predicted_rank <= 2, frame.predicted_rank > n - 2], ["long", "short"], "flat"
        )
    else:
        frame = data.forecast_rankings(data.PRE_TEST)

    sectors = sorted(frame.sector.unique())
    codes = {"short": -1, "flat": 0, "long": 1}
    grid = (
        frame.assign(code=frame.position.map(codes))
        .pivot_table(index="sector", columns="month", values="code")
        .reindex(sectors)
    )

    fig = theme.figure(height=320)
    fig.add_trace(
        go.Heatmap(
            z=grid.values, x=grid.columns, y=grid.index,
            colorscale=[[0.0, theme.NEG], [0.5, theme.MID], [1.0, theme.POS]],
            zmid=0, zmin=-1, zmax=1, showscale=False, xgap=1, ygap=1,
            hovertemplate="%{y} — %{x|%b %Y}<extra></extra>",
        )
    )
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(showgrid=False, zeroline=False)
    st.plotly_chart(fig, width="stretch")

    counts = frame.groupby(["sector", "position"]).size().unstack(fill_value=0)
    for column in ("long", "flat", "short"):
        if column not in counts:
            counts[column] = 0
    counts = counts[["long", "flat", "short"]].reset_index()
    st.markdown("##### Months in each role — the table view for the grid above")
    ui.dataframe(counts)
    st.caption(
        "Blue = long (+25% each on the top two ranks), red = short (−25% on the bottom two), "
        "neutral = flat. §8's locked portfolio: 100% gross, 0% net dollar exposure, monthly "
        "rebalance. Dollar-neutral is **not** beta-neutral — see the Risk Decomposition page."
    )


def _costs_and_turnover(window: str) -> None:
    st.markdown("### Costs and turnover")
    costs = data.cost_summary(window)
    returns = _returns(window)
    locked_cost = costs[costs.is_locked].iloc[0]

    left, right = st.columns([2, 3])

    with left:
        st.markdown("##### Cost drag, decomposed (§9.4)")
        pieces = pd.DataFrame(
            {
                "component": ["Trading (5bp per unit turnover)", "Short borrow (40bp/yr)"],
                "annual": [locked_cost.trading_cost_annual, locked_cost.borrow_cost_annual],
            }
        )
        fig = theme.figure(height=200)
        fig.add_trace(
            go.Bar(
                y=pieces.component, x=pieces.annual, orientation="h",
                marker=dict(color=[theme.ACCENT, theme.SUPPORT]),
                text=[f"{v:.2%}" for v in pieces.annual],
                textposition="outside",
                textfont=dict(color=theme.INK_SECONDARY),
                hovertemplate="%{y}<br>%{x:.3%}/yr<extra></extra>",
            )
        )
        fig.update_xaxes(tickformat=".1%", range=[0, float(pieces.annual.max()) * 1.45])
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Total **{float(locked_cost.total_cost_annual):.2%}/yr** on mean monthly turnover "
            f"of **{float(locked_cost.turnover_monthly_mean):.2f}** "
            f"({float(locked_cost.turnover_annual):.1f}× annually). Collateral interest of "
            f"{float(locked_cost.collateral_interest_annual_excluded):.2%}/yr is recorded and "
            "deliberately **excluded** from the return series (§9.3)."
        )

    with right:
        st.markdown("##### The §9.1 trading-cost sweep")
        ui.dataframe(
            costs.assign(
                trading=costs.trading_bp.map(lambda v: f"{v:.0f}bp"),
                locked=costs.is_locked.map({True: "← locked", False: ""}),
                gross=costs.ann_gross.map("{:+.2%}".format),
                net=costs.ann_net.map("{:+.2%}".format),
                total_cost=costs.total_cost_annual.map("{:.2%}".format),
            )[["trading", "locked", "gross", "net", "total_cost"]]
        )
        st.caption(
            "The locked assumption is `c = 5bp`. §9.1 permits the app to test 0/5/10/20bp, and "
            "the sweep is shown rather than the single number because a result that survives "
            "only at the lowest cost assumption in its own sweep is not a robust result."
        )

    st.markdown("##### Monthly turnover")
    fig = theme.figure(height=200)
    fig.add_trace(
        go.Scatter(
            x=returns.month, y=returns.turnover, mode="lines",
            line=dict(color=theme.CONTEXT, width=1.5), name="Turnover",
            hovertemplate="%{x|%b %Y}<br>%{y:.2f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=float(returns.turnover.mean()),
        line=dict(color=theme.ACCENT, width=2, dash="dash"),
        annotation_text=f"  mean {returns.turnover.mean():.2f}",
        annotation_font=dict(color=theme.ACCENT, size=12),
    )
    st.plotly_chart(fig, width="stretch")


def _baselines(window: str) -> None:
    st.markdown("### Against every §14 baseline")
    st.caption(
        "§14's bar: *the main model is not successful merely for being positive — it must beat "
        "momentum-only by a margin exceeding the noise.*"
    )

    summary = data.performance_summary(window)
    frame = summary.sort_values("ann_sharpe")

    fig = theme.figure(height=320)
    for row in frame.itertuples():
        color = theme.ACCENT if row.strategy == LOCKED else theme.CONTEXT
        label = BASELINE_LABELS.get(row.strategy, row.strategy)
        theme.interval_bar(
            fig, label, row.ann_sharpe, row.ann_sharpe_ci_lower, row.ann_sharpe_ci_upper,
            label, color,
        )
    theme.zero_line(fig, "v")
    fig.update_layout(
        title=dict(
            text="Annualized Sharpe with 95% bootstrap intervals — locked model in blue",
            font=dict(size=14, color=theme.INK_SECONDARY),
        ),
        hovermode="closest",
    )
    fig.update_xaxes(title_text="Annualized Sharpe")
    st.plotly_chart(fig, width="stretch")

    table = frame.assign(
        strategy_label=frame.strategy.map(lambda s: BASELINE_LABELS.get(s, s)),
        sharpe=[
            data.fmt_ci(r.ann_sharpe, r.ann_sharpe_ci_lower, r.ann_sharpe_ci_upper)
            for r in frame.itertuples()
        ],
        annual_return=[
            data.fmt_ci(r.ann_return, r.ann_return_ci_lower, r.ann_return_ci_upper, pct=True)
            for r in frame.itertuples()
        ],
    ).sort_values("ann_sharpe", ascending=False)
    ui.dataframe(
        table[["strategy_label", "sharpe", "annual_return", "return_basis", "n_months"]].rename(
            columns={
                "strategy_label": "Strategy",
                "sharpe": "Sharpe (95% CI)",
                "annual_return": "Annual return (95% CI)",
                "return_basis": "Return basis (§9.3)",
                "n_months": "Months",
            }
        )
    )

    locked_sharpe = float(summary[summary.strategy == LOCKED].ann_sharpe.iloc[0])
    beat = frame[frame.ann_sharpe > locked_sharpe]
    beat_labels = ", ".join(BASELINE_LABELS.get(s, s) for s in beat.strategy if s != LOCKED)
    st.markdown(
        f"**{len(beat)} of {len(frame) - 1} baselines outscore the locked model**"
        + (f": {beat_labels}." if beat_labels else ".")
        + " `return_basis` matters when reading that: the long-only book is **funded**, so its "
        "Sharpe is computed after subtracting the risk-free rate, while the dollar-neutral "
        "series are already excess returns and are not charged it twice (§9.3)."
    )

    random_null = data.random_ranking_distribution(window)
    st.caption(
        f"§14's random-ranking null, {len(random_null):,} seeds: mean annualized net "
        f"{random_null.ann_net_return.mean():+.2%}, mean cost drag "
        f"{random_null.total_cost_annual.mean():.2%}. Random rankings earn nothing and still "
        "pay to trade."
    )


def _concentration(window: str) -> None:
    """§11.4 — is the whole result a handful of months?"""
    if window != data.TEST:
        return

    st.markdown("### Is it a handful of months? (§11.4)")
    frame = data.concentration()

    fig = theme.figure(height=200)
    for row in frame.itertuples():
        color = theme.ACCENT if row.basis == "all months" else theme.CONTEXT
        fig.add_trace(
            go.Bar(
                y=[row.basis], x=[row.ann_sharpe], orientation="h",
                marker=dict(color=color), showlegend=False,
                text=[f"{row.ann_sharpe:+.3f}"], textposition="outside",
                textfont=dict(color=theme.INK_SECONDARY),
                hovertemplate=f"{row.basis}<br>Sharpe {row.ann_sharpe:+.3f} on "
                              f"{int(row.n_months)} months<extra></extra>",
            )
        )
    theme.zero_line(fig, "v")
    fig.update_xaxes(title_text="Annualized Sharpe", range=[-0.55, 0.35])
    st.plotly_chart(fig, width="stretch")

    detail = frame[frame.basis.str.contains("five largest")].iloc[0]
    st.markdown(
        f"§11.4 was written expecting 2020 to dominate. On the measured data it does not: "
        f"removing calendar 2020 makes the result **worse** "
        f"({float(frame[frame.basis.str.contains('2020')].ann_sharpe.iloc[0]):+.3f} against "
        f"{float(frame[frame.basis == 'all months'].ann_sharpe.iloc[0]):+.3f} on all months). "
        f"The five largest-magnitude months are **{detail.detail}** — the reflation and "
        "hiking-cycle rotations of 2021–2022, not the COVID crash."
    )
    ui.dataframe(
        frame.assign(sharpe=frame.ann_sharpe.map("{:+.3f}".format))[
            ["basis", "n_months", "sharpe", "mean_monthly", "median_monthly"]
        ].rename(columns={"basis": "Basis", "n_months": "Months", "sharpe": "Sharpe"})
    )
