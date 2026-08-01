"""Page 4 — Model Diagnostics (DESIGN.md §18.2).

OLS vs Ridge vs Pooled, the coefficient heatmap, rolling coefficients with the
§17.1 GICS breaks annotated, rolling beta, prediction errors, hit rate,
ablations with intervals, and §12's specification-uncertainty histogram.

Two exhibits here carry more weight than the rest:

- **The §7.4 selection table.** Rank correlation between the development and
  validation periods across the twelve configurations is **−0.224**. A ranking
  that does not replicate between adjacent halves of the same sample is a
  ranking of noise, and this page shows both halves rather than the winning one.
- **The §12 histogram.** 192 configurations, and the interpretation rule was
  written before the numbers: if the locked configuration sits in the middle of a
  distribution that straddles zero, the strategy's performance is not robust to
  specification choices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import app_data as data
from src.scenario_lab import FEATURE_LABELS

from . import components as ui
from . import theme

LOCKED = "ridge_36"
FEATURE_ORDER = ["d_2y_bp", "d_slope_bp", "d_credit_bp", "oil_ret", "momentum"]
DRIVER_LABELS = {**FEATURE_LABELS, "momentum": "Relative momentum"}


def render() -> None:
    st.title("Model Diagnostics")
    ui.model_banner("forecast")

    _selection_grid()
    st.divider()
    _specification_distribution()
    st.divider()
    _coefficient_heatmap()
    _rolling_sensitivity()
    st.divider()
    _prediction_quality()
    _ablations()

    ui.artifact_note(
        "outputs/model_selection.csv",
        "coefficient_history.csv",
        "rolling_sensitivity.csv",
        "outputs/phase6/rolling_sensitivity_full.csv",
        "gics_breaks.csv",
        "specification_distribution.csv",
        "ablations.csv",
        "predictions.csv",
    )
    ui.provenance_footer(3)


# --------------------------------------------------------------------------
# §7.4 and §6.4 — OLS vs Ridge vs Pooled
# --------------------------------------------------------------------------


def _selection_grid() -> None:
    st.markdown("### OLS vs Ridge vs Pooled — the §7.4 selection grid")

    selection = data.model_selection()
    wide = selection.pivot(index="configuration", columns="period", values="ann_sharpe")
    wide = wide.join(
        selection[selection.period == "validation"].set_index("configuration")[
            ["model", "window", "is_winner", "ci_overlaps_winner"]
        ]
    ).reset_index()

    fig = theme.figure(height=360, showlegend=True)
    fig.add_trace(
        go.Scatter(
            x=wide.development, y=wide.validation, mode="markers+text",
            marker=dict(
                color=[theme.ACCENT if w else theme.CONTEXT for w in wide.is_winner],
                size=[15 if w else 10 for w in wide.is_winner],
                line=dict(color=theme.SURFACE, width=2),
            ),
            text=wide.configuration, textposition="top center",
            textfont=dict(size=10, color=theme.MUTED),
            name="Configuration",
            hovertemplate="<b>%{text}</b><br>development %{x:+.3f}"
                          "<br>validation %{y:+.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line=dict(color=theme.BASELINE, width=1, dash="dot"))
    fig.add_vline(x=0, line=dict(color=theme.BASELINE, width=1, dash="dot"))
    fig.update_layout(
        title=dict(
            text="Each configuration's Sharpe in the two halves of the pre-test sample",
            font=dict(size=14, color=theme.INK_SECONDARY),
        ),
        hovermode="closest", showlegend=False,
    )
    fig.update_xaxes(title_text="Development period Sharpe (1999–2010)", showgrid=True, gridcolor=theme.GRID)
    fig.update_yaxes(title_text="Validation period Sharpe (2011–2015)")
    st.plotly_chart(fig, width="stretch")

    correlation = wide.development.corr(wide.validation, method="spearman")
    st.markdown(
        f"**Rank correlation between the two halves: {correlation:+.3f}.** If the grid were "
        "ranking anything real, a configuration that did well in one era would tend to do well "
        "in the other. It does not. The selected `ridge_36` — the blue point — scores "
        f"**{float(wide[wide.is_winner].development.iloc[0]):+.3f}** on development against "
        f"**{float(wide[wide.is_winner].validation.iloc[0]):+.3f}** on the validation period it "
        "was selected on. §7.4 requires one specification to carry into the locked test, so one "
        "is carried; nothing about that choice is evidence it is the best of the twelve."
    )

    validation = selection[selection.period == "validation"].sort_values(
        "ann_sharpe", ascending=False
    )
    st.markdown("##### Validation-period scores, with intervals")
    fig = theme.figure(height=340)
    for row in validation.itertuples():
        color = theme.ACCENT if row.is_winner else theme.CONTEXT
        theme.interval_bar(
            fig, row.configuration, row.ann_sharpe,
            row.ann_sharpe_ci_lower, row.ann_sharpe_ci_upper, row.configuration, color,
        )
    theme.zero_line(fig, "v")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Validation-period annualized Sharpe")
    st.plotly_chart(fig, width="stretch")

    overlapping = int(validation.ci_overlaps_winner.sum())
    st.caption(
        f"**{overlapping} of {len(validation)} configurations have intervals overlapping the "
        "winner's.** The winner's interval is not a significance statement about the winner: it "
        "is the maximum of twelve noisy estimates, so its point estimate is biased upward and a "
        "percentile bootstrap around it does not correct for the selection. §12.1's permutation "
        "null — on the Backtest page — is what does address it."
    )

    ui.dataframe(
        validation.assign(
            sharpe=[
                data.fmt_ci(r.ann_sharpe, r.ann_sharpe_ci_lower, r.ann_sharpe_ci_upper)
                for r in validation.itertuples()
            ],
            ic=[
                data.fmt_ci(r.mean_ic, r.mean_ic_ci_lower, r.mean_ic_ci_upper)
                for r in validation.itertuples()
            ],
            winner=validation.is_winner.map({True: "← selected", False: ""}),
        )[["configuration", "model", "window", "sharpe", "ic", "mean_turnover", "winner"]].rename(
            columns={
                "configuration": "Configuration", "model": "Model", "window": "Window",
                "sharpe": "Sharpe (95% CI)", "ic": "Mean Spearman IC (95% CI)",
                "mean_turnover": "Turnover", "winner": "",
            }
        )
    )

    st.warning(
        "**Four of the twelve carry no macro information at all** (§17.6). The four macro "
        "features are sector-invariant — one value per month, shared by all nine sectors — and a "
        "pooled model estimates one shared coefficient each, so each macro feature adds the same "
        "number to all nine predictions and cannot reorder them. The pooled variant is a "
        "**momentum-plus-fixed-effects ranker**, and §14's momentum-only baseline is its natural "
        "comparison. Its §18.3 attribution shows exactly zero macro contribution — the model "
        "reported honestly, not a broken chart.",
        icon="ℹ️",
    )

    st.caption(
        "**Squared error is not comparable across the pooled/per-sector split** (§6.4), because "
        "pooled predictions are cross-sectional deviations rather than levels. No RMSE or R² "
        "figure compares the two families here; only ranking statistics do. The selection "
        "criterion is also **gross of costs**, so it is blind to turnover — the cost-adjusted "
        "diagnostic happens to agree on this data, which is an observed fact about this run and "
        "not a property of the method (§17.7)."
    )


# --------------------------------------------------------------------------
# §12
# --------------------------------------------------------------------------


def _specification_distribution() -> None:
    st.markdown("### Specification uncertainty — all 192 configurations (§12)")
    window = ui.window_selector("spec_window")

    distribution = data.specification_distribution(window)
    locked = distribution[distribution.is_locked]
    locked_sharpe = float(locked.ann_sharpe_net.iloc[0]) if len(locked) else np.nan

    fig = theme.figure(height=320)
    fig.add_trace(
        go.Histogram(
            x=distribution.ann_sharpe_net, nbinsx=40,
            marker=dict(color=theme.CONTEXT, line=dict(color=theme.SURFACE, width=1)),
            hovertemplate="Sharpe %{x:.2f}<br>%{y} configurations<extra></extra>",
            name="192 configurations",
        )
    )
    fig.add_vline(
        x=locked_sharpe, line=dict(color=theme.ACCENT, width=2),
        annotation_text=f"  locked {locked_sharpe:+.3f}",
        annotation_position="top right", annotation_font=dict(color=theme.ACCENT, size=12),
    )
    fig.add_vline(x=0, line=dict(color=theme.BASELINE, width=1, dash="dot"))
    fig.update_layout(hovermode="closest", bargap=0.02)
    fig.update_xaxes(title_text="Annualized Sharpe, net of costs")
    fig.update_yaxes(title_text="Configurations")
    st.plotly_chart(fig, width="stretch")

    median = float(distribution.ann_sharpe_net.median())
    q1, q3 = distribution.ann_sharpe_net.quantile([0.25, 0.75])
    positive = float((distribution.ann_sharpe_net > 0).mean())
    positive_alpha = float((distribution.alpha_annual > 0).mean())
    percentile = float((distribution.ann_sharpe_net <= locked_sharpe).mean())

    columns = st.columns(4)
    columns[0].metric("Median Sharpe", f"{median:+.3f}")
    # The quartiles go in a caption rather than `st.metric`'s delta slot, which
    # would render a directional arrow inferred from the string's leading number.
    columns[1].metric("IQR", f"{q3 - q1:.3f}")
    columns[1].caption(f"[{q1:+.3f}, {q3:+.3f}]")
    columns[2].metric("Positive Sharpe", f"{positive:.1%}")
    columns[3].metric("Positive alpha", f"{positive_alpha:.1%}")

    st.markdown(
        f"The locked configuration sits at the **{percentile:.0%} percentile of its own grid**. "
        "§12's interpretation rule, written before the numbers: *if the locked configuration "
        "sits in the middle of the distribution and the distribution straddles zero, the correct "
        "conclusion is that this strategy's performance is not robust to specification choices.* "
        "That is the conclusion."
    )
    st.caption(
        "**No individual intervals on the 192** (v2.8). These are point estimates on the same "
        "months; what the exhibit measures is their dispersion under specification choice, which "
        "is a property of researcher degrees of freedom rather than a sampling estimate. "
        "Attaching an interval to each would invite the precise misreading the section exists to "
        "prevent — that the top of the distribution is a result."
        + (
            "  \n\n**On the pre-test window the 192 share only 71 months**, set by the longest "
            "training window crossed with the longest momentum lookback, and the locked "
            "configuration scores +0.512 on those 71 rather than the +0.026 it scores over its "
            "own 164 (§17.8). The two are never the same number. This does not bind on the test "
            "window, where all 192 share all 120 months."
            if window == data.PRE_TEST
            else ""
        )
    )


# --------------------------------------------------------------------------
# Coefficients
# --------------------------------------------------------------------------


def _coefficient_heatmap() -> None:
    st.markdown("### Forecast Model coefficient heatmap")

    history = data.coefficient_history()
    frame = history[history.feature != "intercept"]
    grid = (
        frame.groupby(["sector", "feature"]).beta_standardized.mean()
        .unstack()
        .reindex(columns=[f for f in FEATURE_ORDER if f in frame.feature.unique()])
    )
    limit = float(np.abs(grid.values).max())

    fig = theme.figure(height=340)
    fig.add_trace(
        go.Heatmap(
            z=grid.values, x=[DRIVER_LABELS.get(c, c) for c in grid.columns], y=grid.index,
            colorscale=[[0.0, theme.NEG], [0.5, theme.MID], [1.0, theme.POS]],
            zmid=0, zmin=-limit, zmax=limit, xgap=2, ygap=2,
            colorbar=dict(title=dict(text="β", side="right"), outlinewidth=0, thickness=12),
            hovertemplate="%{y} — %{x}<br>mean standardized β %{z:+.4f}<extra></extra>",
        )
    )
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(showgrid=False, zeroline=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Mean standardized coefficient across every walk-forward refit on the pre-test window. "
        "Diverging blue↔red on a neutral midpoint, because the sign is the point. Standardized "
        "rather than raw, so the four features are on one scale — raw units differ by orders of "
        "magnitude between a basis point and an oil return."
    )
    ui.dataframe(grid.round(4).reset_index())


def _rolling_sensitivity() -> None:
    """§17.3's rolling coefficient paths, with §17.1's break lines."""
    st.markdown("### Rolling Sensitivity Model coefficients (§17.3)")

    full = st.toggle(
        "Extend through 2025 (Phase 6 descriptive refit)", value=True, key="rolling_full",
        help="Phase 2's rolling windows all end before September 2016, so none of them can "
             "straddle a GICS break. The Phase 6 refit is where §17.1's annotation becomes "
             "visible — and it is descriptive, never out-of-sample.",
    )
    rolling = data.rolling_sensitivity(full_sample=full)
    breaks = data.gics_breaks()

    left, right = st.columns(2)
    feature = left.selectbox(
        "Feature", list(FEATURE_LABELS), format_func=lambda f: FEATURE_LABELS[f],
        key="rolling_feature",
    )
    sectors = sorted(rolling.sector.unique())
    focus = right.selectbox("Emphasize sector", sectors, index=sectors.index("XLU"), key="rolling_sector")

    frame = rolling[rolling.feature == feature]

    fig = theme.figure(height=380, showlegend=True)
    for sector in sectors:
        path = frame[frame.sector == sector].sort_values("window_end")
        if sector == sector and sector != focus:
            fig.add_trace(
                go.Scatter(
                    x=path.window_end, y=path.beta_relative, mode="lines",
                    line=dict(color=theme.CONTEXT, width=1),
                    name="Other sectors", legendgroup="context",
                    showlegend=sector == sectors[0],
                    hovertemplate=f"{sector} — %{{x|%b %Y}}<br>β %{{y:+.5f}}<extra></extra>",
                )
            )
    path = frame[frame.sector == focus].sort_values("window_end")
    fig.add_trace(
        go.Scatter(
            x=list(path.window_end) + list(path.window_end[::-1]),
            y=list(path.ci_upper) + list(path.ci_lower[::-1]),
            fill="toself", fillcolor="rgba(42,120,214,0.12)",
            line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
            name=f"{focus} 95% interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=path.window_end, y=path.beta_relative, mode="lines",
            line=dict(color=theme.ACCENT, width=2.5), name=focus,
            hovertemplate=f"{focus} — %{{x|%b %Y}}<br>β %{{y:+.5f}}<extra></extra>",
        )
    )
    for row in breaks.itertuples():
        theme.annotated_vline(fig, row.date, f" {row.ticker} {row.date:%Y-%m}")
    theme.zero_line(fig, "h")
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title_text="Relative coefficient (raw units)")
    fig.update_xaxes(title_text="Window end month")
    st.plotly_chart(fig, width="stretch")

    spanning = int(rolling.spans_gics_break.sum()) if "spans_gics_break" in rolling else 0
    st.caption(
        f"60-month trailing windows, labelled by their end month. Red dashed lines are §17.1's "
        f"structural breaks: **XLF lost real estate in September 2016** and **XLK lost "
        f"Alphabet, Meta and the media names in September 2018**. "
        + (
            f"**{spanning:,} coefficient rows sit on windows straddling a break** — a window that "
            "contains one is fitting a single coefficient across two different underlying "
            "baskets, and a 2016 break contaminates windows through 2021."
            if spanning
            else "No window here straddles a break, because every Phase 2 window ends before "
                 "September 2016 — the flag is silent by calendar, not because it is inert."
        )
    )
    if full:
        st.info(
            "**Descriptive only.** This refit spans 1999–2025 including the locked test window. "
            "§15 and §21 permit it at Phase 6 and require it to be labelled as such; it produces "
            "no strategy return and is never presented as out-of-sample. The Scenario Lab "
            "continues to serve the 1999–2015 coefficients.",
            icon="ℹ️",
        )


# --------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------


def _prediction_quality() -> None:
    st.markdown("### Prediction errors and hit rate")
    window = ui.window_selector("diag_window")

    frame = data.predictions(window)
    if "configuration" in frame.columns:
        frame = frame[frame.configuration == LOCKED]

    left, right = st.columns(2)

    with left:
        st.markdown("##### Predicted vs realized, every sector-month")
        fig = theme.figure(height=320)
        fig.add_trace(
            go.Scatter(
                x=frame.predicted, y=frame.realized, mode="markers",
                marker=dict(color=theme.ACCENT, size=5, opacity=0.45,
                            line=dict(color="rgba(0,0,0,0)", width=0)),
                name="Sector-month",
                hovertemplate="predicted %{x:+.3%}<br>realized %{y:+.3%}<extra></extra>",
            )
        )
        fig.add_hline(y=0, line=dict(color=theme.BASELINE, width=1, dash="dot"))
        fig.add_vline(x=0, line=dict(color=theme.BASELINE, width=1, dash="dot"))
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title_text="Predicted relative return", tickformat="+.1%", showgrid=True, gridcolor=theme.GRID)
        fig.update_yaxes(title_text="Realized relative return", tickformat="+.1%")
        st.plotly_chart(fig, width="stretch")

        sd_predicted = float(frame.predicted.std())
        sd_realized = float(frame.realized.std())
        st.caption(
            f"Predictions have a standard deviation of **{sd_predicted:.4f}** against "
            f"**{sd_realized:.4f}** for the returns they predict — the model forecasts a small "
            "fraction of what it aims at. §6.2 says outright to expect this; it means a "
            "prediction should never be quoted as a point forecast of next month's return."
        )

    with right:
        st.markdown("##### Monthly rank information coefficient")
        if window == data.TEST:
            monthly = data.forecast_rankings(data.TEST)
            ic, hit = monthly.ic, monthly.hit
        else:
            monthly = data.model_selection_spreads()
            monthly = monthly[monthly.configuration == LOCKED]
            ic, hit = monthly.ic, monthly.hit

        fig = theme.figure(height=320)
        fig.add_trace(
            go.Bar(
                x=monthly.month, y=ic, marker=dict(color=theme.diverging_colors(ic)),
                hovertemplate="%{x|%b %Y}<br>Spearman IC %{y:+.3f}<extra></extra>",
                name="Spearman IC",
            )
        )
        fig.add_hline(
            y=float(ic.mean()), line=dict(color=theme.INK_SECONDARY, width=2, dash="dash"),
            annotation_text=f"  mean {ic.mean():+.3f}",
            annotation_font=dict(color=theme.INK_SECONDARY, size=12),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Spearman rank correlation between the predicted and realized ordering, month by "
            f"month. Mean **{ic.mean():+.3f}**, positive in **{(ic > 0).mean():.0%}** of months. "
            f"Monthly hit rate **{hit.mean():.1%}**."
        )


def _ablations() -> None:
    st.markdown("### Feature ablations (§11.5)")
    window = ui.window_selector("ablation_window")
    frame = data.ablations(window).sort_values("delta_sharpe")

    fig = theme.figure(height=280)
    for row in frame.itertuples():
        color = theme.ACCENT if row.delta_sharpe_excludes_zero else theme.CONTEXT
        theme.interval_bar(
            fig, DRIVER_LABELS.get(row.removed_feature, row.removed_feature),
            row.delta_sharpe, row.delta_sharpe_ci_lower, row.delta_sharpe_ci_upper,
            row.removed_feature, color,
        )
    theme.zero_line(fig, "v")
    fig.update_layout(
        title=dict(
            text="Change in Sharpe from removing each feature, with 95% intervals",
            font=dict(size=14, color=theme.INK_SECONDARY),
        ),
        hovermode="closest",
    )
    fig.update_xaxes(title_text="Δ Sharpe")
    st.plotly_chart(fig, width="stretch")

    excludes = int(frame.delta_sharpe_excludes_zero.sum())
    ui.dataframe(
        frame.assign(
            removed=frame.removed_feature.map(lambda f: DRIVER_LABELS.get(f, f)),
            delta=[
                data.fmt_ci(r.delta_sharpe, r.delta_sharpe_ci_lower, r.delta_sharpe_ci_upper)
                for r in frame.itertuples()
            ],
            excl=frame.delta_sharpe_excludes_zero.map({True: "yes", False: "no"}),
        )[["removed", "base_ann_sharpe", "ablated_ann_sharpe", "delta", "excl"]].rename(
            columns={
                "removed": "Feature removed", "base_ann_sharpe": "Base Sharpe",
                "ablated_ann_sharpe": "Ablated Sharpe", "delta": "Δ Sharpe (95% CI)",
                "excl": "Interval excludes zero",
            }
        )
    )
    st.caption(
        f"**Five uncorrected comparisons**, of which {excludes} has an interval excluding zero. "
        "At a 5% level roughly one in five such comparisons would be expected to do that by "
        "chance. No individual ablation is quoted as a discovery here, and none is the basis of "
        "any claim in this project."
    )
