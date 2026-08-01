"""Page 1 — Current Market View (DESIGN.md §18.2).

Latest macro observations and sector momentum, the Forecast Model's ranking for
next month, the §8 long/short selection it implies, and the §18.3 drivers behind
each sector's number.

**This is the only page permitted to show 2026 data** (§15). Everything else in
the project stops at 2025-12, because that is where the locked test window ends
and where reported performance ends with it. The prediction here is for a month
that has not happened: there is no realized return to score it against, and the
artifact it reads carries no `realized` column precisely so that it cannot
quietly become a performance number.

**And it is the model this project measured as having no detectable edge.** The
page says so in the same visual weight as the ranking itself. A live ranking is
the most persuasive thing an application like this can display and the least
supported by its own evidence; showing it without the finding attached would
undo the honesty of the other five pages.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import app_data as data
from src.scenario_lab import FEATURE_LABELS

from . import components as ui
from . import theme

FEATURE_UNITS = {
    "d_2y_bp": "bp", "d_slope_bp": "bp", "d_credit_bp": "bp", "oil_ret": "%",
}

DRIVER_LABELS = {**FEATURE_LABELS, "momentum": "Relative momentum (3-month)", "intercept": "Intercept"}


def render() -> None:
    st.title("Current Market View")
    ui.model_banner("forecast")

    predictions = data.current_predictions()
    asof = predictions.asof_month.iloc[0]
    target = predictions.month.iloc[0]

    _standing_finding(predictions)

    st.divider()
    _macro(asof)
    _momentum(asof)
    st.divider()
    _ranking(predictions, asof, target)
    _drivers(predictions)

    ui.artifact_note(
        "outputs/phase6/current_market.csv",
        "current_momentum.csv",
        "current_predictions.csv",
        "current_attribution.csv",
    )
    ui.provenance_footer(
        6,
        "The live forecast trains on a trailing 36-month window that reaches into the locked "
        "test period. That is a training read, disclosed in RUN_LOG.md — no month is scored "
        "and no metric here enters a performance claim (§15).",
    )


def _standing_finding(predictions: pd.DataFrame) -> None:
    """The measured result, at the same weight as the ranking below it."""
    locked = data.performance_summary(data.TEST)
    row = locked[locked.strategy == "ridge_36"].iloc[0]

    st.error(
        f"**Read this before the ranking.** Evaluated once on 2016–2025, this model produced "
        f"an annualized Sharpe of **{row.ann_sharpe:+.3f}** "
        f"(95% CI {row.ann_sharpe_ci_lower:+.3f} to {row.ann_sharpe_ci_upper:+.3f}) and an "
        f"annualized net return of **{row.ann_return:+.2%}** over {int(row.n_months)} months — "
        f"**no detectable edge**. Three of six §14 baselines beat it. The ranking below is what "
        f"the specified procedure outputs today; it is not evidence that following it works.",
        icon="🚫",
    )
    st.caption(ui.NOT_ADVICE)


def _macro(asof: pd.Timestamp) -> None:
    st.markdown("### Latest macro observations")

    market = data.current_market()
    latest = market.iloc[-1]

    columns = st.columns(4)
    features = ["d_2y_bp", "d_slope_bp", "d_credit_bp", "oil_ret"]
    for column, feature in zip(columns, features):
        with column:
            value = float(latest[feature])
            percentile = latest.get(f"pctile_{feature}")
            display = f"{value:+.2%}" if feature == "oil_ret" else f"{value:+.0f}bp"
            st.metric(FEATURE_LABELS[feature], display)
            if pd.notna(percentile):
                st.caption(
                    f"{percentile:.0%} percentile of monthly moves observed through "
                    f"{asof:%b %Y} — expanding window, so it is ranked against history and "
                    "never against the future (§13.1)."
                )
            else:
                st.caption("No percentile: fewer than 60 months of history at this point.")

    st.caption(
        f"Levels at {asof:%d %b %Y}: 2-year **{latest.lvl_DGS2:.2f}%**, 10-year "
        f"**{latest.lvl_DGS10:.2f}%**, curve slope **{latest.slope_pct:+.2f}%**, Baa−Aaa credit "
        f"spread **{latest.credit_pct:.2f}%**, WTI **${latest.oil_usd:.2f}**, 3-month bill "
        f"**{latest.rf_3m_pct:.2f}%**. Rates and spreads in basis points, returns in decimals."
    )

    st.markdown(f"##### The last {len(market)} months")
    tab_rates, tab_credit, tab_oil = st.tabs(["Rates", "Credit spread", "Oil"])

    with tab_rates:
        fig = theme.figure(height=260, showlegend=True)
        fig.add_trace(
            go.Scatter(
                x=market.month, y=market.lvl_DGS2, mode="lines", name="2-year yield",
                line=dict(color=theme.SERIES[0], width=2),
                hovertemplate="%{x|%b %Y}<br>2y %{y:.2f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=market.month, y=market.lvl_DGS10, mode="lines", name="10-year yield",
                line=dict(color=theme.SERIES[1], width=2),
                hovertemplate="%{x|%b %Y}<br>10y %{y:.2f}%<extra></extra>",
            )
        )
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Two series, two direct identities in the legend. The slope is their gap.")

    with tab_credit:
        fig = theme.figure(height=260)
        fig.add_trace(
            go.Scatter(
                x=market.month, y=market.credit_pct, mode="lines", fill="tozeroy",
                line=dict(color=theme.SERIES[0], width=2),
                fillcolor="rgba(42,120,214,0.12)", name="Baa − Aaa",
                hovertemplate="%{x|%b %Y}<br>%{y:.2f}%<extra></extra>",
            )
        )
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "The Baa − Aaa default spread — a **quality differential within investment grade**, "
            "not a broad risk-appetite gauge (§17.2). Conclusions about *credit* here are "
            "conclusions about that."
        )

    with tab_oil:
        fig = theme.figure(height=260)
        fig.add_trace(
            go.Scatter(
                x=market.month, y=market.oil_usd, mode="lines",
                line=dict(color=theme.SERIES[0], width=2), name="WTI",
                hovertemplate="%{x|%b %Y}<br>$%{y:.2f}<extra></extra>",
            )
        )
        fig.update_yaxes(tickprefix="$")
        st.plotly_chart(fig, width="stretch")


def _momentum(asof: pd.Timestamp) -> None:
    st.markdown("### Sector momentum")

    momentum = data.current_momentum()
    model_input = momentum[momentum.is_model_input].sort_values(
        "momentum_relative", ascending=False
    )

    fig = theme.figure(height=280)
    fig.add_trace(
        go.Bar(
            x=model_input.sector, y=model_input.momentum_relative,
            marker=dict(color=theme.diverging_colors(model_input.momentum_relative)),
            text=[f"{v:+.1%}" for v in model_input.momentum_relative],
            textposition="outside", textfont=dict(color=theme.INK_SECONDARY, size=11),
            hovertemplate="%{x}<br>3-month relative momentum %{y:+.2%}<extra></extra>",
            name="3-month relative momentum",
        )
    )
    fig.update_yaxes(tickformat="+.0%")
    st.plotly_chart(fig, width="stretch")

    st.caption(
        f"§5 Feature 5, as of {asof:%b %Y}: trailing 3-month return **minus the benchmark's**, "
        "which is the definition the model reads. The 3-month lookback is the locked one; the "
        "table below carries all four for context."
    )

    wide = momentum.pivot(index="sector", columns="lookback_months", values="momentum_relative")
    wide.columns = [f"{c}-month" for c in wide.columns]
    ui.dataframe(
        wide.reset_index().style.format({c: "{:+.2%}" for c in wide.columns}),
    )


def _ranking(predictions: pd.DataFrame, asof: pd.Timestamp, target: pd.Timestamp) -> None:
    st.markdown(f"### Ranking for {target:%B %Y}")

    row = predictions.iloc[0]
    st.caption(
        f"Standing at **{asof:%d %b %Y}**, the locked `{row.configuration}` configuration was "
        f"refit from scratch on its trailing **{int(row.n_train)}** training pairs "
        f"(targets {pd.Timestamp(row.train_first_target):%b %Y} → "
        f"{pd.Timestamp(row.train_last_target):%b %Y}) and asked for {target:%B %Y}. Ridge "
        f"penalty selected in-window by generalized cross-validation: α = {row.ridge_alpha:g}."
    )

    ordered = predictions.sort_values("predicted", ascending=False)
    highlighted = set(ordered[ordered.position != "flat"].sector)

    fig = theme.figure(height=300)
    fig.add_trace(
        go.Bar(
            x=ordered.sector, y=ordered.predicted,
            marker=dict(color=theme.emphasis_colors(ordered.sector, highlighted)),
            customdata=ordered.position,
            text=[p if p != "flat" else "" for p in ordered.position],
            textposition="outside", textfont=dict(color=theme.INK_SECONDARY, size=11),
            hovertemplate="%{x}<br>predicted relative return %{y:+.3%}"
                          "<br>position: %{customdata}<extra></extra>",
            name="Predicted relative return",
        )
    )
    fig.update_yaxes(tickformat="+.1%", title_text="Predicted relative return")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Blue carries a position, gray does not — the emphasis is the book, not nine sector "
        "identities. Position and weight are also in the table below, so the roles never rest "
        "on color alone."
    )

    ui.dataframe(
        ordered.assign(
            Rank=ordered.predicted_rank.astype(int),
            Predicted=ordered.predicted.map("{:+.3%}".format),
            Weight=ordered.weight.map("{:+.0%}".format),
            Position=ordered.position,
        )[["Rank", "sector", "Predicted", "Weight", "Position"]].rename(
            columns={"sector": "Sector"}
        )
    )

    st.warning(
        "**A prediction is not a point forecast of next month's return.** The selected "
        "configuration's predictions have a standard deviation of 0.0090 against 0.0313 for the "
        "relative returns they predict (§17.7) — the model forecasts a small fraction of what "
        "it aims at, which is what §6.2 expects. Read the ordering, not the magnitudes.",
        icon="⚠️",
    )


def _drivers(predictions: pd.DataFrame) -> None:
    """§18.3's contribution decomposition, for the Forecast Model."""
    st.markdown("### What drives each sector's number (§18.3)")

    attribution = data.current_attribution()
    sectors = list(predictions.sort_values("predicted_rank").sector)
    sector = st.selectbox("Sector", sectors, index=0, key="driver_sector")

    frame = attribution[attribution.sector == sector].copy()
    frame["label"] = frame.feature.map(lambda f: DRIVER_LABELS.get(f, f))
    frame = frame.sort_values("contribution")

    fig = theme.figure(height=260)
    fig.add_trace(
        go.Bar(
            y=frame.label, x=frame.contribution, orientation="h",
            marker=dict(color=theme.diverging_colors(frame.contribution)),
            customdata=frame[["z", "beta_standardized"]],
            hovertemplate="%{y}<br>contribution %{x:+.4%}"
                          "<br>standardized feature z = %{customdata[0]:+.2f}"
                          "<br>β = %{customdata[1]:+.5f}<extra></extra>",
            name="Contribution",
        )
    )
    theme.zero_line(fig, "v")
    fig.update_xaxes(tickformat="+.2%", title_text="Contribution to the predicted relative return")
    st.plotly_chart(fig, width="stretch")

    total = float(frame.contribution.sum())
    predicted = float(predictions.loc[predictions.sector == sector, "predicted"].iloc[0])
    positive = frame.nlargest(1, "contribution").iloc[0]
    negative = frame.nsmallest(1, "contribution").iloc[0]

    st.markdown(
        f"**Top positive driver:** {positive.label} ({positive.contribution:+.4%}). "
        f"**Top negative driver:** {negative.label} ({negative.contribution:+.4%}). "
        f"Contributions sum to {total:+.4%} against a prediction of {predicted:+.4%} — "
        f"§18.3's identity `ŷ = α + Σ β·Z` holds exactly, because this is the same arithmetic "
        f"that produced the number rather than a separate explanation of it."
    )
    st.caption(
        "**The features are correlated** (§17.2): monthly changes in the Baa−Aaa spread "
        "correlate −0.23 with Δ10Y and −0.34 with the oil return. This chart apportions shared "
        "variance by the regression's conditioning; it does not measure independent channels. "
        "Decomposing the **Forecast** Model — the Scenario Lab decomposes the other one."
    )
