"""Page 5 — Risk Decomposition (DESIGN.md §18.2, §10).

Beta/alpha regression tables single- and multi-factor, t-statistics, rolling
beta, hedged vs unhedged equity curves, and a plain-English reading of what the
numbers mean.

§10.1 states why the page exists, and the analogy is worth keeping: before
crediting a runner's time you ask whether they had a tailwind. A dollar-neutral
book is not a beta-neutral one — long tech at beta 1.2 and short utilities at
beta 0.5 is zero net dollars and **+0.175** net market exposure, which over a
decade of rising markets generates a positive Sharpe that has nothing to do with
macro variables. Without this decomposition the headline Sharpe is
uninterpretable.

On the measured data the warning **did not bite**, and that is itself a result:
realized beta is +0.099 on the test window and −0.097 pre-test, both inside
§10.2's ±0.2 band. The decomposition is what allows that sentence to be asserted
rather than assumed.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import app_data as data

from . import components as ui
from . import theme

LADDER_LABELS = {
    "market_only_spy": "Market only (SPY)",
    "market_only_ff": "Market only (French MKT-RF)",
    "market_momentum_ff": "Market + momentum",
    "market_momentum_sector": "Market + sector momentum",
    "market_momentum_size_value": "Market + momentum + size + value",
}

LADDER_MEANING = {
    "market_only_spy": "Survival means: not just market exposure.",
    "market_only_ff": "The same rung against French's market factor.",
    "market_momentum_ff": "Survival means: macro adds value beyond the momentum signal.",
    "market_momentum_sector": "Momentum control built from this project's own panel.",
    "market_momentum_size_value": "Survival means: not a disguised style tilt.",
}


def render() -> None:
    st.title("Risk Decomposition")
    ui.model_banner("forecast")

    st.markdown(
        "**Why this page exists.** Part of any return comes from picking sectors well (skill) "
        "and part may come from accidentally holding net market exposure during a decade when "
        "the market rose (tailwind). This separates them. §10.2's rules, stated before the "
        "numbers: **|t(α)| > 2** means alpha is distinguishable from zero; **|t(α)| < 2** means "
        "the correct statement is *indistinguishable from zero*, which is a legitimate finding; "
        "**|β| > 0.2** means the book is not market-neutral in practice and the hedged variant "
        "governs."
    )

    window = ui.window_selector("risk_window")
    decomposition = data.risk_decomposition(window)

    _beta(decomposition, window)
    st.divider()
    _alpha_ladder(decomposition, window)
    st.divider()
    _rolling_beta(window)
    _hedged(window)

    ui.artifact_note(
        f"outputs/{'test_window/' if window == data.TEST else ''}risk_decomposition.csv",
        "rolling_beta.csv",
        "hedged_variant.csv",
        "factor_exposures.csv",
    )
    ui.provenance_footer(5 if window == data.TEST else 4)


def _beta(decomposition: pd.DataFrame, window: str) -> None:
    st.markdown("### Realized market exposure")

    single = decomposition[decomposition.model == "market_only_spy"].iloc[0]
    beta = float(single.single_factor_realized_beta) if "single_factor_realized_beta" in single else float(single.realized_beta)
    statement = (
        single.single_factor_beta_statement
        if "single_factor_beta_statement" in single
        else single.beta_statement
    )

    columns = st.columns([1, 3])
    with columns[0]:
        st.metric("Realized β vs SPY", f"{beta:+.3f}")
        st.caption(f"R² {float(single.r_squared):.3f} · t {float(single.t_spy):+.2f}")
    with columns[1]:
        st.success(statement.capitalize() + ".", icon="✅") if abs(beta) <= 0.2 else st.error(
            statement.capitalize() + ".", icon="🚫"
        )
        if window == data.TEST:
            st.markdown(
                "**This was a pre-registered miss, and it is recorded as one.** `RUN_LOG.md`'s "
                "Phase 5 pre-registration predicted realized beta would move and possibly leave "
                "the ±0.2 band, with the hedged variant as the informative exhibit. It did not. "
                "§10.1's specific scenario — long tech, short utilities, hidden market exposure "
                "— did not materialize on either window this project measured."
            )


def _alpha_ladder(decomposition: pd.DataFrame, window: str) -> None:
    st.markdown("### Alpha, rung by rung (§10.3)")

    flattened = data.nested_t_statistics_are_flattened(decomposition)
    if flattened:
        st.error(
            "**The t-statistic column in this artifact is stale and is suppressed below.** "
            "Before DESIGN.md v2.10 both phase runners wrote this table with "
            "`.assign(**tag, **reading)`, and `reading` is the *market-only* rung's "
            "interpretation — so every row's `alpha_t_newey_west` was overwritten with the first "
            "rung's value and §10.3's key comparison could not be read from the file. Point "
            "estimates and intervals were never affected and are shown. §10.2 calls the "
            "t-statistic the number that determines whether there is a result, so a wrong one "
            "under a caveat is worse than none. Re-run `scripts/run_phase5.py` — a disclosed "
            "second look at the locked window under §15 — to restore it.",
            icon="🚫",
        )

    frame = decomposition.copy()
    frame["label"] = frame.model.map(lambda m: LADDER_LABELS.get(m, m))

    fig = theme.figure(height=300)
    for row in frame.itertuples():
        color = theme.ACCENT if data.excludes_zero(
            row.alpha_annual_ci_lower, row.alpha_annual_ci_upper
        ) else theme.CONTEXT
        theme.interval_bar(
            fig, row.label, row.alpha_annual,
            row.alpha_annual_ci_lower, row.alpha_annual_ci_upper, row.label, color,
        )
    theme.zero_line(fig, "v")
    fig.update_layout(
        title=dict(
            text="Annualized alpha with 95% bootstrap intervals",
            font=dict(size=14, color=theme.INK_SECONDARY),
        ),
        hovermode="closest",
    )
    fig.update_xaxes(title_text="Annualized alpha", tickformat="+.1%")
    st.plotly_chart(fig, width="stretch")

    table = frame.assign(
        alpha=[
            data.fmt_ci(r.alpha_annual, r.alpha_annual_ci_lower, r.alpha_annual_ci_upper, pct=True)
            for r in frame.itertuples()
        ],
        t=frame.alpha_t_newey_west.map("{:+.2f}".format),
        r2=frame.r_squared.map("{:.3f}".format),
        meaning=frame.model.map(LADDER_MEANING),
    )
    columns = ["label", "factors", "alpha", "t", "r2", "meaning"]
    names = {
        "label": "Alpha measured against", "factors": "Factors", "alpha": "Annualized α (95% CI)",
        "t": "t(α), Newey-West", "r2": "R²", "meaning": "What survival would mean",
    }
    if flattened:
        columns.remove("t")
    ui.dataframe(table[columns].rename(columns=names))

    market_only = frame[frame.model == "market_only_spy"].iloc[0]
    with_momentum = frame[frame.model == "market_momentum_ff"].iloc[0]
    st.markdown(
        f"**Alpha is indistinguishable from zero at every rung.** Against the market alone, "
        f"**{market_only.alpha_annual:+.2%}/yr**; against market + momentum, "
        f"**{with_momentum.alpha_annual:+.2%}/yr**, with R² rising from "
        f"**{market_only.r_squared:.3f} to {with_momentum.r_squared:.3f}**. §10.3's conclusion "
        "was written before the numbers: *if alpha vanishes once momentum is included, the "
        "honest conclusion is that the macro variables contribute nothing beyond the momentum "
        "signal.* That is the conclusion"
        + (
            ", with the added detail that on this window there was no positive alpha to vanish."
            if float(market_only.alpha_annual) < 0
            else "."
        )
    )
    st.caption(
        "Standard errors are Newey-West with `maxlags=6` (§10.2), because monthly strategy "
        "returns are autocorrelated and plain OLS errors would overstate the t-statistic. "
        "Intervals come from §11.2's stationary bootstrap over **jointly resampled** rows — "
        "strategy and factor returns drawn together, or the regression being bootstrapped is not "
        "the regression being reported. **Factor alignment is approximate** (§17.8): French's "
        "calendar months against §4.3's last-SPY-trading-day anchors, a residual mismatch of at "
        "most one session, not corrected."
    )


def _rolling_beta(window: str) -> None:
    st.markdown("### Rolling beta (§10.4)")

    rolling = data.rolling_beta(window).sort_values("month")
    fig = theme.figure(height=280)
    fig.add_trace(
        go.Scatter(
            x=rolling.month, y=rolling.rolling_beta_through_t, mode="lines",
            line=dict(color=theme.ACCENT, width=2), name="36-month rolling β",
            hovertemplate="%{x|%b %Y}<br>β %{y:+.3f}<extra></extra>",
        )
    )
    fig.add_hrect(
        y0=-0.2, y1=0.2, fillcolor="rgba(12,163,12,0.07)", line_width=0,
        annotation_text=" §10.2 neutrality band", annotation_position="top left",
        annotation_font=dict(color=theme.MUTED, size=11),
    )
    theme.zero_line(fig, "h")
    fig.update_yaxes(title_text="Market beta")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "36-month window. **A beta drifting upward over the test period would indicate "
        "increasing hidden market exposure** — the specific thing §10.4 asks this chart to "
        "reveal. The `trailing_beta_usable_at_t` column in the artifact is the same estimate "
        "shifted a month, which is what the hedge below is allowed to use."
    )


def _hedged(window: str) -> None:
    st.markdown("### Hedged vs unhedged (§10.5)")

    hedged = data.hedged_variant(window).sort_values("month")
    unhedged_curve = (1.0 + hedged.unhedged).cumprod() - 1.0
    hedged_curve = (1.0 + hedged.hedged).cumprod() - 1.0

    fig = theme.figure(height=340, showlegend=True)
    fig.add_trace(
        go.Scatter(
            x=hedged.month, y=unhedged_curve, mode="lines", name="Unhedged",
            line=dict(color=theme.SERIES[0], width=2),
            hovertemplate="%{x|%b %Y}<br>unhedged %{y:+.2%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hedged.month, y=hedged_curve, mode="lines", name="Beta-hedged",
            line=dict(color=theme.SERIES[1], width=2),
            hovertemplate="%{x|%b %Y}<br>hedged %{y:+.2%}<extra></extra>",
        )
    )
    theme.zero_line(fig, "h")
    fig.update_yaxes(tickformat="+.0%", title_text="Cumulative return")
    st.plotly_chart(fig, width="stretch")

    def sharpe(series: pd.Series) -> float:
        return float(series.mean() / series.std(ddof=1) * (12 ** 0.5))

    unhedged_sharpe, hedged_sharpe = sharpe(hedged.unhedged), sharpe(hedged.hedged)
    columns = st.columns(3)
    columns[0].metric("Unhedged Sharpe", f"{unhedged_sharpe:+.3f}")
    columns[1].metric("Hedged Sharpe", f"{hedged_sharpe:+.3f}")
    columns[2].metric("Months compared", f"{len(hedged)}")

    st.markdown(
        f"§10.5 calls this comparison one of the most informative outputs in the project, and "
        f"the reason is what it would have shown had the answer gone the other way: **if the "
        f"hedged Sharpe collapsed toward zero while the unhedged one looked healthy, the "
        f"unhedged result was market exposure.** Here it moves from **{unhedged_sharpe:+.3f}** "
        f"to **{hedged_sharpe:+.3f}**"
        + (
            " — the small positive beta was a mild *help* in a rising market, not a disguised "
            "long position."
            if window == data.TEST
            else "."
        )
    )
    st.caption(
        "The hedge shorts SPY in the amount of the **trailing** 36-month beta, estimated on "
        "months strictly before the one it hedges. Sizing it with the month it hedges would turn "
        "a counterfactual into hindsight and flatter the exact comparison this exists to make "
        "honest — `tests/test_risk_decomposition.py` asserts the hedge ratio never sees its own "
        "month. The series is shorter than the full window because the first 36 months are spent "
        "estimating the first usable beta."
    )
