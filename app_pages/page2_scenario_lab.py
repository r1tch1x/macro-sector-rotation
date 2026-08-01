"""Page 2 — Scenario Lab (DESIGN.md §18.2).

Sliders for Δ2Y and Δ10Y (with the slope derived and displayed), ΔCredit and the
oil return; §13.2's five named presets; updated sensitivities, ranking,
§18.3 feature-contribution charts, and the difference from baseline.

**This page uses the Sensitivity Model, and the banner says so on every render**
(§18.2's explicit requirement). The single computation it performs is
`scenario_lab.apply_shock` — one forward pass through coefficients Phase 2 fitted
and wrote to disk, which is exactly what §18.1 permits and all that it permits.

**There is no momentum control**, though §18.2's sentence lists one. §6.1, §6.3
and CLAUDE.md all state that the Sensitivity Model has no momentum term and that
the two models' inputs are never mixed; a momentum slider here would have no
coefficient to multiply against, and wiring it to the Forecast Model's momentum
beta is the specific error the two-model architecture exists to prevent. The
narrower rule wins and DESIGN.md v2.10 amends §18.2 to match.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import app_data as data
from src.scenario_lab import (
    FEATURE_LABELS,
    SCENARIO_FEATURES,
    Shock,
    apply_shock,
    coefficient_interval_table,
    contribution_table,
    difference_from_baseline,
    load_scenario_coefficients,
)

from . import components as ui
from . import theme

# What the coefficient table quotes each feature at. §20's headline numbers are
# per 50bp for rates and per 10% for oil, so the app uses the same units the
# written summary does.
QUOTED_PER = {"d_2y_bp": 50.0, "d_slope_bp": 50.0, "d_credit_bp": 25.0, "oil_ret": 0.10}

QUOTED_LABEL = {
    "d_2y_bp": "per +50bp parallel rise",
    "d_slope_bp": "per +50bp steepening (10-year only)",
    "d_credit_bp": "per +25bp credit widening",
    "oil_ret": "per +10% oil",
}


@st.cache_resource
def _coefficients():
    """The stored §6.1 fit, loaded once per server (§18.1's `cache_resource`)."""
    return load_scenario_coefficients(data.OUTPUTS)


def render() -> None:
    st.title("Scenario Lab")
    ui.model_banner("sensitivity")

    stored = _coefficients()
    st.caption(
        f"Serving `scenario_lab_coefficients.csv` — {stored.n_obs} months, fit period "
        f"`{stored.fit_period}` (1999–2015, the widest window §15 permits before the locked "
        f"test). Features: {', '.join(FEATURE_LABELS[f] for f in stored.features)}. No momentum "
        "term, no lag."
    )

    shock = _controls()
    scenario = apply_shock(stored, shock)
    baseline = apply_shock(stored, Shock())

    _rotation(scenario, shock)
    _contributions(scenario, stored)
    _difference(scenario, baseline, shock)
    _coefficients_table(stored)
    _regime_warning()
    _episode_check()

    ui.artifact_note(
        "outputs/scenario_lab_coefficients.csv",
        "scenario_lab_fit_summary.csv",
        "stress_scenario_moves.csv",
        "outputs/test_window/stress_scenario_comparison.csv",
    )
    ui.provenance_footer(2, "Coefficients are Phase 2's. Phase 6 does not refit what this page serves.")


# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------


def _controls() -> Shock:
    st.markdown("### Set a scenario")

    presets = data.stress_scenario_moves()
    labels = ["Custom"] + list(presets.label)
    choice = st.selectbox(
        "§13.2 preset", labels, index=0, key="preset",
        help="The actual factor moves from five named episodes, accumulated over each episode's "
             "months: basis-point features sum, the oil return compounds.",
    )

    if choice == "Custom":
        defaults = Shock()
    else:
        row = presets[presets.label == choice].iloc[0]
        defaults = Shock.from_features({f: float(row[f]) for f in SCENARIO_FEATURES})
        st.caption(
            f"**{row.label}** — {row.character}. {row.start} → {row.end}, "
            f"{int(row.n_months)} month(s). Move the sliders to depart from the preset."
        )

    left, right = st.columns(2)
    with left:
        d_2y = st.slider(
            "Δ 2-year yield (bp)", -150.0, 400.0, float(defaults.d_2y_bp), step=1.0, key="d2y"
        )
        d_credit = st.slider(
            "Δ credit spread, Baa − Aaa (bp)", -60.0, 150.0, float(defaults.d_credit_bp),
            step=1.0, key="dcredit",
        )
    with right:
        d_10y = st.slider(
            "Δ 10-year yield (bp)", -150.0, 400.0, float(defaults.d_10y_bp), step=1.0, key="d10y"
        )
        oil = st.slider(
            "Oil return", -0.60, 0.60, float(defaults.oil_ret), step=0.01, format="%+.2f",
            key="oil",
        )

    shock = Shock(d_2y_bp=d_2y, d_10y_bp=d_10y, d_credit_bp=d_credit, oil_ret=oil)

    st.info(
        f"**Derived curve slope: {shock.d_slope_bp:+.0f}bp** (Δ10Y − Δ2Y). The regression basis "
        f"is (Δ2Y, ΔSlope), so in these coefficients **Δ2Y is the parallel-shift response and "
        f"ΔSlope is the 10-year-only response**. A long-duration sector splits one relationship "
        f"across the two, which is why §6.1 gates utilities on both jointly rather than on "
        f"either alone.",
        icon="📐",
    )
    return shock


# --------------------------------------------------------------------------
# Exhibits
# --------------------------------------------------------------------------


def _rotation(scenario: pd.DataFrame, shock: Shock) -> None:
    st.markdown("### Estimated sector rotation")

    if shock.is_baseline:
        st.caption("All inputs are zero, so every response is zero. Move a slider or pick a preset.")

    fig = theme.figure(height=330)
    fig.add_trace(
        go.Bar(
            x=scenario.sector, y=scenario.predicted_relative,
            marker=dict(color=theme.diverging_colors(scenario.predicted_relative)),
            text=[f"{v:+.1%}" for v in scenario.predicted_relative],
            textposition="outside", textfont=dict(color=theme.INK_SECONDARY, size=11),
            customdata=scenario[["predicted_absolute", "predicted_benchmark"]],
            hovertemplate="%{x}<br>relative %{y:+.2%}"
                          "<br>absolute %{customdata[0]:+.2%}"
                          "<br>of which market %{customdata[1]:+.2%}<extra></extra>",
            name="Predicted relative response",
        )
    )
    theme.zero_line(fig, "h")
    fig.update_yaxes(tickformat="+.0%", title_text="Relative to the S&P 500")
    st.plotly_chart(fig, width="stretch")

    market = float(scenario.predicted_benchmark.iloc[0])
    st.markdown(
        f"**The market's own response to this shock is {market:+.2%}.** §6.1 asks for that "
        "decomposition to be surfaced, because reporting only the absolute number credits a "
        "sector with the market's move while reporting only the relative one hides what a "
        "holder would actually experience. `absolute = relative + market`, exactly — the "
        "market leg is one extra regression, not an approximation."
    )

    ui.dataframe(
        scenario.assign(
            Rank=scenario["rank"].astype(int),
            Relative=scenario.predicted_relative.map("{:+.2%}".format),
            Absolute=scenario.predicted_absolute.map("{:+.2%}".format),
            Market=scenario.predicted_benchmark.map("{:+.2%}".format),
        )[["Rank", "sector", "Relative", "Absolute", "Market"]].rename(
            columns={"sector": "Sector"}
        )
    )


def _contributions(scenario: pd.DataFrame, stored) -> None:
    st.markdown("### Where each sector's response comes from (§18.3)")

    sector = st.selectbox("Sector", list(scenario.sector), key="scenario_sector")
    frame = contribution_table(scenario, sector).sort_values("contribution")

    fig = theme.figure(height=240)
    fig.add_trace(
        go.Bar(
            y=frame.label, x=frame.contribution, orientation="h",
            marker=dict(color=theme.diverging_colors(frame.contribution)),
            hovertemplate="%{y}<br>%{x:+.2%}<extra></extra>",
            name="Contribution",
        )
    )
    theme.zero_line(fig, "v")
    fig.update_xaxes(tickformat="+.1%", title_text="Contribution to the relative response")
    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Decomposing the **Sensitivity** Model. **The feature block is correlated** (§17.2): "
        "Δ2Y with ΔSlope at −0.25, credit with Δ10Y at −0.23, credit with oil at −0.34. The "
        "regression handles that correctly, but this chart apportions shared variance by "
        "conditioning — report the contributions, do not describe them as independent channels."
    )


def _difference(scenario: pd.DataFrame, baseline: pd.DataFrame, shock: Shock) -> None:
    with st.expander("Difference from baseline (§18.2)"):
        delta = difference_from_baseline(scenario, baseline)
        st.caption(
            "Baseline is the zero shock. The Sensitivity Model is linear and drift is excluded "
            "from the ranking, so with no drift the baseline is identically zero and this table "
            "restates the scenario — which is the honest answer: a linear model's response to a "
            "shock *is* the difference it makes. The panel earns its keep when comparing two "
            "non-trivial scenarios."
        )
        ui.dataframe(
            delta.assign(
                Scenario=delta.predicted_relative.map("{:+.2%}".format),
                Baseline=delta.predicted_relative_baseline.map("{:+.2%}".format),
                Difference=delta.delta_relative.map("{:+.2%}".format),
            )[["sector", "Scenario", "Baseline", "Difference"]].rename(
                columns={"sector": "Sector"}
            )
        )


def _coefficients_table(stored) -> None:
    st.markdown("### The coefficients behind all of this")

    table = coefficient_interval_table(stored, QUOTED_PER)
    feature = st.radio(
        "Feature", list(SCENARIO_FEATURES), horizontal=True,
        format_func=lambda f: FEATURE_LABELS[f], key="coef_feature",
    )
    frame = table[table.feature == feature].sort_values("beta_relative_scaled")

    fig = theme.figure(height=320)
    for row in frame.itertuples():
        color = theme.ACCENT if row.excludes_zero else theme.CONTEXT
        theme.interval_bar(
            fig, row.sector, row.beta_relative_scaled, row.ci_lower_scaled, row.ci_upper_scaled,
            row.sector, color,
        )
    theme.zero_line(fig, "v")
    fig.update_layout(
        title=dict(
            text=f"Relative response {QUOTED_LABEL[feature]}, with 95% bootstrap intervals",
            font=dict(size=14, color=theme.INK_SECONDARY),
        ),
        hovermode="closest",
    )
    fig.update_xaxes(tickformat="+.1%", title_text="Relative response")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Blue where the interval excludes zero, gray where it does not — and the table below "
        "repeats both, so the distinction never rests on color. Intervals are stationary "
        "bootstrap, block length 6, 10,000 replications (§11.2)."
    )

    ui.dataframe(
        frame.assign(
            Response=[
                data.fmt_ci(r.beta_relative_scaled, r.ci_lower_scaled, r.ci_upper_scaled, pct=True)
                for r in frame.itertuples()
            ],
            t=frame.t_hc3.map("{:+.2f}".format),
            Excludes_zero=frame.excludes_zero.map({True: "yes", False: "no"}),
        )[["sector", "Response", "t", "Excludes_zero", "partial_r2"]].rename(
            columns={
                "sector": "Sector",
                "Response": f"Relative response {QUOTED_LABEL[feature]} (95% CI)",
                "t": "t (HC3)",
                "Excludes_zero": "Interval excludes zero",
                "partial_r2": "Partial R²",
            }
        ).sort_values("Sector")
    )


def _regime_warning() -> None:
    st.warning(
        "**These are averages over regimes that disagree** (§17.3). Across 144 rolling 60-month "
        "windows on 1999–2015, only **4 of 36** sector × feature coefficient paths hold a single "
        "sign throughout — XLE on oil, XLU on the slope, XLP and XLV on Δ2Y. The other 32 change "
        "sign at some point. Any single-number sensitivity is an average over eras that do not "
        "agree, and XLK's Δ2Y coefficient is the documented case: **+2.11% per 50bp (t = +2.63)** "
        "on 1999–2010, against **−1.22% (t = −2.10)** on 2016–2025. The Model Diagnostics page "
        "shows the full rolling paths.",
        icon="⚠️",
    )


def _episode_check() -> None:
    """§13.2's out-of-sample check on the Sensitivity Model."""
    st.markdown("### Does the model get real episodes right? (§13.2)")

    comparison = data.stress_scenario_comparison(data.TEST)
    frame = comparison.sort_values("spearman_rho", ascending=False)

    fig = theme.figure(height=280)
    fig.add_trace(
        go.Bar(
            x=frame.label, y=frame.spearman_rho,
            marker=dict(color=theme.diverging_colors(frame.spearman_rho)),
            text=[f"ρ {v:+.2f}" for v in frame.spearman_rho],
            textposition="outside", textfont=dict(color=theme.INK_SECONDARY, size=11),
            customdata=frame[["spearman_p", "sign_agreement", "check_is_out_of_sample"]],
            hovertemplate="%{x}<br>ρ %{y:+.3f} (p = %{customdata[0]:.3f})"
                          "<br>sign agreement %{customdata[1]:.0%}"
                          "<br>out-of-sample: %{customdata[2]}<extra></extra>",
            name="Rank agreement",
        )
    )
    theme.zero_line(fig, "h")
    fig.update_yaxes(title_text="Spearman rank correlation, predicted vs realized", range=[-0.4, 1.0])
    st.plotly_chart(fig, width="stretch")

    ui.dataframe(
        frame.assign(
            rho=frame.spearman_rho.map("{:+.3f}".format),
            p=frame.spearman_p.map("{:.3f}".format),
            agreement=frame.sign_agreement.map("{:.0%}".format),
            oos=frame.check_is_out_of_sample.map({True: "yes", False: "no — inside the fit window"}),
        )[["label", "rho", "p", "agreement", "oos"]].rename(
            columns={
                "label": "Episode", "rho": "Spearman ρ", "p": "p",
                "agreement": "Sign agreement", "oos": "Out-of-sample?",
            }
        )
    )

    st.markdown(
        "**Four of five point the right way, and this is the weakest-powered exhibit in the "
        "project.** Nine sectors give a rank correlation a standard error near 0.35, these are "
        "five uncorrected tests, and the taper tantrum sits *inside* the coefficients' own fit "
        "window — it is not out-of-sample evidence and is not offered as any. The 2022 hiking "
        "cycle is negative (**ρ = −0.167**) and that was **pre-registered**: the prediction ranks "
        "XLK highest because XLK's Δ2Y coefficient is positive on 1999–2015, the wrong-sign era "
        "§17.3 documents. Finding it so is evidence for regime dependence rather than against "
        "the pipeline. The pattern is *consistent with* this project's thesis — contemporaneous "
        "sensitivity is real while prediction is not — and it is **weak** evidence for it."
    )
