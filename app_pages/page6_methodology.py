"""Page 6 — Methodology (DESIGN.md §18.2).

Data sources, feature equations, the timing diagram, §6.3's two-model
distinction, portfolio construction, the full cost treatment, the validation
structure, §1's glossary, and the complete limitations from §17.

§17's opening instruction governs this page: *document these, don't hide them.*
So the limitations are not an appendix here — they sit in the same tab strip as
everything else, at the same weight, and `RUN_LOG.md` ships in full rather than
in summary. §23's sixth success criterion is that limitations are stated by the
author rather than discovered by the reader, and a disclosure a reader has to
take on trust is weaker than one they can read.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import app_data as data

from . import components as ui

GLOSSARY = [
    ("Basis point (bp)", "One hundredth of a percent. 50bp = 0.50%. Used for interest rates because the moves are small."),
    ("Yield", "The annual interest rate an investor earns for lending money. Government bond yields are the baseline \"price of money.\""),
    ("Yield curve / slope", "10-year yield minus 2-year yield. *Steepening* usually signals expected growth; *flattening or inverting* often precedes slowdowns."),
    ("Credit spread", "Extra yield risky corporate borrowers pay above safe government borrowing. Widening = fear; tightening = confidence."),
    ("ETF", "A fund that trades like a single stock but holds a basket. One ETF per sector serves as that sector's price."),
    ("Return", "Percentage change in value over a period, including dividends."),
    ("Relative return (excess return)", "A sector's return *minus* the market's. If tech returns +3% and the market +2%, tech's relative return is +1%. This is what the project predicts."),
    ("Long / short", "Long = you own it and profit if it rises. Short = you borrowed and sold it, and profit if it falls."),
    ("Dollar-neutral", "Equal dollars long and short, so the total position size nets to zero."),
    ("Beta", "How much a position moves when the overall market moves. Beta 1.0 = moves with the market; 0.5 = half as much."),
    ("Alpha", "Return remaining after removing everything explained by market exposure. The part attributable to skill."),
    ("Sharpe ratio", "Return per unit of risk — roughly annual return divided by annual volatility. Above 1.0 is good; below 0.5 is weak."),
    ("Drawdown", "Peak-to-trough loss. A maximum drawdown of 15% means that at the worst point you were down 15% from your high."),
    ("Backtest", "Replaying a strategy on historical data to see how it would have performed."),
    ("Look-ahead bias", "The cardinal sin: using information that would not have been available at the time. Makes results look great and be worthless."),
    ("Walk-forward", "A backtest that trains only on the past at every step, specifically to avoid look-ahead bias."),
    ("Regression", "A statistical method fitting a line through data to estimate \"when X changes by 1, Y changes by this much.\""),
    ("Coefficient", "The \"this much\" from the sentence above."),
    ("Ridge regression", "Regression with a penalty keeping estimated coefficients from becoming extreme. Useful when data is noisy."),
    ("Out-of-sample", "Tested on data the model was never trained on. The only results that count."),
]


def render() -> None:
    st.title("Methodology")

    st.markdown(f"> {ui.TWO_MODELS}")
    st.caption("DESIGN.md §6.3. Both this page and the README are required to carry a version of this paragraph.")

    tabs = st.tabs(
        ["Two models", "Data", "Features & timing", "Portfolio & costs",
         "Validation", "Limitations", "Run log", "Glossary"]
    )

    with tabs[0]:
        _two_models()
    with tabs[1]:
        _data()
    with tabs[2]:
        _features()
    with tabs[3]:
        _portfolio()
    with tabs[4]:
        _validation()
    with tabs[5]:
        _limitations()
    with tabs[6]:
        _run_log()
    with tabs[7]:
        _glossary()


def _two_models() -> None:
    st.markdown("### The central architecture (§6)")

    left, right = st.columns(2)
    with left:
        st.info(ui.SENSITIVITY_BANNER)
        st.markdown(
            """
```
r_relative,i,t = α_i + β_i,1·Δ2Y_t + β_i,2·ΔSlope_t
                 + β_i,3·ΔCredit_t + β_i,4·OilRet_t + ε_i,t
```

**No time lag. No momentum feature** — momentum is a forecasting variable and has no place
in a same-month sensitivity measurement.

- Drives the **Scenario Lab**, and nothing else.
- Fit on 1999–2015 (§15), HC3 standard errors with Newey-West `maxlags=6` alongside.
- R² is respectable: 0.29 for XLE on oil, 0.16 for XLU.
- Absolute coefficients are **derived, never re-estimated**, via the exact identity
  `β_absolute = β_relative + β_SPY`. One extra regression in total, not one per sector.
"""
        )
    with right:
        st.info(ui.FORECAST_BANNER)
        st.markdown(
            """
```
r_relative,i,t+1 = α_i + β_i,1·Δ2Y_t + β_i,2·ΔSlope_t + β_i,3·ΔCredit_t
                   + β_i,4·OilRet_t + β_i,5·Mom_i,t + ε_i,t+1
```

**Lagged t → t+1. Momentum included.**

- Drives the **backtest**, and nothing else.
- R² near zero and unstable coefficients — §6.2's stated expectation, and what was measured.
- Refit from scratch every month on a trailing 36-month window; ridge penalty chosen
  in-window by generalized cross-validation, never on validation data.
"""
        )

    st.markdown("#### The §6.1 pipeline gate")
    checks = data.sensitivity_sign_checks()

    # The statistic column is the artifact's own `detail` string rather than a
    # formatted β and t. XLU's hard gate is a **joint** test across Δ2Y and
    # ΔSlope, so it has an F and a p and no single coefficient — rendering it
    # through a β column prints "nan" beside a gate that passed, which reads as
    # a broken check. `detail` carries whichever statistic the check actually
    # used, which is also what makes the two tiers comparable in one table.
    ui.dataframe(
        checks.assign(
            outcome=[
                "pass" if row.passed else ("FAIL" if row.tier == "hard" else "wrong sign — reported")
                for row in checks.itertuples()
            ],
            r2=checks.partial_r2.map(lambda v: "—" if pd.isna(v) else f"{v:.4f}"),
        )[["tier", "sector", "feature", "expected_sign", "outcome", "detail", "r2"]].rename(
            columns={
                "tier": "Tier", "sector": "Sector", "feature": "Feature",
                "expected_sign": "Expected sign", "outcome": "Outcome",
                "detail": "Measured", "r2": "Partial R²",
            }
        )
    )
    failed_soft = checks[(~checks.passed) & (checks.tier == "soft")]
    if not failed_soft.empty:
        names = ", ".join(f"{r.sector} on {r.feature}" for r in failed_soft.itertuples())
        st.caption(
            f"**{len(failed_soft)} soft check came out with the wrong sign: {names}.** It is "
            "reported here rather than debugged: §6.1 designates these soft precisely so a "
            "negative finding reaches the limitations section instead of starting a debugging "
            "spiral. XLK's positive rate coefficient over 1999–2015 is §17.3's headline evidence "
            "that these sensitivities are regime-dependent."
        )
    st.caption(
        "**Hard gates blocked Phase 1 and are asserted in `tests/test_expected_signs.py`.** XLE's "
        "oil coefficient must be positive with |t| > 5 — close to definitional, since energy "
        "revenues are a direct function of the crude price. XLU's Δ2Y and ΔSlope must both be "
        "negative with a joint HC3 Wald p < 0.05; the sign constraint is load-bearing, because a "
        "two-sided F-test alone would pass a sector responding strongly in the *wrong* "
        "direction. **Soft checks are computed, logged and reported, never asserted** — a wrong "
        "sign there is a finding for the limitations section, not a bug. XLF on the curve slope "
        "is the one that came out weak, and it was designated soft in advance precisely so a "
        "negative finding would be reported rather than debugged away."
    )


def _data() -> None:
    st.markdown("### Data sources (§4)")
    st.markdown(
        """
- **Prices** — nine SPDR sector ETFs (XLF, XLK, XLE, XLI, XLU, XLB, XLP, XLV, XLY), all
  launched December 1998, plus SPY as benchmark and month-end anchor. Total returns,
  dividend-adjusted.
- **Macro** — FRED daily series only, never the monthly ones: those are period averages and
  will not align with a month-end ETF price. `DGS2`, `DGS10`, `DBAA`, `DAAA`, `DCOILWTICO`,
  `DGS3MO`, plus the ICE BofA OAS series and `BAA10Y` for robustness.
- **Factors** — Ken French's library for MKT-RF, SMB, HML and MOM (§10.3).

**Snapshots are immutable.** Every pull lands in `data/raw/` under a dated filename that is
never overwritten and never edited; the writer raises if the target exists. Downstream code
reads the snapshot pinned by `config.yaml: snapshot_date` — never the live API — and only
`scripts/fetch_data.py` is permitted to touch the network. The FRED key comes from the
environment and never from configuration, code, notebooks, fixtures, or logs.
"""
    )
    st.markdown("##### Snapshot manifest — tracked, with SHA256")
    ui.dataframe(data.snapshot_manifest())

    st.markdown("##### §4.4 validation gates, on the pinned snapshot")
    report = data.validation_report()
    ui.dataframe(
        report.assign(passed=report.passed.map({True: "pass", False: "FAIL"})).rename(
            columns={"check": "Check", "passed": "Result", "detail": "Detail"}
        )
    )

    st.caption(
        "**Month-end alignment** (§4.3): the anchor is SPY's last trading day of the month. A "
        "macro level is the last observation on or before that anchor, searching back at most 7 "
        "calendar days; beyond that the month is marked **incomplete** and dropped rather than "
        "filled. Rates and spreads are in basis points, returns in decimals, and every column "
        "name or docstring states its unit."
    )


def _features() -> None:
    st.markdown("### Features (§5) and the timing that makes them honest")
    st.markdown(
        """
| # | Feature | Definition | Unit |
|---|---|---|---|
| 1 | Δ2Y | Month-over-month change in the 2-year Treasury yield | bp |
| 2 | ΔSlope | Change in (10-year − 2-year) | bp |
| 3 | ΔCredit | Change in the Baa − Aaa default spread | bp |
| 4 | OilRet | WTI spot return | decimal |
| 5 | Momentum | Trailing 3-month return **minus the benchmark's** — a *difference*, not a level | decimal |

In this basis **Δ2Y is the parallel-shift response and ΔSlope is the 10-year-only response**.
A long-duration asset splits one relationship across two coefficients, which is why §6.1 gates
utilities on both jointly rather than on either alone.
"""
    )

    st.markdown("#### Timing — the t → t+1 gap")
    st.markdown(
        """
```
month:        t-2        t-1         t        t+1
              ────────────────────────────────────
features      X_t-2      X_t-1      X_t        ·
returns       y_t-2      y_t-1      y_t       y_t+1   ← predicted
                 │          │         │
training pairs   (X_t-2,y_t-1)  (X_t-1,y_t)   │
                 └──────────────────┘         │
                    newest available ─────────┘
                    when standing at t
```

Standing at month `t`, the most recent usable training pair is `(X_t-1, y_t)`. Month `t`'s own
pair needs `y_t+1` — the thing being predicted — and so cannot exist yet. **That gap is the
whole of the look-ahead protection.** An implementation training on `(X_t, y_t+1)` looks almost
identical and is look-ahead.

Standardization uses the **training window's own** μ and σ (§7.1); the prediction point is
standardized with the training moments and is never part of them. Event and percentile labels
use expanding windows (§13.1) — defining "largest decile" over the full sample would label
March 2020 as extreme using knowledge from 2021. Rolling beta for the hedged variant uses
trailing data only.

Every one of these is asserted in `tests/test_no_lookahead.py`, which works by **rewriting the
future** and checking that nothing earlier moves.
"""
    )


def _portfolio() -> None:
    st.markdown("### Portfolio construction (§8)")
    st.markdown(
        """
| Rank | Weight |
|---|---|
| 1 | +25% |
| 2 | +25% |
| 3–7 | 0% |
| 8 | −25% |
| 9 | −25% |

100% gross exposure, 0% net dollar exposure, monthly rebalance, equal weights.
**Dollar-neutral is not beta-neutral** — see the Risk Decomposition page.
"""
    )

    st.markdown("### Cost model (§9) — all three legs")
    st.markdown(
        """
- **Trading**: `c × Σ|w_i,t − w_i,t−1|`, locked at **c = 5bp**. The app can test 0/5/10/20bp
  and the Backtest page shows the sweep.
- **Short borrow**: `(b/12) × Σ max(0, −w_i,t)`, locked at **b = 40bp/year** on the 50% short
  leg. Sector SPDRs are liquid and generally easy to borrow.
- **Collateral interest**: fetched, recorded, and **deliberately excluded** from the return
  series.

#### The double-subtraction trap, stated explicitly

A dollar-neutral book posts collateral earning roughly the risk-free rate — over 2016–2025
that ranged from ~0% to ~5.4%, a large time-varying contribution with **nothing to do with
model skill**. The strategy return is therefore reported as an **excess** return, and when
computing the Sharpe ratio the risk-free rate is **not subtracted again**. The series is
already an excess return; double-subtracting is a common error.

**And that rule is wrong for a funded book.** §12's `long-only-2` and §14's equal-weight
long-only baseline hold 100% long with no offsetting short, so their returns are *total*
returns and no collateral is posted — for those the risk-free rate **is** subtracted before
the Sharpe. Applying the dollar-neutral rule to them over a window spanning 0%–5.4% rates
would hand them roughly 5%/yr for free. Every return series carries a `return_basis` column
recording which treatment it received: `excess_dollar_neutral` or `total_funded`.
"""
    )


def _validation() -> None:
    st.markdown("### Validation structure (§15)")
    st.markdown(
        """
| Period | Years | Use |
|---|---|---|
| Development | 1999–2010 | Explore data, verify transformations, debug pipeline, build the Sensitivity Model |
| Validation | 2011–2015 | Select among the 12 configurations (§7.4) |
| **Locked test** | **2016–2025** | Run **once**, with the selected specification |

**Development is training data for the Forecast Model, not a held-out period.** §7.3 refits on
a *trailing* window, so every validation-month prediction comes from a model trained on months
reaching back into development. Development is simply never used for *selection*. The only
window genuinely held out is 2016–2025, and only until Phase 5.

**Rules that were followed, and are checkable:**

- The locked test period was touched once for evaluation. Every look at it — including the ones
  that were not the headline backtest — is in `RUN_LOG.md` with date and commit hash. A
  disclosed second look is fine; a silent one is not.
- 2026 partial-year data appears **only** on the Current Market page, never in reported
  performance.
- **No threshold was ever set to what the data needed to pass it** (§2.4). Where a check was
  going to fail, the window was widened or the failure reported. The §7.2 ridge grid binds at
  its ceiling in 53% of fits and **was not widened**, because widening it after seeing which
  way it binds is exactly that problem; it is recorded as an open question instead.
"""
    )
    st.markdown("##### §12.1's permutation null, pre-registered")
    st.caption(
        "500 draws, seeds 0–499, fixed **before** the test was run so the count could not be "
        "extended until the answer improved. Reported on the Backtest page, above the Sharpe "
        "ratio rather than below it."
    )


def _limitations() -> None:
    st.markdown("### Known limitations (§17)")
    st.caption("§17's instruction: *document these, don't hide them.* Nothing here is an appendix.")

    st.markdown("#### §17.1 — GICS structural breaks inside the test window")
    ui.dataframe(
        data.gics_breaks().assign(date=lambda d: d.date.dt.strftime("%Y-%m-%d")).rename(
            columns={"ticker": "ETF", "date": "Date", "change": "Change", "consequence": "Consequence"}
        )
    )
    st.markdown(
        "Rolling 60-month windows absorb these only slowly — a 2016 break contaminates training "
        "windows through 2021. **Two sectors were structurally redefined inside the evaluated "
        "window and the panel treats each ticker as one continuous series across both breaks.**"
    )

    st.markdown("#### §17.2 — The credit feature measures less than intended")
    st.markdown(
        """
The credit feature is the **Baa − Aaa default spread**: a quality differential within
investment grade, not a broad risk-appetite gauge. The high-yield OAS originally specified is
unavailable for this period because FRED serves only a rolling ~3-year window for ICE BofA
series.

- Conclusions about "credit" are conclusions about investment-grade quality differentials.
- Over the 36 months where both are observable, the two agree on the market-level effect and on
  defensive-sector direction, but on only **6 of 10** sector signs. The project **cannot**
  demonstrate that its credit conclusions would survive a high-yield measure.
- Baa − Aaa has roughly one-fifth the monthly volatility of the HY OAS (5.2bp vs 27.7bp), so it
  is a less sensitive instrument for detecting stress.
- **It is not orthogonal to the rate features.** Monthly changes correlate **−0.230** with Δ10Y
  and **−0.337** with the oil return. A contribution chart splitting a month's move into
  "rates" and "credit" is splitting correlated quantities.
"""
    )
    ui.dataframe(data.credit_robustness())

    st.markdown("#### §17.3 — Sensitivities are regime-dependent")
    st.markdown(
        """
Across 144 rolling 60-month windows on 1999–2015, **only 4 of 36 sector × feature coefficient
paths hold a single sign throughout**: XLE on oil, XLU on ΔSlope, XLP on Δ2Y, XLV on Δ2Y. The
other 32 change sign at some point.

XLK's Δ2Y coefficient is the documented case: **+2.11% per 50bp (t = +2.63)** over 1999–2010,
significantly the *opposite* of the expected sign, against **−1.22% (t = −2.10)** over
2016–2025. The development period contains the dot-com collapse and the financial crisis, in
both of which the Fed cut aggressively while technology fell hard. The textbook duration sign
appears only in the later regime — which is also when XLK's constituents change (§17.1), two
candidate explanations this project cannot separate.

Three of the four survivors are the relationships §6.1 chose to gate on, or their nearest
corroborator. **The gate design was fixed before those paths were computed**, so their
agreement is independent support for it.
"""
    )

    st.markdown("#### §17.6 — The pooled variant carries no macro information")
    st.markdown(
        "Four of the twelve §7.4 configurations are pooled, and on this feature set a pooled "
        "model **cannot rank sectors on macro at all**. The argument is structural: the four "
        "macro features are sector-invariant, a pooled model estimates one shared coefficient "
        "each, and a constant added to all nine predictions cannot reorder them. Cross-sectional "
        "demeaning does not create this and does not fix it — it makes it legible by sending the "
        "macro columns to exactly zero. The repair would be sector-interacted coefficients under "
        "a shared ridge penalty, which is a different model and a change to a locked grid, so it "
        "was **not** made."
    )

    st.markdown("#### §17.4 — Other limitations")
    st.markdown(
        """
- **Small sample.** ~120 test months is low power. The standard error on an annualized Sharpe
  here is ≈0.32, which is why every number carries an interval and none supports a directional
  claim.
- **Regime dependence.** The test period is one long bull market plus one violent crash plus one
  hiking cycle.
- **Single-country, single-asset-class.** No international or cross-asset evidence.
- **Linear specification.** Relationships may be non-linear or state-dependent; not tested.
- **No transaction slippage modeling** beyond a flat spread assumption.
- **Survivorship-free but not point-in-time.** Sector definitions are current-vintage;
  historical GICS classifications are not reconstructed.
- **Borrow availability assumed.** Modeled at a flat rate, never constrained.
- **The event study runs 72 uncorrected cells.** At a 5% level roughly 4 would exclude zero by
  chance; 21 do. No individual cell is quoted as a discovery. Two categories contain only 5 and
  4 events — their intervals are reported because a bare point estimate is worse, but 4
  observations bound nothing.
- **The factor alignment is approximate.** French's calendar months against last-SPY-trading-day
  anchors; a residual mismatch of at most one session, not corrected.
"""
    )

    st.markdown("#### The measured result, in one paragraph")
    st.error(
        "**The strategy lost money out of sample, and the loss is not distinguishable from zero "
        "either.** Net −1.15%/yr, Sharpe −0.128 (95% CI −0.737 to +0.557) over 120 months. The "
        "interval is wide around a negative point estimate, so the honest statement is *no "
        "detectable edge*, not *a detectable disadvantage*. The gross result was already "
        "negative, so this is not a cost story — reporting it as \"costs ate the edge\" would be "
        "more flattering than the data supports. Alpha is negative at every rung and significant "
        "at none. §23 lists this among the fully credible outcomes: markets are competitive, and "
        "a simple monthly model built from public data should not be expected to produce large "
        "risk-adjusted returns.",
        icon="📌",
    )


def _run_log() -> None:
    st.markdown("### `RUN_LOG.md`, in full")
    st.caption(
        "Every evaluation that touched the locked test window, including repeat looks and "
        "including evaluations that were not the headline backtest. Shipped verbatim rather "
        "than summarized — a disclosure a reader has to take on trust is weaker than one they "
        "can read."
    )
    st.markdown(data.run_log())


def _glossary() -> None:
    st.markdown("### Glossary (§1)")
    st.caption("Anyone reading the code, the README, or this application should be able to follow these.")
    ui.dataframe(pd.DataFrame(GLOSSARY, columns=["Term", "Plain meaning"]))
