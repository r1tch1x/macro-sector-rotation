# Design Document v2: Macro Sector Sensitivity & Rotation Research Platform

**Status:** Ready for implementation
**Audience:** This document is written to be executed by an AI coding agent, and to be readable by someone with no finance background. Every technical section is preceded by a plain-English explanation of what it means and why it exists.

---

## 0. Read this first: what the project is, in plain English

Every month, the financial markets produce a few observable numbers:

- How much it costs the U.S. government to borrow for 2 years (the **2-year Treasury yield**).
- How much it costs to borrow for 10 years (the **10-year Treasury yield**). The gap between these two is the **yield curve**, and its shape tells you something about what investors expect the economy to do.
- How much extra interest riskier companies have to pay compared to the government (the **credit spread**). When this widens, investors are nervous.
- The price of **oil**.

Meanwhile, the U.S. stock market can be sliced into sectors — technology companies, banks, energy companies, utilities, and so on. These sectors do not all react the same way to the numbers above. Banks care a lot about interest rates. Energy companies care a lot about oil. Utilities behave like bonds and tend to suffer when rates rise.

This project builds a tool that does two distinct things:

**Thing 1 — Measure sensitivity (the "what if" tool).**
Estimate, from ~25 years of history, how much each sector moves when rates, credit, or oil move. Then let a user type in a hypothetical shock ("what if the 2-year yield jumps 50 basis points?") and see the estimated effect on each sector. This is a *scenario analysis* tool. It describes relationships that exist in the same month.

**Thing 2 — Attempt prediction (the "can we profit" test).**
Ask a harder question: do this month's macro moves tell us anything about *next* month's sector performance? Build a model that only ever sees past data, have it rank sectors each month, buy the top-ranked and short the bottom-ranked, and measure honestly whether that made money after costs.

These two things are **different questions with different answers**, and the single most important design decision in this document is that they are built as two separate models and never confused with each other. Thing 1 will produce strong, sensible, reliable results. Thing 2 will probably produce a weak or null result. Both outcomes are useful; presenting one as the other is the main way this project could fail.

**What the project is not:** it is not a trading system, and it does not claim macro variables predict stock returns. It is a research platform that measures relationships, tests a hypothesis honestly, and reports what it finds including confidence intervals.

---

## 1. Vocabulary for non-finance readers

Anyone reading the code, the README, or the app should be able to follow these terms. Define them in the Methodology page and the README glossary.

| Term | Plain meaning |
|---|---|
| **Basis point (bp)** | One hundredth of a percent. 50bp = 0.50%. Used for interest rates because the moves are small. |
| **Yield** | The annual interest rate an investor earns for lending money. Government bond yields are the baseline "price of money." |
| **Yield curve / slope** | 10-year yield minus 2-year yield. *Steepening* (slope rises) usually signals expected growth; *flattening or inverting* often precedes slowdowns. |
| **Credit spread** | Extra yield that risky corporate borrowers pay above safe government borrowing. Widening = fear; tightening = confidence. |
| **ETF** | A fund that trades like a single stock but holds a basket. We use one ETF per sector as that sector's price. |
| **Return** | Percentage change in value over a period, including dividends. |
| **Relative return (excess return)** | A sector's return *minus* the market's return. If tech returns +3% and the market returns +2%, tech's relative return is +1%. This is what we predict. |
| **Long / short** | Long = you own it and profit if it rises. Short = you borrowed and sold it, and profit if it falls. |
| **Dollar-neutral** | Equal dollars long and short, so the total position size nets to zero. |
| **Beta** | How much a position moves when the overall market moves. Beta 1.0 = moves with the market; beta 0.5 = moves half as much. |
| **Alpha** | Return that remains after removing everything explained by market exposure. The part attributable to skill. |
| **Sharpe ratio** | Return per unit of risk. Roughly: annual return divided by annual volatility. Higher is better; above 1.0 is good; below 0.5 is weak. |
| **Drawdown** | Peak-to-trough loss. "Maximum drawdown of 15%" means at the worst point you were down 15% from your high. |
| **Backtest** | Replaying a strategy on historical data to see how it would have performed. |
| **Look-ahead bias** | The cardinal sin: accidentally using information that would not have been available at the time. Makes results look great and be worthless. |
| **Walk-forward** | A backtest that trains only on the past at every step, specifically to avoid look-ahead bias. |
| **Regression** | A statistical method that fits a line through data to estimate "when X changes by 1, Y changes by this much." |
| **Coefficient** | The "this much" from the sentence above. |
| **Ridge regression** | Regression with a penalty that keeps estimated coefficients from becoming extreme. Useful when data is noisy. |
| **Out-of-sample** | Tested on data the model was never trained on. The only results that count. |

---

## 2. Changes from v1, and why

| # | Change | Reason |
|---|---|---|
| 1 | **Split into two models**: contemporaneous *Sensitivity Model* and lagged *Forecast Model* | v1's Scenario Lab used lagged predictive coefficients to answer "what happens if rates move now?" — a question those coefficients do not answer. The predictive coefficients are near-zero and unstable; the contemporaneous ones are strong and meaningful. Serving one in place of the other presents noise as insight. |
| 2 | **Added beta/alpha decomposition** (§12) | Dollar-neutral is not beta-neutral. Without this, a positive Sharpe cannot be distinguished from a disguised long-tech position. |
| 3 | **Universe expanded to 9 sectors**, 5-sector view retained as a display option | 5 assets gives almost no cross-sectional power; rank correlation on 5 items is nearly meaningless. 9 sectors costs 4 extra tickers and roughly doubles breadth. |
| 4 | **Replaced `BAA10Y` with option-adjusted spreads** (`BAMLH0A0HYM2`, `BAMLC0A0CM`) | `BAA10Y` is defined as a Baa yield *minus the 10-year Treasury yield*, which is already inside the other features. Treasury moves would be misattributed to "credit" in the attribution chart — undermining the interpretability centerpiece. |
| 5 | **Hyperparameter grid cut from 480 to 12**; Ridge penalty selected inside each training window | Selecting the best of 480 configurations on 60 validation months is overfitting with extra steps. |
| 6 | **All headline numbers require confidence intervals** | With ~115 test months, the standard error on an annualized Sharpe is ≈0.32. A reported Sharpe without an interval is not a result. |
| 7 | **Full cost model**: added short borrow cost and collateral interest | A dollar-neutral long-short pays to borrow shares and earns interest on collateral. Omitting both distorts a decade spanning 0%–5.4% rates. |
| 8 | **Added specification-uncertainty distribution** | Rather than hiding the fragility of the config choice, display it: histogram of out-of-sample Sharpe across all configs with the locked one marked. |
| 9 | **Added pooled (panel) model as a required comparison** | Five separate time-series regressions is not the standard approach to a cross-sectional ranking problem. Run both and report the difference. |
| 10 | **Added named historical stress scenarios** | Taper tantrum, Q4 2018, COVID crash, 2022 hiking cycle. Makes the tool legible and provides a real out-of-sample check on the Sensitivity Model. |
| 11 | **Added Phase 0** to the build order | Build the contemporaneous model first as a pipeline sanity check. If XLE's oil coefficient isn't strongly positive, that's a data bug, not a finding. |
| 12 | **Documented GICS structural breaks** | XLF lost real estate in Sept 2016 and XLK lost Google/Meta/media in Sept 2018 — both inside the test window. |
| 13 | **Added plain-English deliverable** (§20) | A one-page summary any reader can follow. Most people will read this and never run the app. |
| 14 | Momentum defined unambiguously as a **difference**; negative-oil guard; explicit month-end alignment rule; expanding-window event percentiles; shuffled-target and random-ranking sanity tests | Each closes a specific correctness hole. |

---

## 3. Universe

### Primary universe — 9 SPDR sector ETFs

All launched December 1998, giving clean history from January 1999.

| Ticker | Sector | Why it's here |
|---|---|---|
| XLF | Financials | Most rate- and credit-sensitive sector |
| XLK | Technology | Long-duration growth; contrast to financials |
| XLE | Energy | Direct oil linkage |
| XLI | Industrials | Cyclical, capex-sensitive |
| XLU | Utilities | Bond-like defensive; strongest negative rate sensitivity |
| XLB | Materials | Commodity and global-growth sensitive |
| XLP | Consumer Staples | Defensive, low beta |
| XLV | Health Care | Defensive, idiosyncratic/regulatory drivers |
| XLY | Consumer Discretionary | Cyclical, rate-sensitive via consumer credit |

**Benchmark:** SPY. Never ranked; used only to compute relative returns.

> **Deliberately excluded:** XLRE (real estate, 2015) and XLC (communication services, 2018). Both have short histories and both were carved *out of* the sectors above, so including them creates overlapping definitions.

### Five-sector view

The original five (XLF, XLK, XLE, XLI, XLU) remain available as a UI toggle and as a reported robustness check. The **locked headline result uses all nine.** If the nine- and five-sector results diverge materially, that is itself a finding worth reporting.

---

## 4. Data sources and retrieval

### 4.1 ETF prices

- **Source:** `yfinance`, daily bars, `auto_adjust=True` so returns include dividends.
- **Range:** 1999-01-01 through the most recent complete month.
- **Snapshot discipline:** every raw pull is written to `data/raw/prices_YYYYMMDD.parquet` with the pull date in the filename and never overwritten. All downstream code reads snapshots, not the live API. This makes results reproducible and prevents silent data revisions from changing historical output.

### 4.2 Macro series (FRED)

| Variable | FRED ID | Transformation |
|---|---|---|
| 2-year Treasury yield | `DGS2` | Monthly change, basis points |
| 10-year Treasury yield | `DGS10` | Used to construct slope |
| High-yield credit spread | `BAMLH0A0HYM2` | Monthly change, basis points |
| Investment-grade credit spread | `BAMLC0A0CM` | Secondary; robustness check |
| WTI crude oil | `DCOILWTICO` | Monthly percentage return |

**On the credit spread choice.** `BAMLH0A0HYM2` is the ICE BofA US High Yield Index option-adjusted spread. It is duration-matched and measured against the full Treasury curve rather than a single point, so it is a much cleaner measure of *credit risk appetite* than `BAA10Y`, which mechanically contains the 10-year Treasury yield already present in the other features. High yield is also the more standard risk-appetite gauge. Run `BAMLC0A0CM` as a robustness check and report whether conclusions change.

**API key:** read from the `FRED_API_KEY` environment variable. Never commit it to `config.yaml` or the repo.

### 4.3 Month-end alignment — specify this exactly

This is a small rule that will silently destroy the signal if handled wrong.

```
For each calendar month M:
  1. anchor_date(M) = the last date on which SPY traded in month M
  2. ETF price      = adjusted close on anchor_date(M)
  3. Macro level    = last available observation on or BEFORE anchor_date(M),
                      searching back at most 7 calendar days
  4. If no macro observation exists in that 7-day window, the month is
     flagged INCOMPLETE and excluded, with the exclusion logged.
```

**Never** use FRED's pre-built monthly series (`DGS2` monthly frequency, etc.) — those are *period averages*, not month-end levels. A month-average yield mixes information from across the month and will not align with a month-end ETF price. This must be enforced by a test.

### 4.4 Data validation gates

`src/data_validation.py` runs before any modeling and hard-fails on:

- Any monthly ETF return with |r| > 50% (data error, not a market move)
- Any gap in the monthly index (missing calendar month)
- Any macro level that is non-finite
- **Any non-positive oil price** — WTI printed negative on 2020-04-20, and `Oil_t/Oil_{t-1} − 1` is meaningless with non-positive values. Month-end sampling should avoid it, but assert explicitly rather than assume. If a non-positive month-end value ever appears, the oil feature for that month is set to `NaN` and the month is flagged, never silently computed.
- Fewer than 250 usable monthly observations

---

## 5. Features

All features are computed from information available **on or before** the month-end anchor date.

### Feature 1 — 2-year yield change
```
Δ2Y_t = (DGS2_t − DGS2_{t−1}) × 100      [basis points]
```
*Plain English:* how much short-term interest rate expectations moved this month. This is the market's read on what the Federal Reserve will do.

### Feature 2 — Curve slope change
```
Slope_t  = DGS10_t − DGS2_t
ΔSlope_t = (Slope_t − Slope_{t−1}) × 100  [basis points]
```
*Plain English:* did the gap between long and short rates widen (steepening, positive) or narrow (flattening, negative)?

> **Why 2Y and slope instead of 2Y, 10Y, and slope:** because `10Y = 2Y + Slope` exactly. Including all three would make one feature perfectly redundant, and the regression coefficients would become unstable and uninterpretable. Using level-change plus slope-change captures the full rate move in two independent pieces.

### Feature 3 — Credit spread change
```
ΔCredit_t = (HY_OAS_t − HY_OAS_{t−1}) × 100   [basis points]
```
*Plain English:* positive means investors demanded more compensation for risk this month — a fear signal.

### Feature 4 — Oil return
```
OilRet_t = WTI_t / WTI_{t−1} − 1
```
Guarded against non-positive prices per §4.4.

### Feature 5 — Relative momentum (defined as a **difference**)

```
Mom_{i,t} = [ Π_{k=0}^{L−1} (1 + r_{i,t−k}) ] − [ Π_{k=0}^{L−1} (1 + r_SPY,t−k) ]
```
with **L = 3 months locked.**

*Plain English:* has this sector been beating or lagging the market over the last three months? Included because past relative performance often persists, and this captures information the macro variables miss.

> v1 offered both a ratio and a difference form. Use the **difference only**; delete the ratio. They are different features and having both in the spec is an ambiguity the implementer would have to guess at.

---

## 6. Two models — the central architecture

This section replaces v1 §9. Everything else depends on getting this right.

### 6.1 The Sensitivity Model (contemporaneous)

**Question it answers:** "When rates/credit/oil move, how does each sector move *in that same month*?"

```
r_relative,i,t = α_i + β_i,1·Δ2Y_t + β_i,2·ΔSlope_t
                 + β_i,3·ΔCredit_t + β_i,4·OilRet_t + ε_i,t
```

Note there is **no time lag** and **no momentum feature** — momentum is a forecasting variable and has no place in a same-month sensitivity measurement.

**Expected behavior — use these as pipeline correctness checks:**

| Sector | Expected sign | Rationale |
|---|---|---|
| XLE on oil | Strongly positive | Energy company profits track oil directly |
| XLU on Δ2Y | Negative | Utilities are bond proxies; higher rates hurt |
| XLF on ΔSlope | Positive | Banks borrow short and lend long |
| XLF on ΔCredit | Negative | Widening spreads signal loan losses |
| XLK on Δ2Y | Negative | Long-duration growth; higher discount rates hurt |

**If these signs do not appear, there is a bug in the data pipeline.** Do not proceed to the Forecast Model until they do.

**This model drives the Scenario Lab.** It is the honest answer to "what if rates move." Its R² will be respectable (plausibly 0.2–0.5 for XLE on oil) and its coefficients will be stable and economically sensible.

### 6.2 The Forecast Model (lagged)

**Question it answers:** "Does this month's macro information help rank *next* month's sector performance?"

```
r_relative,i,t+1 = α_i + β_i,1·Δ2Y_t + β_i,2·ΔSlope_t + β_i,3·ΔCredit_t
                   + β_i,4·OilRet_t + β_i,5·Mom_{i,t} + ε_i,t+1
```

**This model drives the backtest and only the backtest.** Its R² will be near zero. Its coefficients will be unstable. That is the expected and honest result, and the project reports it as such.

### 6.3 The distinction, stated for the record

Both the Methodology page and the README must contain a version of this paragraph:

> The Sensitivity Model measures relationships that exist within the same month. It tells you that utilities fall when rates rise — a real, strong, well-established relationship. The Forecast Model asks whether knowing this month's rate move helps you predict next month's *relative* sector performance. These are different claims, and the second is far harder. Markets incorporate known information quickly, so a strong contemporaneous relationship does not imply a predictive one. The scenario tool in this application uses the Sensitivity Model; the backtest uses the Forecast Model; the two are never mixed.

Being able to articulate this distinction is the most valuable thing the project demonstrates.

### 6.4 Per-sector vs. pooled estimation — run both

v1 specified separate regressions per sector. That is defensible but is not how factor models for *ranking* problems are usually built, and it spends degrees of freedom estimating nine versions of what may be one relationship.

**Required comparison:**

- **Per-sector (v1 approach):** one regression per sector, sector-specific coefficients.
- **Pooled panel:** stack all sector-months, cross-sectionally demean features and target within each month, estimate shared coefficients with sector fixed effects.

Report ranking performance for both. The pooled model has ~9× the observations per coefficient and may well win. Whichever is better, having tested both — and being able to say why — is a materially stronger position than defending one arbitrarily.

---

## 7. Estimation details

### 7.1 Standardization

Within each training window only:
```
Z_j,t = (X_j,t − μ_j,train) / σ_j,train
```
Training-window mean and standard deviation only. Never full-sample. This is enforced by a test (§14).

### 7.2 Ridge penalty selection

Do **not** grid-search λ against a separate validation period. Instead use `RidgeCV` with generalized cross-validation **inside each rolling training window**, over `alphas = np.logspace(-2, 3, 20)`.

Benefits: λ adapts as relationships change; no validation-period data is consumed; one fewer hyperparameter to defend.

> **Critical implementation note:** `sklearn`'s `Ridge(alpha=...)` penalty is **not normalized by sample size**. α=10 on a 36-month window is far stronger shrinkage than α=10 on a 120-month window. Any comparison across window lengths at fixed α is confounded with penalty strength. Using `RidgeCV` per window sidesteps this entirely — which is the main reason it is specified here. If a fixed α is ever used, scale it by `n_train`.

### 7.3 Rolling window

**Locked default: 60 months.** At each month-end:
1. Take the trailing 60 monthly observations.
2. Standardize features using that window only.
3. Fit one model per sector (and the pooled model).
4. Predict next-month relative return for each sector.
5. Advance one month; refit from scratch.

Five years spans multiple regimes while remaining adaptive to changing relationships.

### 7.4 Hyperparameter grid — reduced to 12

Fixed a priori on economic grounds, **not tuned**:
- Momentum lookback: **3 months** (standard in the literature; tuning it on 60 observations is noise-fitting)
- Portfolio breadth: **top-2 / bottom-2** with 9 sectors
- Ridge penalty: selected in-window by `RidgeCV`

Tuned on the validation period, **12 combinations total**:
- Training window: {36, 60, 120, expanding} — 4 options
- Model: {OLS, Ridge, Pooled Ridge} — 3 options

The full 480-configuration space from v1 remains explorable in the Scenario Lab, but is used only for the specification-uncertainty analysis (§11), never for selection.

---

## 8. Ranking and portfolio

At each month-end the Forecast Model produces nine predicted relative returns. Rank highest to lowest.

**Locked portfolio:**

| Rank | Weight |
|---|---|
| 1 | +25% |
| 2 | +25% |
| 3–7 | 0% |
| 8 | −25% |
| 9 | −25% |

100% gross exposure, 0% net dollar exposure, monthly rebalance, equal weights.

```
r_gross,t+1 = 0.25·(r_1 + r_2 − r_8 − r_9)
r_net,t+1   = r_gross,t+1 − TotalCost_t+1
```

**This is dollar-neutral but not beta-neutral.** See §12.

---

## 9. Cost model — full version

v1 charged only spread cost. A real dollar-neutral long-short pays three things.

### 9.1 Trading cost
```
TradingCost_t = c × Σ_i |w_i,t − w_i,t−1|
```
Locked `c = 5bp`. App can test 0/5/10/20bp.

### 9.2 Short borrow cost
```
BorrowCost_t = (b / 12) × Σ_i max(0, −w_i,t)
```
Locked `b = 40bp/year` on the 50% short leg. Sector SPDRs are liquid and generally easy to borrow; 30–60bp is a reasonable range. Make it configurable and report sensitivity.

### 9.3 Collateral interest
A dollar-neutral book posts collateral that earns approximately the risk-free rate. Over 2016–2025 this ranged from ~0% to ~5.4% — a large, time-varying contribution **that has nothing to do with model skill.**

Fetch `DGS3MO` and record it, but:

> **Report the strategy return as an excess return, i.e. excluding collateral interest.** Then, when computing the Sharpe ratio, **do not subtract the risk-free rate again.** The series is already an excess return. Double-subtracting is a common error and an interviewer will check for it. Document this choice explicitly in the Methodology page.

### 9.4 Total
```
TotalCost_t = TradingCost_t + BorrowCost_t
```

Report trading cost, borrow cost, turnover, and total cost drag as separate annualized numbers.

---

## 10. Beta/alpha decomposition — new required section

### 10.1 Why this exists, in plain English

Suppose you time a runner and they post a great result. Before crediting their speed, you'd ask whether they ran with a tailwind.

The strategy has the same issue. Part of any return comes from picking sectors well (skill). Part may come from accidentally holding net market exposure during a decade when the market rose a lot (tailwind). Decomposition separates them.

The specific risk here is concrete. XLK's market beta is roughly 1.2; XLU's is roughly 0.5. A model that ranks tech high and utilities low — a very likely outcome for 2016–2025 — holds:

```
long  XLK:  +0.25 × 1.2 = +0.30
short XLU:  −0.25 × 0.5 = −0.125
net beta from this pair:  +0.175
```

Zero net dollars, meaningfully positive net market exposure. With SPY compounding around 13%/yr over the test window, that residual beta alone generates a positive Sharpe ratio that has nothing to do with macro variables.

**Without this decomposition, the headline Sharpe ratio is uninterpretable.**

### 10.2 Single-factor decomposition

Regress monthly net strategy returns on the market:
```
r_strategy,t = α + β·r_SPY,t + ε_t
```

Report:

| Quantity | What it means |
|---|---|
| **β** | Realized market exposure. Near 0 = genuinely market-neutral. |
| **α (monthly)** | Average return after removing market exposure. |
| **α (annualized)** | `α_monthly × 12` |
| **t-statistic on α** | Uses Newey-West standard errors (`maxlags=6`) to handle autocorrelation. **This is the number that determines whether there is a result.** |
| **R²** | How much of strategy variation the market explains. |

**Interpretation rules — state these in the README:**
- |t(α)| > 2 → alpha is statistically distinguishable from zero
- |t(α)| < 2 → the correct statement is *"alpha is statistically indistinguishable from zero"*, which is a legitimate finding, not a failure
- |β| > 0.2 → the strategy is not market-neutral in practice; say so plainly and report the beta-hedged variant below

### 10.3 Multi-factor decomposition

Because momentum is one of the five features, the strategy likely carries a momentum tilt. Test whether the macro variables add anything beyond it.

```
r_strategy,t = α + β_mkt·MKT_t + β_mom·MOM_t + β_smb·SMB_t + β_hml·HML_t + ε_t
```

Use Fama-French factors plus momentum (Ken French data library; if unavailable offline, construct a sector-momentum proxy from the ETF panel and document the substitution).

The key comparison:

| Alpha measured against | What survival means |
|---|---|
| Market only | Not just market exposure |
| Market + momentum | **Macro variables add value beyond the momentum signal already in the model** |
| Market + momentum + size + value | Not a disguised style tilt |

If alpha vanishes once momentum is included, the honest conclusion is that the macro features contribute nothing beyond momentum. Report that.

### 10.4 Rolling beta

Sector betas are not constant — tech's beta in 2005 differs from 2021. Compute rolling 36-month beta of the strategy and plot it on the Diagnostics page. A beta that drifts upward over the test period indicates increasing hidden market exposure.

### 10.5 Beta-hedged variant

Construct and report a variant that shorts SPY in the amount of the trailing-36-month estimated beta:
```
r_hedged,t+1 = r_strategy,t+1 − β̂_trailing,t · r_SPY,t+1
```
Beta is estimated on trailing data only (no look-ahead). If the hedged Sharpe collapses toward zero while the unhedged Sharpe looked healthy, the unhedged result was market exposure. This single comparison is one of the most informative outputs in the project.

---

## 11. Evaluation, statistical power, and confidence intervals

### 11.1 The power problem, stated up front

The locked test period 2016–2025 contains roughly **115 monthly observations.** This is a small sample and every headline number must be reported with that in mind.

| Metric | Approximate standard error | Consequence |
|---|---|---|
| Annualized Sharpe | `√((1 + SR²/2)/T) × √12` ≈ **0.32** | A measured Sharpe of 0.50 has a 95% CI of roughly [−0.11, 1.11] |
| Hit rate | `√(0.25/115)` ≈ **4.7pp** | 56% is indistinguishable from a coin flip |
| Monthly mean return | depends on vol | Typically needs ~40+bp/month to reach significance |

**Every reported number must carry an interval.** "Sharpe 0.52 (95% CI −0.11 to 1.15)" is a stronger statement than "Sharpe 0.52", because it demonstrates you know what the number is worth.

### 11.2 Confidence interval method

Use **stationary bootstrap** (Politis-Romano, expected block length 6 months) with 10,000 replications for all headline metrics. Block resampling preserves autocorrelation in monthly returns, which a naive i.i.d. bootstrap would destroy.

Implement in `src/metrics.py` as:
```python
def bootstrap_ci(returns, stat_fn, n_boot=10_000, block_len=6, alpha=0.05):
    """Return (point_estimate, lower, upper) via stationary bootstrap."""
```

### 11.3 Metrics to report

**Primary:** annualized alpha vs. market + momentum, with t-statistic and CI.

**Supporting:**
- Top-2 vs bottom-2 monthly spread, mean and CI
- Hit rate with CI
- Annualized return, volatility, Sharpe — all with CI
- Maximum drawdown, worst month
- Realized beta and rolling beta
- Spearman rank correlation between predicted and realized rankings
- Average monthly turnover
- Cost drag decomposed into trading vs. borrow
- Performance by sector and by volatility regime (VIX terciles)

### 11.4 The March 2020 problem

A handful of extreme months will dominate every statistic. Required:
- Report all headline metrics **with and without calendar year 2020**
- Annotate the five largest contributing months directly on the equity curve
- Report median monthly return alongside the mean

If the entire result comes from two months in 2020, that is the finding.

### 11.5 Feature ablation

Rerun the full backtest removing each feature in turn (rates, slope, credit, oil, momentum). Report the change in alpha and Sharpe **with confidence intervals** — ablation differences on 115 months are themselves noisy, and reporting them as point estimates overstates precision.

---

## 12. Specification uncertainty — turn the weakness into a feature

Rather than presenting one configuration as though it were the obvious choice, quantify the fragility.

Run the full 480-configuration space (window × model × λ × momentum lookback × breadth) across the test period and produce:

1. **A histogram of out-of-sample Sharpe across all configurations**, with the locked configuration marked with a vertical line.
2. **The fraction of configurations with positive alpha.**
3. **The interquartile range of Sharpe across configurations.**

**Interpretation to state plainly in the README:**

> If the locked configuration sits in the middle of the distribution and the distribution straddles zero, the correct conclusion is that this strategy's performance is not robust to specification choices. That is a real result about the strength of the signal, and it is more informative than any single Sharpe ratio.

This exhibit demonstrates awareness of researcher degrees of freedom — a level of self-critique that most projects lack entirely.

---

## 13. Historical analysis and stress scenarios

### 13.1 Event study

For each event category, report mean and median next-month relative return by sector, share positive, observation count, and bootstrap CI:

- Largest decile of 2-year yield increases / decreases
- Largest decile of curve steepening / flattening
- Largest decile of credit widening / tightening
- Largest decile of oil moves up / down

> **Percentile definition must use an expanding window.** Defining "largest decile" over the full sample uses future information to label past months. Either use expanding-window percentiles, or clearly label the analysis as descriptive-only and exclude it from any predictive claim. State which choice was made.

### 13.2 Named historical stress scenarios

Preload the actual factor moves from these episodes as one-click Scenario Lab presets:

| Scenario | Period | Approximate character |
|---|---|---|
| Taper Tantrum | May–Jun 2013 | Sharp rate rise, curve steepening |
| Q4 2018 Selloff | Oct–Dec 2018 | Credit widening, equity drawdown |
| COVID Crash | Mar 2020 | Extreme credit widening, oil collapse, rate collapse |
| 2022 Hiking Cycle | Jan–Oct 2022 | Large rate rise, aggressive flattening |
| 2023 Banking Stress | Mar 2023 | Rate collapse, credit widening, sector-specific |

For each, display **predicted sector rotation vs. what actually happened.** This is a genuine out-of-sample check on the Sensitivity Model, and it makes the tool immediately legible to anyone from a markets background.

---

## 14. Baselines

The main model must be compared against all of these:

| Baseline | Why |
|---|---|
| **Momentum-only** | Rank by trailing 3-month relative return alone. The hardest to beat. |
| **Macro-only** | Four macro features, no momentum. Isolates macro contribution. |
| **OLS** | Same features, no regularization. |
| **Historical average** | Predict each sector's training-window mean relative return. |
| **Random ranking** | Shuffle rankings each month, 1,000 seeds. Establishes the null distribution. |
| **Equal-weight long-only** | The trivial alternative any investor actually has. |

Report every baseline in one table with CIs. **The main model is not successful merely for being positive — it must beat momentum-only by a margin exceeding the noise.**

---

## 15. Validation structure

| Period | Years | Use |
|---|---|---|
| **Development** | 1999–2010 | Explore data, verify transformations, debug pipeline, build Sensitivity Model |
| **Validation** | 2011–2015 | Select among the 12 configurations (§7.4) |
| **Locked test** | 2016–2025 | Run **once**, with the selected specification |

Rules:
- The locked test period is touched exactly once. If the pipeline changes after that run, the run is invalid and must be documented as a second look.
- 2026 partial-year data appears only on the Current Market page, never in reported performance.
- Record a `RUN_LOG.md` entry every time the test period is evaluated, with date and git commit hash. Honest disclosure of multiple looks is far better than a silent one.

---

## 16. Correctness: look-ahead protections and sanity tests

### 16.1 Look-ahead tests (`tests/test_no_lookahead.py`)

1. **Future-perturbation test (most important).** Modify prices after date T; assert every prediction and portfolio weight before T is bit-identical.
2. Feature standardization uses training-window statistics only.
3. Training window strictly precedes the predicted month.
4. Portfolio weights determined before realized returns are observed.
5. Transaction costs charged whenever weights change.
6. Missing month-end observations handled per §4.3 and logged.
7. Momentum at month `t` uses returns through `t` only.
8. Rolling beta for the hedged variant uses trailing data only.

### 16.2 Sanity tests (`tests/test_sanity.py`) — new

These catch entire categories of bugs that look-ahead tests miss:

1. **Shuffled-target test.** Randomly permute training targets. Out-of-sample performance must collapse to zero. If it doesn't, information is leaking through a path you haven't found.
2. **Random-ranking test.** Replace model rankings with random ones. Mean return must be ≈0 and cost drag must still be charged. If random rankings make money, the backtest engine has a bug.
3. **Zero-signal test.** Set all features to zero. Predictions must equal the intercept and rankings must be arbitrary but stable.
4. **Cost monotonicity.** Net return must be strictly decreasing in the cost parameter.
5. **Weight identity.** Long weights sum to +0.5, short to −0.5, absolute weights to 1.0, in every month.

### 16.3 Sensitivity Model sign checks (`tests/test_expected_signs.py`)

Assert the §6.1 expected signs on the full-sample contemporaneous regression. These are strong, well-established relationships; if they fail, the data pipeline is broken. Treat as a hard gate before any forecasting work.

---

## 17. Known limitations — document these, don't hide them

These belong in the Methodology page, the README, and the one-page summary.

### 17.1 GICS structural breaks inside the test window

- **September 2016:** real estate was removed from XLF into the new XLRE. Pre-2016 XLF contains REITs, which are highly rate-sensitive. The fitted rate sensitivity for financials is estimated partly on a different underlying asset than the one traded.
- **September 2018:** Alphabet, Meta, and the media names left XLK for the new XLC. Post-2018 XLK is materially more concentrated in software and semiconductors.

Rolling 60-month windows absorb these only slowly — a 2016 break contaminates training windows through 2021. **Required:** annotate both dates as vertical lines on every rolling-coefficient chart, and discuss in limitations.

### 17.2 Other limitations to state

- **Small sample.** ~115 test months is low power; see §11.1.
- **Regime dependence.** The test period is dominated by one long bull market plus one violent crash.
- **Single-country, single-asset-class.** No international or cross-asset evidence.
- **Linear specification.** Relationships may be non-linear or state-dependent; not tested.
- **No transaction slippage modeling** beyond a flat spread assumption.
- **Survivorship-free but not point-in-time.** Sector definitions are current-vintage; historical GICS classifications are not reconstructed.
- **Borrow availability assumed.** Modeled at a flat rate; short availability is assumed and never constrained.

---

## 18. Application architecture

### 18.1 Separation of concerns — enforce this

> The model must run independently of the interface. The browser calls the model; it never contains model logic.

Practically:
- All backtests, coefficient histories, and event studies are **precomputed** by `scripts/run_research.py` and written to `outputs/`.
- Streamlit **loads** those artifacts; it never re-runs a 300-month backtest on a slider drag.
- Scenario Lab performs a **single forward pass** through stored coefficients — fast enough for real-time interaction.
- Wrap all loaders in `@st.cache_data`; wrap model objects in `@st.cache_resource`.

### 18.2 Pages

**Page 1 — Current Market View.** Latest macro observations and sector momentum, Forecast Model predictions, ranking, long/short selection, top positive and negative drivers per sector. Clearly labeled as out-of-sample and not investment advice.

**Page 2 — Scenario Lab.** Sliders for Δ2Y, Δ10Y (slope computed automatically and displayed), ΔCredit, oil return; momentum controls (current / zero / custom). Named stress presets from §13.2. **Uses the Sensitivity Model**, with a persistent banner stating so and linking to the explanation in §6.3. Shows updated sensitivities, ranking, feature-contribution charts, and difference from baseline.

**Page 3 — Backtest.** Cumulative return, monthly returns, drawdown, long/short selections over time, turnover, cost drag decomposition, comparison against all baselines from §14, with-and-without-2020 toggle, five largest contributing months annotated.

**Page 4 — Model Diagnostics.** OLS vs Ridge vs Pooled; coefficient heatmap; rolling coefficients with GICS break lines annotated; rolling beta; prediction errors; hit rate; ablation results with CIs; **specification-uncertainty histogram (§12)**.

**Page 5 — Risk Decomposition.** *(New.)* Beta/alpha regression tables, single- and multi-factor; t-statistics; rolling beta; hedged vs unhedged equity curves; plain-English interpretation of what the numbers mean.

**Page 6 — Methodology.** Data sources, feature equations, timing diagram, the two-model distinction from §6.3, portfolio construction, full cost treatment, validation structure, glossary from §1, complete limitations from §17.

### 18.3 Feature contributions

For each sector and feature:
```
Contribution_i,j,t = β̂_i,j × Z_j,t
ŷ_i,t = α̂_i + Σ_j Contribution_i,j,t
```
Display as a horizontal bar chart per sector. Label clearly whether the Sensitivity or Forecast model is being decomposed.

---

## 19. Repository structure

```text
macro-sector-rotation/
├── README.md                      # One-page summary (§20) lives at the top
├── SUMMARY.md                     # Extended plain-English writeup
├── RUN_LOG.md                     # Every locked-test evaluation, dated
├── requirements.txt
├── config.yaml                    # No secrets
├── app.py
├── data/
│   ├── raw/                       # Immutable dated snapshots
│   └── processed/
├── notebooks/
│   ├── 00_sensitivity_model.ipynb # Phase 0
│   ├── 01_data_validation.ipynb
│   ├── 02_event_studies.ipynb
│   └── 03_model_selection.ipynb
├── scripts/
│   └── run_research.py            # Precomputes everything in outputs/
├── src/
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── features.py
│   ├── sensitivity_model.py       # Contemporaneous
│   ├── forecast_model.py          # Lagged
│   ├── event_study.py
│   ├── ranking.py
│   ├── portfolio.py
│   ├── costs.py
│   ├── backtest.py
│   ├── attribution.py
│   ├── risk_decomposition.py      # Beta/alpha
│   └── metrics.py                 # Includes bootstrap_ci
├── tests/
│   ├── test_data_alignment.py
│   ├── test_features.py
│   ├── test_no_lookahead.py
│   ├── test_sanity.py
│   ├── test_expected_signs.py
│   ├── test_portfolio_weights.py
│   └── test_costs.py
└── outputs/
    ├── predictions.csv
    ├── portfolio_returns.csv
    ├── coefficient_history.csv
    ├── sensitivity_coefficients.csv
    ├── risk_decomposition.csv
    ├── specification_distribution.csv
    ├── event_studies.csv
    ├── performance_summary.csv
    └── figures/
```

---

## 20. Deliverable: the one-page plain-English summary

**This is a required deliverable, not an optional extra.** Most readers will read this and never run the application. It lives at the top of `README.md`.

Constraints: **one page**, no unexplained jargon, every number carries an interval, and the limitations are stated by the author rather than discovered by the reader.

### Template

```markdown
# Macro Sector Rotation: What I Built and What I Found

## The question
U.S. stocks can be grouped into sectors — technology, banks, energy, utilities,
and so on. These sectors don't all react the same way when interest rates move,
when lending conditions tighten, or when oil prices swing. I wanted to answer two
questions:

1. **How sensitive is each sector** to changes in interest rates, credit
   conditions, and oil prices?
2. **Is that information useful for prediction** — does knowing this month's
   moves help forecast which sectors will beat the market next month?

## What I built
An interactive research platform covering nine U.S. sector ETFs from 1999 to 2025:

- A **data pipeline** producing [N] monthly observations from market and Federal
  Reserve sources, with automated tests preventing the use of future information.
- A **sensitivity model** measuring how each sector responds to macro shocks
  within the same month.
- A **forecasting model** using rolling five-year windows to predict next-month
  performance relative to the S&P 500, retrained every month using only past data.
- A **backtest** of a strategy buying the two highest-ranked sectors and shorting
  the two lowest, rebalanced monthly, charged realistic trading and borrowing costs.
- A **web application** where a user can shock any input and see which sectors are
  affected and why.

## Question 1: How sensitive are sectors? — Clear results
The sensitivity model produced strong, economically sensible relationships:

- Energy moves [X]% for a 10% move in oil prices (R² = [X])
- Utilities fall [X]% for every 50bp rise in the 2-year Treasury yield
- Financials gain [X]% when the yield curve steepens by 25bp
- [Add the most notable additional finding]

These relationships held across the full period and correctly reproduced sector
behavior during the 2013 taper tantrum, the 2020 COVID crash, and the 2022
rate-hiking cycle.

## Question 2: Is it predictive? — [Honest answer]
Over the locked out-of-sample test period (2016–2025, [N] months):

| Result | Value | 95% confidence interval |
|---|---|---|
| Annualized return after costs | [X]% | [lower, upper] |
| Sharpe ratio | [X] | [lower, upper] |
| Alpha vs. market | [X]%/yr (t = [X]) | [lower, upper] |
| Alpha vs. market + momentum | [X]%/yr (t = [X]) | [lower, upper] |
| Correct ranking rate | [X]% | [lower, upper] |
| Maximum drawdown | [X]% | — |

**Plain interpretation:** [One or two sentences a non-specialist can follow.
Example: "After removing the portion of returns explained by market exposure and
by a simple momentum signal, there is no statistically detectable advantage. The
macro variables describe sector behavior well but do not predict it."]

## The most important check
The strategy holds equal dollars long and short, which sounds market-neutral —
but different sectors carry different market sensitivity. Buying high-sensitivity
technology and shorting low-sensitivity utilities leaves meaningful hidden market
exposure. Measuring this showed a realized market beta of [X]. After hedging that
exposure out, the Sharpe ratio moved from [X] to [X].

[State clearly what this means: either the result survived, or most of the
apparent performance was disguised market exposure.]

## What I'd flag about these results
- Only [N] months of out-of-sample data. The uncertainty ranges above are wide;
  a Sharpe ratio measured on this sample has a standard error of roughly 0.32.
- Two sectors were structurally redefined during the test window (financials lost
  real estate in 2016; technology lost several large companies in 2018).
- [X]% of tested model configurations produced positive returns, meaning the
  result [is / is not] robust to reasonable specification choices.
- The test period was dominated by one extended bull market and one severe crash.

## What this project demonstrates
- Building a leak-free walk-forward backtest, verified by an automated test
  asserting that changing future prices cannot alter any earlier prediction.
- Distinguishing between measuring a relationship and predicting with it.
- Separating skill from market exposure through factor decomposition.
- Reporting a [null / weak / positive] result with appropriate statistical
  uncertainty rather than a selectively chosen configuration.
```

### Writing rules for the summary

- Numbers only from actual measured output. Never illustrative.
- No sentence requiring finance knowledge to parse. "Sharpe ratio" is fine on first use if defined; "vol-adjusted carry" is not.
- The limitations section is written before the results are known, so it cannot be softened afterward.
- If the result is null, say so in the first sentence of that section. A clearly stated null result reads as competence; a buried one reads as evasion.

---

## 21. Build order

**Phase 0 — Sensitivity model first (new; do not skip).**
Load ETF and macro data, build features, run the full-sample contemporaneous regression, verify the expected signs in §6.1. This takes a few hours and validates the entire data pipeline before any forecasting work. If XLE's oil coefficient is not strongly positive, there is a data bug — fix it now rather than discovering it inside a null backtest result.

**Phase 1 — Data pipeline hardening.** Snapshotting, month-end alignment, validation gates, feature construction, lag tests, sanity tests.

**Phase 2 — Historical analysis.** Correlations, event studies with expanding-window percentiles, rolling contemporaneous coefficients with GICS break annotations, named stress scenarios.

**Phase 3 — Forecast model.** Rolling OLS, rolling Ridge with in-window `RidgeCV`, pooled panel variant, validation-period selection across 12 configurations, sector rankings, prediction attribution.

**Phase 4 — Backtest and risk decomposition.** Portfolio construction, full cost model, all baselines, bootstrap confidence intervals, beta/alpha decomposition, hedged variant, ablations, specification-uncertainty distribution.

**Phase 5 — Locked test run.** Run 2016–2025 once. Log it in `RUN_LOG.md`. Write the one-page summary from the actual numbers.

**Phase 6 — Application.** Build the six Streamlit pages against precomputed artifacts.

> **Do not begin with the interface.** A polished front end cannot compensate for an incorrect backtest, and building the UI first creates pressure to keep a result that should be discarded.

---

## 22. Resume claim format

Only actual measured results. Lead with methodology and honesty, not performance.

- Built a walk-forward sector-rotation research platform processing **[N] monthly observations** across nine sector ETFs and four macroeconomic series, with an automated test suite verifying that modifying future prices cannot alter any prior prediction.
- Estimated sector-level macro sensitivities via rolling regressions, quantifying energy's oil beta at **[X]** and utilities' rate sensitivity at **[X]** per 50bp.
- Produced **[N] out-of-sample monthly rankings** with **[X]% top-vs-bottom accuracy (95% CI [a, b])**.
- Measured **[X] Sharpe ratio (95% CI [a, b])** after trading and borrowing costs; decomposition showed realized market beta of **[X]**, with alpha of **[X]%/yr (t = [X])** after controlling for market and momentum factors.
- Quantified specification uncertainty across **480 model configurations**, with **[X]%** producing positive out-of-sample returns.

---

## 23. Success criteria

**The project succeeds if the research is correct, not if the strategy is profitable.**

Success requires:
1. The Sensitivity Model reproduces known economic relationships with correct signs.
2. The backtest passes every look-ahead and sanity test.
3. All results carry confidence intervals.
4. Beta/alpha decomposition distinguishes skill from market exposure.
5. The one-page summary is comprehensible to a non-finance reader.
6. Limitations are stated by the author, not discovered by the reader.

Fully credible outcomes:
- Macro variables explain sector behavior contemporaneously but do not predict it.
- Momentum dominates; macro features add nothing beyond it.
- Apparent performance is largely market beta and disappears when hedged.
- Transaction and borrow costs eliminate a small raw advantage.
- Results are not robust across specifications.

> A well-supported null result, honestly reported with confidence intervals, is more credible and more impressive than an implausibly profitable strategy. Markets are competitive; a simple monthly model built from public data should not be expected to produce large risk-adjusted returns, and a project claiming otherwise invites the question of what went wrong in the backtest.

---

## 24. One-minute verbal explanation

> I built a research platform studying how U.S. equity sectors respond to macro conditions — short-term interest rates, the shape of the yield curve, corporate credit spreads, and oil prices.
>
> It has two parts, and keeping them separate is the core design decision. The first measures contemporaneous sensitivity: how much each sector moves when rates or oil move in the same month. Those relationships are strong and economically sensible — energy loads on oil, utilities load negatively on rates, financials load on the curve. That model drives an interactive scenario tool where you can shock any input and see the estimated sector impact, including presets for the taper tantrum, the COVID crash, and the 2022 hiking cycle.
>
> The second part asks a much harder question: does that information predict *next* month's relative performance? I built rolling five-year regressions, ranked sectors monthly, went long the top two and short the bottom two, and backtested it out-of-sample from 2016 with trading and borrowing costs.
>
> The result was [X]. What I think matters more than the number is the verification around it. The strategy is dollar-neutral but not beta-neutral — long tech and short utilities carries real market exposure — so I decomposed returns into beta and alpha and reported alpha against market and momentum factors. I reported everything with bootstrap confidence intervals, because 115 months gives a standard error on Sharpe of about 0.32. And I ran all 480 model configurations to show how much the result depends on specification choices rather than presenting a single tuned number.
>
> The honest summary is that macro variables describe sector behavior well and predict it [weakly / not at all], which is roughly what efficient-markets reasoning would lead you to expect.
