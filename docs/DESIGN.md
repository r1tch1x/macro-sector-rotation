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

## 2.1 Changes in v2.1, and why

Amendments made before implementation began, after a full read-through surfaced four unresolved
decisions and several internal inconsistencies. Every change below is also applied inline in the
section it affects — this table is the record, not the specification.

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §6.1, §18.2, §20 | Sensitivity target is **relative** return (headline). Absolute coefficients are *derived*, not re-estimated, via the exact identity `β_absolute,i = β_relative,i + β_SPY` — one extra regression total (SPY on the same X, same sample), because OLS is linear in the dependent variable. Relative, absolute, and the SPY component are stored separately. | §6.1's equation specified relative; §20's prose ("utilities fall X% per 50bp") reads absolute. Both are wanted, they are different numbers, and the identity makes the decomposition free and exact: it lets the app say how much of a sector's response is just the market moving. |
| 2 | §6.1, §16.3 | Sign checks **tiered**. HARD gate (blocks Phase 1, HC3 SEs): XLE-on-oil positive with \|t\| > 5; XLU-on-Δ2Y negative with \|t\| > 3. SOFT checks (computed, logged, reported, never asserted): XLF-on-ΔSlope, XLF-on-ΔCredit, XLK-on-Δ2Y. | "Strongly positive" was never quantified, so the §16.3 gate was not testable as written. The bank/curve relationship is noisy at monthly frequency and banks load more on rate *level* than on slope, so blocking on XLF-on-ΔSlope risks days spent debugging a correct pipeline. A wrong soft sign is a limitations-section finding, not a bug. |
| 3 | §16.3, §21 | **§16.3's "full-sample" was an error.** Phase 0 estimates on the **development period 1999–2010 only**. | A full-sample contemporaneous fit touches 2016–2025, which §15 reserves for a single look. Phase 0 is a pipeline check and does not need the test window to perform it. |
| 4 | §12, §7.4, §22, §24 | **480 → 192 configurations**, enumerated explicitly: 4 windows {36, 60, 120, expanding} × 3 models {OLS, Ridge, Pooled Ridge} × 4 momentum lookbacks {1, 3, 6, 12} × 4 breadths {1/1, 2/2, 3/3, long-only-2} = 192, λ always selected in-window. This grid is for specification uncertainty (§12) **only**; the selection grid in §7.4 remains 4 × 3 = 12. | 480 was a v1 figure that did not survive v2: moving λ to in-window `RidgeCV` and fixing momentum and breadth deleted three of its axes. It also did not factor into any stated set of axes. §2 item 5 retains "480" as an accurate record of what v1 contained. |
| 5 | §4.4 | Gap rule disambiguated: a gap in the **price** index is a hard failure; a **macro-incomplete** month (§4.3 step 4) keeps its row with `NaN` features, is logged, and is dropped at estimation. The ≥250-observation gate applies to the **full built panel**, not to any estimation subset. | As written, §4.4's "any gap in the monthly index" hard-fail was triggered by §4.3's own exclusion rule — the two could not both be satisfied. The ≥250 clarification matters because Phase 0 estimates on ~143 dev-period months. |
| 6 | §11.2 | `bootstrap_ci` accepts 1-D **or** 2-D input, resampling rows jointly. | The specified signature takes a single return series, but Phase 4's alpha t-statistic requires strategy and factor returns resampled together. Fixing the signature now avoids a rewrite. |
| 7 | §4.1 | `config.yaml: snapshot_date` pins which snapshot downstream code reads (`null` = newest). | §4.1 mandated reading snapshots but never said *which*, leaving reproducibility to chance. |
| 8 | §4.1 | `data/raw/MANIFEST.csv` is tracked in git: filename, SHA256, row count, date range, pull timestamp. git-lfs explicitly rejected. | `data/raw/` is gitignored, so "immutable snapshots" alone guarantees nothing across machines or time. A tracked hash manifest makes a historical run auditable at negligible cost; git-lfs is overkill for a solo project. |
| 9 | §6.1, §7.2 | Sensitivity coefficients stored in **raw units** as primary (per-bp, per-unit-oil-return), standardized alongside. Robust standard errors: **HC3 primary** (the gate uses HC3), Newey-West(6) reported beside it. | The Scenario Lab takes bp inputs and §20 quotes per-50bp effects, so raw units avoid an unstandardization step in two places. §10.2 specified Newey-West only for strategy alpha, silently leaving the sensitivity regressions on plain OLS standard errors despite certain heteroskedasticity across 1999–2025 regimes. |
| 10 | §11.2, §21 | `bootstrap_ci` is built in Phase 0, not Phase 4. | Sensitivity betas are §20 headline numbers, so the project's own "every metric carries an interval" rule applies to them from the start. |
| 11 | §3, §16 | The nine sectors do **not** span SPY (XLRE and XLC are excluded), so relative betas cannot sum to zero under any weighting. The cross-sector consistency check is approximate, logged, and never asserted as an identity. | Writing it as an exact identity test would produce a guaranteed false failure. |
| 12 | §16.2, §12 | `long-only-2` in the 192-configuration grid is not dollar-neutral and violates §16.2 item 5's weight identity (+0.5 / −0.5). That test must be parameterized by breadth, and long-only requires different beta and collateral-interest treatment. | Recorded now as a Phase 4 constraint so the grid and the invariant tests are not discovered to be in conflict later. |
| 13 | §7.1, §7.4 | Stale cross-references fixed: §7.1 cited "§14" for the standardization test (tests are §16); §7.4 cited "§11" for specification uncertainty (it is §12). | Bookkeeping. |
| 14 | §4.4 | The 50%-monthly-return gate remains a hard failure rather than a warning. | Confirmed as intended. The worst actual month across the nine sectors is roughly −35% (XLE, March 2020), so the threshold has headroom and any breach really is a data error. |

## 2.2 Changes in v2.2, and why

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §15, §18.2, §21 | The **Scenario Lab's** sensitivity coefficients are fit on **1999–2015 (development + validation)** and produced in **Phase 2**, not Phase 6. The Phase 0 hard gate still runs on **1999–2010 only**. The locked test window 2016–2025 remains untouched. | v2.1 item 3 correctly kept Phase 0 off the test window, but deferring *all* sensitivity coefficients to Phase 6 left the application with nothing to serve until the very end of the build. Fitting through 2015 uses every month that §15 permits before the locked test, preserves the discipline exactly, and gives the Scenario Lab usable coefficients four phases earlier. A full-sample descriptive refit may still be produced in Phase 6, clearly labeled as such. |

## 2.3 Changes in v2.3, and why

Amendments made **after** Phase 0 was run, in response to what the data showed. Both were
decided after seeing results, which is exactly the researcher-degrees-of-freedom problem §12 is
about — so both are recorded here in full rather than quietly applied.

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §6.1, §16.3 | **XLU hard gate re-pointed** from "Δ2Y negative, \|t\| > 3" to a **sign-constrained joint Wald test** that Δ2Y *and* ΔSlope are jointly zero: both coefficients must be negative **and** the HC3 joint test must reject. *(Threshold and window corrected in v2.4 — see below.)* | The original gate was unachievable and split one economic relationship across two coefficients. In the (Δ2Y, ΔSlope) basis, Δ2Y is the **parallel-shift** response and ΔSlope is the **10-year-only** response. Utilities are long-duration bond proxies, so their sensitivity runs mainly through the long end: −1.36% per 50bp parallel versus −2.90% per 50bp at the 10-year alone. XLU's Δ2Y coefficient is negative in every period tested but never reaches \|t\| = 3 in any of them — including the full 330-month sample (t = −2.65) — so no choice of window would have passed. The joint test asks the question actually intended: *do utilities respond negatively to rates at all?* The sign constraint is load-bearing and is covered by its own test: a two-sided F-test alone would pass a sector responding strongly in the **wrong** direction. |
| 2 | §4.2 | **Credit spread changed** from `BAMLH0A0HYM2` (ICE BofA HY OAS) to the constructed **Moody's Baa − Aaa default spread** (`DBAA − DAAA`), and §4.2's rationale rewritten to describe what that actually measures. | The specified series **cannot exist for this study**. As of 2026-07-30, FRED serves only a rolling ~3-year window for every ICE BofA series — `BAMLH0A0HYM2`, `BAMLC0A0CM`, `BAMLH0A0HYM2EY`, `BAMLC0A4CBBB`, and `BAMLH0A3HYC` all begin 2023-07-31 — a licensing restriction from ICE Data Indices, not a query error. Baa − Aaa has daily history from 1986 and, critically, **contains no Treasury yield**: its monthly changes correlate **+0.015** with Δ10Y, versus **−0.245** for `BAA10Y`. That is the exact criterion v2 change #4 used to reject `BAA10Y`, and the measurement confirms the original objection. |

### On the epistemic status of the two hard gates

They are **not** the same kind of claim, and the *form* of the test reflects that — though after
v2.4 both are held to conventional significance:

- **XLE on oil (\|t\| > 5)** is close to definitional. Energy company revenues are a direct
  function of the crude price; if this fails, something is mechanically wrong.
- **XLU on rates (sign-constrained joint test, p < 0.05)** is a well-established but genuinely
  noisier empirical regularity, corroborated here by XLP — the other classic bond proxy. It gets a
  joint test rather than a lower bar, because the issue was never that the relationship is weak;
  it was that a single coefficient does not capture it.

### Scope of the locked-window peek

Deciding change #1 required diagnostic regressions that **did** touch 2016–2025, and change #2's
robustness check runs on a 2023–2026 overlap. Both are logged in `RUN_LOG.md`. The scope of what
that knowledge may influence is limited, explicitly:

> The 2016–2025 diagnostics informed **gate design only**. They must not influence the Forecast
> Model's feature set, which stays exactly as specified in §6.2, nor the §7.4 selection grid, nor
> any portfolio or cost parameter. No feature was added, removed, or transformed as a result.

---

## 2.4 Changes in v2.4, and why

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §6.1, §15, §16.3 | The XLU joint gate's threshold is restored to a conventional **p < 0.05**, and the **hard gates are evaluated on development + validation (1999–2015)** rather than development alone. Observed: F = 7.918, **p = 0.00049**, both signs negative (t = −2.43 and −3.72), n = 203. XLE on oil strengthens to **t = 7.05** on the same window. | v2.3 set the threshold at p < 0.10 because that was the level the 143-month development window happened to need — a significance bar reverse-engineered from the result it had to accommodate. Disclosing it was right; keeping it was not. **A hard gate whose threshold is chosen after seeing the outcome is not a gate.** The correct fix is more data, not a looser bar: 1999–2015 is the widest window §15 permits before the locked test, it follows the precedent v2.2 already set for the sensitivity model's fitting window, and it clears p < 0.05 by three orders of magnitude with no special pleading. |

**Two fits, distinct jobs.** Phase 0 now produces both, and outputs carry a `fit_period` column so
they can never be conflated:

| Fit | Window | Purpose |
|---|---|---|
| Descriptive | development, 1999–2010 | Reported Phase 0 coefficients; preserves the era-to-era comparison that revealed §17.3's regime dependence |
| **Gate** | **development + validation, 1999–2015** | **Hard-gate evaluation.** Also the Scenario Lab window under v2.2, so Phase 2 inherits it |

The committed test fixture was widened to `tests/fixtures/monthly_panel_1999_2015.csv`
accordingly. It stops at 2015-12-31, so the suite still structurally cannot read the locked test
window. A regression test (`test_gate_thresholds_are_conventional`) now asserts that no joint gate
uses a bar looser than 0.05, so the threshold cannot quietly drift back.

---

## 2.5 Changes in v2.5, and why

Amendments made during **Phase 1 (data pipeline hardening)**. None of them touches an estimation
choice, a locked parameter, or the validation structure: they close gaps between what §4 and §16
promise and what the code actually enforced, and they record which §16 items cannot yet be built.

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §4.1 | Snapshot integrity is verified **on read**, not only on write. `load_snapshot` checks the file's SHA256 against `MANIFEST.csv` before returning it and raises `SnapshotIntegrityError` on a mismatch or on a snapshot with no manifest entry. | `write_snapshot` refusing to overwrite stops *this code* from mutating a snapshot. It cannot stop an editor, a stray `to_parquet`, or a partially restored backup — and those are the cases where a historical result silently stops being reproducible. The manifest already recorded the hash; nothing was reading it. An unrecorded snapshot is refused rather than warned about, because a file outside the manifest cannot be attributed to any pull. |
| 2 | §4.4 | Two structural gates added: **`month_index_wellformed`** (unique, sorted, month-end labels) and **`anchor_dates_valid`** (every anchor inside its own calendar month, ordered). | §4.3's alignment rule was covered by tests against the committed fixture but by nothing at all against a freshly built panel. An anchor leaking into month M+1 is look-ahead introduced upstream of every model, where no estimation-side test would see it. These assert a property of whatever panel is actually built. |
| 3 | §5, §19 | **Feature 5 (momentum) is built in `src/features.py`** and carried in the panel as `mom{L}m_{ticker}`, for L ∈ {1, 3, 6, 12}. **L = 3 remains locked** for every headline result (§7.4); the other three exist solely to populate §12's specification grid. `sensitivity_model.fit_sensitivity` **raises** if handed a momentum feature. | Phase 0 deferred momentum to `forecast_model.py`, which left §16.1 item 7 with no subject and Phase 3 with feature construction still to do inside the modelling code. Momentum is a feature and belongs with the features; the two-model separation is preserved by making it an error to feed one to the Sensitivity Model, which is a stronger guarantee than the previous absence-by-convention. |
| 4 | §19 | New module **`src/pipeline.py`**, defining the one supported way to obtain a panel: locate the pinned snapshot → verify its hash → build → run every §4.4 gate. `run_phase0.py`, `make_fixture.py`, and the test suite all call it. | Phase 0 assembled this sequence inline in two places, in different orders. The guarantee the project makes about its data is only as strong as the weakest path that produces a panel, so there is now one path and no `skip_validation` argument. |
| 5 | §16.1, §16.2 | Each of the thirteen items now carries an explicit **status**: asserted at Phase 1, or pending with the phase and module that unblocks it. The pending ones exist as skipped tests naming their blocker, and each suite asserts its own status table is complete. | Eight of the thirteen are defined over predictions, portfolio weights, costs, or hedge betas — none of which exist before Phases 3–4. Writing the file with only the runnable subset present would read as full coverage of §16. A skip that names its blocker is a work item; a silent omission is a hole. |

> **What this does not change.** No feature was added to or removed from §6.2's forecast
> specification, the §7.4 selection grid is untouched, no locked parameter moved, and no gate
> threshold changed. The Phase 0 hard gate reproduces bit-identically through the hardened path
> (XLE t = +7.05; XLU F = 7.918, p = 0.00049).

---

## 2.6 Changes in v2.6, and why

Amendments made during **Phase 2 (historical analysis)**. One is a factual correction to a number
this document quoted; the rest record decisions Phase 2 had to make where §13 and §15 pulled in
different directions. No estimation choice, locked parameter, gate threshold, or feature moved.

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §4.2, §17.2 | **§4.2's correlation table is corrected.** The measured monthly-change correlation of the Baa − Aaa spread with Δ10Y on this project's own panel is **−0.20** full-sample and **−0.23** over 1999–2015, not the **+0.015** previously quoted; `BAA10Y` measures **−0.46** and **−0.52**, not −0.245. The characterization "essentially orthogonal to the rate features" is withdrawn. | The +0.015 figure could not be reproduced from the pinned snapshot on any window. It is reproducible in spirit only at *daily* frequency (−0.04 over 1999–2026), and the features are monthly changes on month-end anchors, so the monthly number is the one that governs. **The decision is unchanged and the comparison is unchanged in direction:** `BAA10Y` remains roughly twice as Treasury-contaminated, which is what v2's change #4 rejected it for. What changes is the strength of the claim — the credit feature carries real negative correlation with rate changes (flight to quality), so the §18.3 attribution charts separate credit from rates less cleanly than v2.3 asserted. This is now a stated limitation rather than a settled question. |
| 2 | §13.1 | **`MIN_HISTORY_MONTHS = 60`** fixed as the history an expanding percentile needs before it labels anything, and the resulting **event scarcity in the rate categories is reported rather than mitigated** (5 up-months, 4 down-months over 1999–2015, against ~14 for the other six categories). | An expanding percentile needs a minimum history and the number had to come from somewhere; §7.3's locked 60-month estimation window is the project's standing answer to "how much history is a regime", so reusing it means the value was not chosen by looking at how many events each candidate produced (§2.4). The scarcity is a real consequence, not a defect: the most extreme Δ2Y months in this sample arrive in 2001 and 2008, and the post-2009 zero-rate era never reaches the bar those set. A full-sample percentile would have "fixed" it by using the future, which is exactly what §13.1 forbids. |
| 3 | §13.2, §15 | **The stress-scenario comparison is split across phases.** Factor moves and predicted rotation are produced in **Phase 2 for all five** episodes. **Realized** sector rotation is produced in Phase 2 only for the taper tantrum; the four post-2015 episodes carry `realized_status = "pending_phase5"` until the §15 test-window run. | §13.2 wants predicted-vs-realized for all five and calls it an out-of-sample check; §15 reserves 2016–2025 for one evaluation in Phase 5 and assigns the full-sample descriptive work to Phase 6. Realized sector returns inside the locked window are exactly the outcome data §15 protects, and a look cannot be un-taken, so the conservative reading wins. The comparison machinery is complete and runs end to end on the one episode that predates the window; Phase 5 flips one flag. **Factor moves are computed for all five**, including the post-2015 ones — a yield-curve move carries no information about which sector outperformed, and the Scenario Lab needs usable presets. That read is disclosed in `RUN_LOG.md`. |
| 4 | §13.2 | Scenario output carries **`episode_in_fit_window`**. | Four episodes are outside the coefficients' 1999–2015 fit window and one is not. §13.2 calls the exercise an out-of-sample check, which is true of the four and false of the taper tantrum — the only one currently computable. A table that did not mark the difference would report an in-sample fit as forecasting evidence. |
| 5 | §17.1 | Rolling coefficients are produced on **1999–2015**, so **no Phase 2 window spans either GICS break** — both postdate the window. The break dates ship as `outputs/gics_breaks.csv` and a per-window `spans_gics_break` flag, exercised against synthetic windows that do straddle them. | §21 asks Phase 2 for rolling coefficients with break annotations, but §15 puts 2016–2025 out of reach until Phase 5 and the full-sample refit at Phase 6. Restricting the estimate is the only option that respects both. A flag that is `False` everywhere in production is indistinguishable from a flag that is broken, hence the synthetic coverage: the annotation Phase 6 inherits is tested, not assumed. |
| 6 | §17.3, §17.5 | §17.3's regime dependence is **quantified**: only **4 of 36** sector × feature coefficient paths hold one sign across all 144 rolling windows (XLE/oil positive; XLU/ΔSlope, XLP/Δ2Y, XLV/Δ2Y negative). New §17.5 records the Phase 2 limitations, including that the event study runs **72 uncorrected cells**. | §17.3 argued regime dependence from a single sector's coefficient in two eras. The rolling estimates make it a general property of this feature set rather than an XLK anecdote — and the four survivors are, with one exception, exactly the relationships §6.1 chose to gate on, which is independent support for that choice. The multiplicity point belongs in writing before the numbers are quoted anywhere. |
| 7 | §19 | New modules `src/historical_analysis.py` and `src/stress_scenarios.py`, new script `scripts/run_phase2.py`, new tests, and eleven new `outputs/` artifacts. `src/event_study.py` is now built. | §19's tree listed `event_study.py` but had no home for correlations, rolling sensitivities, or the §13.2 presets. Recorded so the tree matches the repository. |

> **What this does not change.** §6.2's forecast specification, the §7.4 selection grid, every
> locked parameter, both hard-gate thresholds, and the credit feature itself are untouched. The
> Scenario Lab's coefficients are the *same regression* the Phase 0 hard gate passed — §15 puts
> both on 1999–2015 — and `tests/test_expected_signs.py` asserts that identity so the two cannot
> drift apart.

---

## 2.7 Changes in v2.7, and why

Amendments made during **Phase 3 (forecast model)**. Two of them are decisions §7 required and did
not supply, and both are written here **before the selection was run** — a criterion chosen after
seeing which configuration it favours is not a criterion (§2.4). One is a structural finding about
§6.4 that changes what the pooled variant can be claimed to do. The rest is bookkeeping. No locked
parameter, gate threshold, feature, or validation boundary moved.

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §7.4, §15 | **The validation selection criterion is now stated**: the **annualized Sharpe ratio of the gross top-2/bottom-2 long-short spread over the validation period (2011–2015)**, before costs, with ties broken toward §7.3's locked 60-month window and then toward the simpler model (OLS → Ridge → Pooled Ridge). | §7.4 says the 12 configurations are "tuned on the validation period" and §15 says validation is used to "select among the 12", but neither says *on what*. Sharpe is the quantity §11.3 and §20 report, so selecting on anything else would optimise one thing and publish another. **Gross rather than net** because the cost model is Phase 4 (§21) and building it early to serve a Phase 3 decision inverts the build order; the consequence — a gross criterion is blind to turnover, and turnover differs across windows — is handled by reporting per-configuration turnover beside the criterion and by a clearly-labelled cost-adjusted *diagnostic* at §9's locked `c = 5bp` and `b = 40bp/yr`. The diagnostic is reported, never selected on. |
| 2 | §6.2, §7.3, §7.4 | **The "expanding" window's minimum training length is fixed at 36 months**, the shortest fixed window in the same grid. Expanding windows are anchored at the start of the panel. | §7.4 lists `expanding` as one of four window options and §7.3 describes only the fixed case, so the minimum had to come from somewhere. Reusing the grid's own shortest window means the number was not chosen by looking at what it produced. It does not bind on the validation period: by 2011-01 every configuration, including the 120-month one, has a full training sample, so all twelve predict exactly the same 60 months and the comparison is like-for-like. |
| 3 | §6.4, §17.6 | **The pooled panel variant cannot rank sectors on macro information, and this is structural rather than an implementation choice.** Recorded as new §17.6 and implemented literally as specified. | Δ2Y, ΔSlope, ΔCredit and OilRet are **sector-invariant**: within a month, all nine sectors see the same value. A pooled model estimates one *shared* coefficient per feature, so each macro feature contributes an identical amount to all nine predictions and cannot change their order — before any demeaning. §6.4's prescribed cross-sectional demeaning makes this visible rather than causing it: the four macro columns demean to exactly zero. What remains is momentum (which does vary by sector) plus sector fixed effects. The pooled variant is therefore a momentum-plus-fixed-effects ranker, and §14's momentum-only baseline is its natural comparison. This is reported as a finding, not repaired: repairing it means sector-interacted coefficients, which is a different model and a change to a locked grid. |
| 4 | §6.4, §11.3 | Pooled predictions are **cross-sectional deviations**, not levels, so **RMSE is not comparable** between the pooled and per-sector models and is not used for anything. Ranking statistics — Spearman IC, top/bottom spread, hit rate — are unaffected, because a per-month constant cannot change a within-month ordering. | The §6.4 demeaning removes each month's cross-sectional mean from the target, and nothing in the model forecasts that mean back. Comparing a level forecast against a deviation forecast on squared error would rank the models by an artifact of scale. |
| 5 | §7.1, §6.4 | **Order of operations fixed** for the pooled model: standardize with training-window μ/σ **first** (§7.1), then cross-sectionally demean within each month (§6.4), then absorb sector fixed effects by within-sector demeaning so the fixed effects are **unpenalized**. | Demeaning first would give the macro columns zero standard deviation and standardization would divide by zero. Penalizing fixed effects along with slopes would shrink sector identity toward zero for a reason no section asks for. |
| 6 | §17.7 | New section recording what Phase 3 measured about its own selection: the development-to-validation rank correlation across the twelve configurations is **−0.224**, the winner's validation Sharpe falls from **+0.836** to **+0.140** without its five largest months, and `RidgeCV` sits at the ceiling of §7.2's α grid in **53%** of fits. | These are the numbers that decide how much the §7.4 selection is worth, and they say: not much. §23 lists "results are not robust across specifications" as a fully credible outcome, and this is that outcome arriving three phases early. The α ceiling is recorded as an **open question about a locked parameter, deliberately not acted on** — widening the grid after seeing which way it binds is exactly §2.4. |
| 7 | §19, §21 | New modules `src/forecast_model.py` and `src/ranking.py`, new script `scripts/run_phase3.py`, new tests `tests/test_forecast_model.py` and `tests/test_ranking.py`, `notebooks/03_model_selection.ipynb`, and six new `outputs/` artifacts. | Recorded so the §19 tree matches the repository, as v2.6 did for Phase 2. |
| 8 | `config.yaml` | The comment above `credit_spread` quoted the withdrawn **+0.02 / −0.25** correlations. Replaced with v2.6's measured **−0.20 / −0.46** (full panel). | v2.6 corrected §4.2 and §17.2 but not the copy of the same claim in `config.yaml`, leaving a retracted number in a tracked file. |

> **What this does not change.** §6.2's feature set, the §7.4 grid (still 4 × 3 = 12), the locked
> momentum lookback (L = 3), the locked breadth (top-2 / bottom-2), §7.2's in-window `RidgeCV`, both
> hard-gate thresholds, and §15's period boundaries are all untouched. Phase 3 estimates nothing on
> 2016–2025 and reads no value from it, so it adds no `RUN_LOG.md` entry.

---

## 2.8 Changes in v2.8, and why

Amendments made during **Phase 4 (backtest and risk decomposition)**. Three record decisions §9–§12
required and did not supply, all written down **before the backtest was first run**. One closes a
§15/§21 conflict the same way v2.6 item 3 closed the §13.2 one. One adds an exhibit. No locked
parameter, gate threshold, feature, period boundary, or selected configuration moved.

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §10, §11, §12, §14, §21 | **Phase 4 runs entirely on the pre-test window, 1999–2015.** Every backtest, baseline, cost figure, beta/alpha decomposition, ablation and specification-uncertainty number Phase 4 produces is a pre-test number and is labelled `fit_period = development_plus_validation`. Phase 5 re-runs the same machinery once on 2016–2025. | §21 assigns all of this to Phase 4 and §15 reserves 2016–2025 for a single evaluation in Phase 5, so the sections as written cannot both be satisfied — §10.1 quotes test-window betas, §11.1 quotes ~115 test months, §12 says "run the full 192-configuration space across the test period". This is the same conflict v2.6 item 3 resolved for §13.2, and it gets the same resolution: **build and exercise the machinery now, on months §15 permits; Phase 5 changes one argument.** A look cannot be un-taken, so the conservative reading wins. |
| 2 | §10.3 | **Fama-French factors are pulled from the Ken French data library** into a new immutable `factors_YYYYMMDD.parquet` snapshot, alongside a **panel-derived sector-momentum proxy** reported next to them. §10.3's offline fallback is not needed. | §10.3 names Ken French and offers a proxy only "if unavailable offline"; it is available, so the real factors are used. The proxy is kept as a corroborating control rather than a substitute, because the strategy's own momentum feature is *relative sector* momentum and French's MOM is cross-sectional single-stock momentum — they are different things, and the honest control for "does macro add anything beyond the momentum already in the model" is the one built from the same universe the model trades. Both are reported; if they disagree, that is the finding. |
| 3 | §10.3, §4.3 | Factor months are **calendar month-end**; this project's months are anchored on the last SPY trading day (§4.3). The two coincide for monthly equity returns and the alignment is treated as exact, **recorded as an approximation** rather than asserted. | CRSP monthly returns run last-trading-day to last-trading-day, which is what §4.3's anchor is, so the mismatch is nil in the ordinary case and at most one trading session in an edge case. Small, real, and cheaper to state than to prove. |
| 4 | §8, §9.3 | Portfolio returns are computed from **absolute** sector returns `r_i`, not relative. For every dollar-neutral breadth this is **identical** — the benchmark terms cancel exactly, `0.25(rrel_1+rrel_2−rrel_8−rrel_9) = 0.25(r_1+r_2−r_8−r_9)` — and for `long-only-2` and §14's equal-weight baseline, which are not dollar-neutral, only the absolute version is correct. Asserted as a test. | v2.1 item 12 flagged that `long-only-2` breaks §16.2's weight identity; it breaks the return identity too, and less visibly. One code path that is provably the same thing for the locked breadth beats two paths that agree until they do not. |
| 5 | §9.3 | **`long-only` breadths are not excess returns.** For those, and for §14's equal-weight long-only baseline, the risk-free rate **is** subtracted before computing a Sharpe ratio; for every dollar-neutral book it is **not**, per §9.3. Which treatment a series received travels with it in a `return_basis` column. | §9.3's rule — report an excess return and then do not subtract the risk-free rate again — is written for the dollar-neutral book and is wrong for a funded long-only one. Over a test window spanning 0%–5.4% rates, applying the dollar-neutral rule to a long-only comparison would hand it a free 5%/yr. §9.3 warns that double-subtracting is the error an interviewer checks for; not-subtracting-at-all on a funded book is the same error in the other direction. |
| 6 | §12, §11.2 | The **192 configuration Sharpes are reported without individual confidence intervals**, and the reason is stated wherever the exhibit appears. The locked configuration keeps its full interval, and §12.1 (below) supplies the inferential counterpart. | CLAUDE.md requires every reported metric to carry an interval, and 192 intervals would satisfy the letter of that. But the 192 are point estimates **on the same months**, and §12's exhibit is their *dispersion under specification choice* — a property of researcher degrees of freedom, not a sampling estimate of a population quantity. Attaching a sampling interval to each would invite exactly the misreading §12 exists to prevent: that the top of the distribution is a result. |
| 7 | **new §12.1** | **A permutation null for the selection procedure itself.** Under a null of no timing skill anywhere in the grid, what Sharpe does *best-of-twelve* produce? Constructed by permuting the relative-return panel across months, re-running all twelve configurations walk-forward, and recording the maximum validation Sharpe; repeated over many draws. Pre-registered at **500 draws**, seeds 0–499. | §12 quantifies how much the answer depends on the specification. It does not answer the question that decides what the §7.4 selection is worth: *how large a best-of-twelve Sharpe would pure noise produce?* Phase 3 measured a selected +0.836 and three diagnostics saying not to believe it; this turns "do not believe it" into a calibrated statement. The infrastructure already existed, so the exhibit is nearly free. **The draw count is fixed here, before the test was run**, so it cannot be extended until the answer looks better. |
| 8 | §7.4, §17.7, §20, §22 | **Four diagnostics travel with `ridge_36` wherever it is reported** — its development-period Sharpe, the development-to-validation rank correlation across the twelve, its five-month fragility, and §12.1's selection-null percentile. They are emitted into `outputs/locked_configuration_caveats.csv`, embedded in every provenance block, **printed ahead of the first Sharpe ratio** by every run script and notebook that names the configuration, and required in the README and any phase report that quotes it. The §12.1 row is emitted even when the null has not been run, marked `not_computed`, so the row count is fixed and absence is visible. Tests assert both. | The selection stands — it was made by the pre-registered §7.4 procedure and a configuration's own performance profile is not grounds to reselect. But a caveat that lives only in the phase report that discovered it will not survive into §20's one-page summary, which is where it matters most, and §17's whole premise is that limitations are stated by the author rather than discovered by the reader. Making it an artifact rather than a paragraph is what stops it from being dropped. |
| 9 | §14 | §14's `historical_average` baseline is implemented as a **non-grid model**: `ForecastSpec` accepts it, `configuration_grid()` does not emit it, and the grid stays at **4 × 3 = 12**. A test asserts both. | The baseline needs the same walk-forward machinery as the models it is a baseline *for*, but it is not a candidate specification and must never be selectable. |
| 10 | **new §17.8** | Phase 4's limitations, with the numbers it measured. The headline: §12.1's null puts the observed best-of-twelve Sharpe of **+0.836** at the **88th percentile** of what pure noise produces (**p = 0.116**), costs take **77%** of the gross result, and alpha against market + momentum is **−0.29%/yr (t = −0.20)**. | §23 lists "momentum dominates; macro features add nothing beyond it" and "results are not robust across specifications" as fully credible outcomes. Phase 4 measured both. §10.3's own instruction — *if alpha vanishes once momentum is included, the honest conclusion is that the macro variables contribute nothing beyond the momentum signal* — is followed rather than hedged. |
| 11 | §19, §21 | New modules `src/portfolio.py`, `src/costs.py`, `src/backtest.py`, `src/risk_decomposition.py`, `src/specification.py`; new scripts `scripts/run_phase4.py` and `scripts/run_selection_null.py`; new tests; `notebooks/04_backtest.ipynb`; new `outputs/` artifacts. **All §16.1 and §16.2 items are now asserted — the suite has no skips.** | Recorded so the §19 tree matches the repository, as v2.6 and v2.7 did. |

> **What this does not change.** §6.2's feature set, §7.4's grid and its selected configuration
> (`ridge_36`), §7.2's α grid, §7.3's window, the locked momentum lookback and breadth, §9's locked
> cost parameters, both hard-gate thresholds, and §15's period boundaries are all untouched. Phase 4
> estimates nothing on 2016–2025 and adds no `RUN_LOG.md` entry.

---

## 2.9 Changes in v2.9, and why

Amendments made during **Phase 5 (the locked test run)**. Phase 5 is the one phase that is
*forbidden* to make an estimation decision, because every choice it could make would be made with
the answer visible (§2.4, §15). So the list is deliberately short and entirely mechanical: two
plumbing arguments, one output-location rule, and the limitations section the run produced. **No
locked parameter, gate threshold, feature, period boundary, cost parameter, or selected
configuration moved, before or after the numbers were seen.**

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §12, §11.5, §14 | `specification_distribution`, `feature_ablations` and `build_baselines` gain a **`start` argument**, passed straight through to `walk_forward`'s existing `start`. | §12 words its exhibit as "across the test period" and §11.5 as a rerun of "the full backtest", both of which mean *the window being evaluated*. Without `start`, a Phase 5 call bounded only at the top would have scored 1999–2025 and mixed the spent window with the unspent one inside a single histogram. `walk_forward`'s `start` bounds which target months are predicted and provably cannot change a prediction it does emit — a training window is defined by the month it ends at, not by where the loop began, and `tests/test_forecast_model.py` already asserts the two agree month for month. This is scoping, not estimation. |
| 2 | §19, §21 | Phase 5 writes to **`outputs/test_window/`**, never over Phase 4's pre-test files. New script `scripts/run_phase5.py`. | §17.8 already states that the pre-test and test numbers "must never be quoted as the same number". A separate directory makes conflating them impossible rather than merely discouraged, and it leaves Phase 6 able to serve both windows side by side, which is what the §12 and §14 exhibits are for. |
| 3 | §12.1 | **The permutation null is not re-run on the test window**, and its Phase 4 result is carried forward verbatim into the caveats artifact. | §12.1 is explicit that it is "a statement about the **procedure**, not about the strategy" — specifically about what best-of-twelve produces on the *validation months the selection was made on*. Permuting the test window would answer a question §12.1 does not ask, and would spend compute implying the test result had been null-calibrated when it had not. |
| 4 | §13.2, §15 | The four `pending_phase5` **realized rotations are released** in the same run, per v2.6 item 3. | v2.6 deferred them to "the §15 test-window run" precisely so they would cost no *additional* look. Deferring them past this run would have forced a second disclosed look at the window to obtain data this run already had in hand. |
| 5 | **new §17.9** | Phase 5's limitations, with the numbers it measured. | §17's premise: limitations are stated by the author, not discovered by the reader. |

> **What this does not change.** §6.1 and §6.2's feature sets, §7.2's α grid, §7.3's window, §7.4's
> grid and its selected configuration (`ridge_36`), the locked momentum lookback and breadth, §9's
> locked cost parameters, both hard-gate thresholds, §11.2's bootstrap settings, and §15's period
> boundaries. The test window is now **spent**; any further evaluation of 2016–2025 is a second look
> and is logged as one.

---

## 2.10 Changes in v2.10, and why

Amendments made during **Phase 6 (the application)**. The test window is spent, so like v2.9 this
list is deliberately confined to plumbing, presentation, and one artifact-schema correction. **No
locked parameter, gate threshold, feature, period boundary, cost parameter, or selected
configuration moved.** Nothing here changes a reported number, with the single exception of item 4,
which *restores* four numbers that a writer bug had overwritten.

| # | Section(s) | Change | Reason |
|---|---|---|---|
| 1 | §18.2 | **Page 2 loses its momentum control.** The Scenario Lab has sliders for Δ2Y, Δ10Y, ΔCredit and the oil return, and nothing else. | §18.2's page description listed "momentum controls (current / zero / custom)", which contradicts §6.1, §6.3 and CLAUDE.md — all three state that the Sensitivity Model has **no momentum term** and that the two models' inputs are never mixed. A momentum slider on this page has no coefficient to multiply against, and the only way to make it do anything is to reach for the Forecast Model's momentum beta, which is the exact error the two-model architecture exists to prevent. The narrower, thrice-stated rule wins; the §18.2 sentence was a v1 leftover and is struck. `src/scenario_lab.py` enforces it at load time by refusing any artifact carrying a feature whose name contains "mom", with a negative case in `tests/test_app.py`. |
| 2 | §15, §19 | New composite period name **`full_sample`** (1999-01 → 2025-12), resolved by `Config.period_bounds`. | §15's own table already has the row — *"Optional full-sample descriptive refit, labeled as such \| 1999–present \| 6"* — and §21's Phase 6 already permits the refit. Only the name was missing. It ends at the end of the test window rather than at the panel's last month, because the panel runs into partial-year 2026 and §15 confines that data to the Current Market page. Every artifact fitted on it carries `fit_period = full_sample` and `purpose = descriptive_phase6`. |
| 3 | §6.2, §18.2 | New **`forecast_next_month`** in `src/forecast_model.py`, returning a `LiveForecast` for the month after the panel's last observation. | §18.2's Page 1 asks for "Forecast Model predictions" of the current market and §15 anticipates it — *"2026 partial-year data appears only on the Current Market page"* — but `walk_forward` cannot produce one: its loop requires `targetable[position + 1]`, because every row it emits carries the realized return it is scored against, and next month has none. Identical arithmetic to one iteration of that loop; the only difference is the absent target. It requires the same `allow_test_window` opt-in, because its trailing window reaches into 2016–2025 and §15 asks for disclosure of every such read. **It is a training read, not an evaluation** — no month is scored, `LiveForecast` carries no `realized` column, and `tests/test_app.py` asserts that absence. |
| 4 | §10.2, §10.3, §19 | **`risk_decomposition.csv`'s nested table is corrected.** New `single_factor_summary` in `src/risk_decomposition.py`; the four surviving summary columns gain a `single_factor_` prefix and the two colliding ones are dropped. | Both phase runners wrote the table as `.assign(**tag, **reading)`, where `reading` is `interpretation()` — a description of the **market-only** rung. Two of its keys have per-model counterparts on `FactorRegression.row()`, so the broadcast overwrote every row's `alpha_t_newey_west` with the first rung's value. The artifact showed five identical t-statistics and §10.3's key comparison — *does alpha survive each rung* — could not be read from it at all. Point estimates, intervals and R² were never affected, which is why it survived: only the column §10.2 calls "the number that determines whether there is a result" was wrong. §17.8 and §17.9 quote the *correct* per-model values, having taken them from the console rather than the file, so the design text needs no correction. `tests/test_risk_decomposition.py` gains a test that fails against the old writer. |
| 5 | §19 | `scripts/run_research.py` is replaced by **`scripts/run_phase6.py`**, and the tree gains `app.py`, `app_pages/`, `src/app_data.py`, `src/scenario_lab.py`, `tests/test_app.py`, `.streamlit/config.toml` and `outputs/phase6/`. | §19 described a single "precompute everything" entry point, which the build never grew because it is actively harmful under §15: an orchestrator that re-runs every phase re-evaluates the locked test window on every invocation, turning a disciplined single look into an accidental one per run. The per-phase scripts are the honest shape, and Phase 6 gets one like every other phase. |

> **What this does not change.** Every locked parameter listed in v2.9's closing note, plus every
> number in §17.8 and §17.9. `outputs/test_window/` was not rewritten by this phase.

> **The correction is complete on both windows.** Item 4 fixed the writer; Phase 4 and Phase 5
> were each regenerated, and in both cases `risk_decomposition.csv` was the **only** file that
> changed — which is also the determinism check on the re-runs. Within that file 23 of 24 shared
> columns are byte-identical, including every alpha point estimate, both CI bounds, R², and every
> factor beta and t-statistic; the single value column that moved is `alpha_t_newey_west`.
> **No conclusion in §17.8, §17.9, `PHASE5_REPORT.md` or `README.md` changes** — those were written
> from console output rather than from the CSV, so every restored t-statistic matches what they
> already state, and all five rungs remain indistinguishable from zero (max |t| = 1.453 against
> §10.2's threshold of 2.0). The Phase 5 re-run is logged in `RUN_LOG.md` as a disclosed mechanical
> fix that touched no parameter, window, or configuration and re-examined no performance number.
> `src/app_data.nested_t_statistics_are_flattened` is retained as a guard: it detects the symptom
> (five nested models sharing a t-statistic to machine precision) and the Risk Decomposition page
> suppresses the column if it ever recurs, because showing a wrong t-statistic under a caveat would
> be worse than showing none.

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

> **Consequence: the nine sectors do not span SPY** *(v2.1)*. Because XLRE and XLC are missing, no weighting of the nine reproduces the index, and relative returns therefore do not sum to zero under any weighting. A cross-sector sum of relative betas is a useful *approximate* alignment diagnostic — a wildly non-zero total suggests a data bug — but it must be logged, never asserted as an identity, or it will fail by construction.

### Five-sector view

The original five (XLF, XLK, XLE, XLI, XLU) remain available as a UI toggle and as a reported robustness check. The **locked headline result uses all nine.** If the nine- and five-sector results diverge materially, that is itself a finding worth reporting.

---

## 4. Data sources and retrieval

### 4.1 ETF prices

- **Source:** `yfinance`, daily bars, `auto_adjust=True` so returns include dividends.
- **Range:** 1999-01-01 through the most recent complete month.
- **Snapshot discipline:** every raw pull is written to `data/raw/prices_YYYYMMDD.parquet` with the pull date in the filename and never overwritten. All downstream code reads snapshots, not the live API. This makes results reproducible and prevents silent data revisions from changing historical output.
- **Which snapshot** *(v2.1)*: `config.yaml: snapshot_date` pins it. `null` means "newest available"; a date string pins a specific pull, which is what a reproducible re-run uses. Immutability is enforced in code — `write_snapshot` raises if the target path already exists, rather than trusting convention.
- **Audit trail** *(v2.1)*: `data/raw/` is gitignored, so the snapshots themselves are not portable. `data/raw/MANIFEST.csv` **is** tracked in git and records filename, SHA256, row count, date range, and pull timestamp for every snapshot ever written. That is what makes a historical run auditable after the fact. git-lfs was considered and rejected as unnecessary for a solo project.
- **Verified on read** *(v2.5)*: `load_snapshot` recomputes the file's SHA256 and compares it to the manifest **before** returning the data, raising `SnapshotIntegrityError` on a mismatch or on a file with no manifest entry. Write-side immutability only prevents *this code* from overwriting a snapshot; it cannot prevent an editor, a stray `to_parquet`, or a half-restored backup, which are exactly the cases that make an old result silently irreproducible. `verify_manifest` reports the status of every recorded snapshot at once, and the run scripts print it. A manifest row whose file is simply absent is normal — `data/raw/` is gitignored, so a fresh clone has the history without the bytes — and is reported rather than raised on.

### 4.2 Macro series (FRED)

| Variable | FRED ID | Transformation |
|---|---|---|
| 2-year Treasury yield | `DGS2` | Monthly change, basis points |
| 10-year Treasury yield | `DGS10` | Used to construct slope |
| **Baa corporate bond yield** | `DBAA` | Long leg of the credit spread |
| **Aaa corporate bond yield** | `DAAA` | Short leg of the credit spread |
| WTI crude oil | `DCOILWTICO` | Monthly percentage return |
| High-yield OAS | `BAMLH0A0HYM2` | Robustness only; ~3-year history (see below) |
| Investment-grade OAS | `BAMLC0A0CM` | Robustness only; ~3-year history |
| Baa minus 10-year Treasury | `BAA10Y` | Robustness only; Treasury-contaminated |

**On the credit spread choice** *(rewritten in v2.3)*.

The credit feature is the **Moody's Baa − Aaa default spread**, computed as `DBAA − DAAA`.

*What it measures, precisely:* the extra yield investors demand to hold **medium-grade**
investment-grade corporate debt rather than the **highest-grade** investment-grade corporate debt.
It is a *quality differential within investment grade* — the compensation for one or two notches
of default risk. It is **not** a broad risk-appetite gauge, and it should not be described as one.
A high-yield spread captures something materially wider: the market price of genuine default risk
across speculative-grade issuers, which moves far more violently in a crisis. Over the 36-month
window where both are observable, the Baa − Aaa spread has a monthly-change standard deviation of
**5.2bp** against **27.7bp** for the HY OAS. It is a narrower instrument measuring a narrower
thing.

*Why it is used anyway:* the originally specified `BAMLH0A0HYM2` **does not exist for this study
period.** As of 2026-07-30, FRED serves only a rolling ~3-year window for every ICE BofA index
series — `BAMLH0A0HYM2`, `BAMLC0A0CM`, `BAMLH0A0HYM2EY`, `BAMLC0A4CBBB`, and `BAMLH0A3HYC` all
begin **2023-07-31** — a redistribution restriction from ICE Data Indices rather than a query
error. A 1999–2025 study cannot use it.

*Why not `BAA10Y`:* it is defined as a Baa yield *minus the 10-year Treasury yield*, which is
already inside the rate features, so Treasury moves would be misattributed to "credit" in the
attribution chart — the interpretability centerpiece. This is measurable rather than theoretical.

**Measured correlations** *(corrected in v2.6)*. Δ10Y is the derived diagnostic
`Δ2Y + ΔSlope`; the figures below are computed by `historical_analysis.correlation_analysis` on
this project's own month-end-anchored panel and are reproduced in `outputs/correlations.csv`:

| Candidate | Δ10Y corr., 1999–2015 | Δ10Y corr., full panel | History from |
|---|---|---|---|
| `BAMLH0A0HYM2` (specified, unavailable) | — | +0.20 (36-month overlap) | 2023-07 |
| **`DBAA − DAAA` (used)** | **−0.230** | **−0.204** | 1986 |
| `BAA10Y` (rejected) | **−0.524** | **−0.458** | 1986 |

> **v2.3 quoted +0.015 for Baa − Aaa and −0.245 for `BAA10Y`, and both are wrong for this
> study.** Neither reproduces from the pinned snapshot on any window. The closest match is at
> *daily* frequency (−0.041 for Baa − Aaa over 1999–2026), and the features are **monthly** changes
> sampled on month-end anchors, so the monthly figures above are the ones that govern.

The decision is unchanged: `BAA10Y` is roughly **twice** as Treasury-contaminated, which is what
v2's change #4 rejected it for, and that comparison holds on every window measured. What does not
survive is the stronger claim. Baa − Aaa is **not** orthogonal to the rate features — it carries a
real negative correlation with rate changes, which is economically expected (rates fall as credit
widens in a flight to quality) and means the §18.3 attribution charts separate "credit" from
"rates" less cleanly than v2.3 asserted. See §17.2.

*Robustness (§4.2 check, run in Phase 0).* Refit the credit coefficients under each alternative
spread and report whether they point the same way. Measured results:

- **`BAA10Y`, full 330 months: sign agreement 10/10** including the benchmark, with similar
  magnitudes. The *direction* of the credit conclusions does not depend on which of the two
  long-history spreads is used, even though only one is uncontaminated.
- **`BAMLH0A0HYM2`, 36-month overlap: sign agreement 6/10.** Disagreements are XLF, XLE, XLI, and
  XLY. The two measures agree on the market-level effect (SPY: −4.21% versus −4.82% per +50bp
  widening) and on defensive-sector direction (XLU, XLP positive under both), but Baa − Aaa is too
  low-variance to resolve individual cyclical sectors in 36 months — every one of its coefficients
  there is statistically insignificant.

**This is a real limitation and belongs in §17**: the credit feature measures investment-grade
quality differentials, and the project cannot demonstrate that conclusions would be unchanged
under a high-yield risk-appetite measure. It reports what it can measure, and says so.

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

- Any monthly ETF return with |r| > 50% (data error, not a market move). *(v2.1: confirmed as a hard failure, not a warning. The worst real month across the nine sectors is roughly −35%, XLE in March 2020, so the threshold has headroom and a breach really is a data error.)*
- Any gap in the **price** index (missing calendar month)
- Any macro level that is non-finite
- **Any non-positive oil price** — WTI printed negative on 2020-04-20, and `Oil_t/Oil_{t-1} − 1` is meaningless with non-positive values. Month-end sampling should avoid it, but assert explicitly rather than assume. If a non-positive month-end value ever appears, the oil feature for that month is set to `NaN` and the month is flagged, never silently computed.
- Fewer than 250 usable monthly observations **in the full built panel**
- **A malformed month index** *(v2.5)* — labels must be unique, sorted, and month-end timestamps. A duplicate or out-of-order label would reorder or double-count observations inside a fit window, producing a plausible wrong answer rather than an error.
- **An anchor date outside its own month** *(v2.5)* — every `anchor_date` must fall within the calendar month it labels, and anchors must be ordered. §4.3 is tested against the committed fixture; this gate asserts it against whatever panel is actually built, because an anchor leaking into month M+1 is look-ahead introduced upstream of every model, where no estimation-side test would catch it.

> **Gap rule vs. incomplete-month rule** *(v2.1)*. These two were in conflict as originally written: §4.3 step 4 excludes a month whose macro data is missing, and that exclusion then tripped this section's "any gap in the monthly index" hard failure. The distinction is now explicit:
>
> - A missing calendar month in the **price** index is a hard failure. Prices come from a continuously traded instrument; a hole means the pull is broken.
> - A **macro-incomplete** month keeps its row in the index with `NaN` features, is logged with the month and the offending series, and is dropped at estimation time. It is not a gap.
>
> The ≥250-observation gate is evaluated on the **full built panel** (1999 to present), never on an estimation subset. Phase 0 estimates on ~143 development-period months by design, and that is not a validation failure.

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

> **Where it is built** *(v2.5)*. Momentum is constructed in `src/features.py` alongside features
> 1–4 and carried in the panel as `mom{L}m_{ticker}`. Four lookbacks are computed, L ∈ {1, 3, 6,
> 12}: **L = 3 is locked** for every headline result per §7.4, and the other three exist solely to
> populate §12's specification-uncertainty grid — they are never selected on.
>
> The window is **inclusive of month t and reaches only backwards**, so the lag that makes §6.2
> predictive lives in the model, not in the feature. A momentum column silently shifted back one
> month would pass every "no future data" check while quietly answering a different question, so
> `tests/test_no_lookahead.py` asserts both directions: nothing after t may move it, and a change
> *at* t must.
>
> Building it here rather than inside `forecast_model.py` keeps feature construction in one place.
> The two-model separation (§6.1) is preserved by enforcement rather than by absence:
> `fit_sensitivity` **raises** if handed a feature whose name marks it as momentum, so a stray edit
> to `config.yaml` cannot mix them.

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

#### Relative and absolute coefficients *(v2.1)*

The equation above is fit on **relative** return, and relative is the headline. Absolute
coefficients — what §20 quotes when it says "utilities fall X% for every 50bp rise" — are
**derived, never re-estimated**, via an exact identity. Because `r_i = r_relative,i + r_SPY` and OLS
is linear in the dependent variable, fitting SPY's own return on the same X over the same sample
gives:

```
β_absolute,i,j = β_relative,i,j + β_SPY,j
```

This costs **one** extra regression in total, not one per sector, and it is exact rather than
approximate. Store all three — relative, absolute, and the SPY component — as separate columns.

The decomposition is worth surfacing in the Scenario Lab and in §20, because it answers a question
the raw number hides: *"of utilities' −2.1% response to a 50bp hike, −0.8% is simply the market
falling and −1.3% is specific to utilities."* Reporting only the absolute number credits the sector
with the market's move; reporting only the relative number hides what a holder would actually
experience.

#### Coefficient units and standard errors *(v2.1)*

Coefficients are stored in **raw units** as primary — per basis point for rates and spreads, per
unit of return for oil — because the Scenario Lab takes bp inputs and §20 quotes per-50bp effects.
Standardized coefficients and the fit-window (μ, σ) are stored alongside for the §18.3 contribution
charts. Standard errors are **HC3** (primary; the gate below uses these) with Newey-West
`maxlags=6` reported next to them. §10.2 originally specified Newey-West only for strategy alpha,
which would have left these regressions on plain OLS errors despite certain heteroskedasticity
across 1999–2025 regimes.

#### Expected behavior — tiered pipeline correctness checks *(v2.1)*

**HARD GATE — blocks Phase 1. Asserted in `tests/test_expected_signs.py` using HC3 errors.**

| Sector | Test | Required | Rationale |
|---|---|---|---|
| XLE | Oil return coefficient | Positive, \|t\| > 5 | Energy company profits track oil directly. Close to definitional: revenues are a direct function of the crude price. This is the single strongest macro-sector relationship in U.S. equities; if it is not overwhelming, the pipeline is broken. |
| XLU | **Joint, sign-constrained:** Δ2Y **and** ΔSlope | Both negative **and** joint HC3 Wald **p < 0.05** | Utilities are bond proxies; higher rates hurt. *(v2.3: was "Δ2Y negative, \|t\| > 3". v2.4: threshold restored to a conventional 0.05.)* In this basis Δ2Y is the **parallel-shift** response and ΔSlope is the **10-year-only** response, so a long-duration asset splits one relationship across two coefficients — testing either alone understates it. The sign constraint is load-bearing: a two-sided F-test alone would pass a sector responding strongly in the wrong direction. A weaker bar than XLE's is appropriate because this is a well-established empirical regularity rather than an accounting identity. |

**SOFT CHECKS — computed, logged, and reported. Never asserted, never block.**

| Sector | Feature | Expected sign | Rationale |
|---|---|---|---|
| XLF | ΔSlope | Positive | Banks borrow short and lend long. |
| XLF | ΔCredit | Negative | Widening spreads signal loan losses. |
| XLK | Δ2Y | Negative | Long-duration growth; higher discount rates hurt. |

Report sign, coefficient, and t-statistic for each soft check. **A wrong sign here is a finding for
the limitations section, not a bug.** The bank/curve relationship in particular is noisy at monthly
frequency — banks load more on the rate *level* than on the slope, and monthly slope *changes* are
a weak conditioning variable. Blocking the build on it would mean debugging a correct pipeline.

**If a hard gate fails, there is a bug in the data pipeline.** Before concluding that, re-check
under the (Δ2Y, Δ10Y) parameterization and on absolute rather than relative returns, and record the
diagnostic path either way. Do not proceed to the Forecast Model until the hard gates pass.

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

> **What pooling actually does to this feature set** *(v2.7)*. Four of the five §6.2 features are
> **sector-invariant** — within a month, every sector sees the same Δ2Y, ΔSlope, ΔCredit and
> OilRet. A pooled model estimates one *shared* coefficient per feature, so each macro feature adds
> the same number to all nine predictions and **cannot change their order.** That is true before any
> demeaning; the cross-sectional demeaning above makes it visible rather than causing it, by
> sending the four macro columns to exactly zero. What is left to rank on is momentum, which does
> vary across sectors, plus the sector fixed effects. **The pooled variant is a
> momentum-plus-fixed-effects ranker**, and §14's momentum-only baseline is the comparison that
> matters for it. This is implemented as specified and reported as a finding (§17.6), not repaired:
> the repair is sector-interacted coefficients, which is a different model and a change to a locked
> grid.
>
> **Order of operations** *(v2.7)*: standardize with the training window's μ/σ (§7.1) **first**,
> then demean cross-sectionally within each month, then absorb the sector fixed effects by
> within-sector demeaning so they are not shrunk by the ridge penalty. Demeaning first would leave
> the macro columns with zero standard deviation and standardization would divide by zero.
>
> **Scale** *(v2.7)*: because the target is demeaned within each month and nothing forecasts that
> mean back, pooled predictions are cross-sectional *deviations*, not levels. Ranking statistics are
> unaffected — a per-month constant cannot reorder a month — but squared-error comparison against
> the per-sector models would be measuring a difference of scale, so RMSE is not used to compare
> across the pooled/per-sector split.

---

## 7. Estimation details

### 7.1 Standardization

Within each training window only:
```
Z_j,t = (X_j,t − μ_j,train) / σ_j,train
```
Training-window mean and standard deviation only. Never full-sample. This is enforced by a test (§16.1). *(v2.1: this previously cited §14, which is Baselines.)*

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

The full **192**-configuration space remains explorable in the Scenario Lab, but is used only for the specification-uncertainty analysis (§12), never for selection. *(v2.1: was "480" and cited §11; see §12 for the explicit enumeration.)*

#### The selection criterion *(v2.7)*

Stated here **before the selection was run**, because a criterion picked after seeing which
configuration it favours is not a criterion (§2.4):

> **Select the configuration with the highest annualized Sharpe ratio of the gross top-2/bottom-2
> long-short spread over the validation period (2011–2015).** Ties break toward §7.3's locked
> 60-month window, then toward the simpler model in the order OLS → Ridge → Pooled Ridge.

- **Sharpe**, because it is what §11.3 and §20 report. Selecting on one quantity and publishing
  another is how a configuration comes to look better than it is.
- **The top-2/bottom-2 spread**, because §8 locks that breadth and it is the signal the strategy
  actually trades. `r_spread,t+1 = 0.25·(r_1 + r_2 − r_8 − r_9)`, the §8 gross return.
- **Gross, not net**, because the cost model is Phase 4 (§21) and building it early to serve a
  Phase 3 decision inverts the build order. A gross criterion is blind to turnover, and turnover
  does differ across window lengths, so per-configuration turnover is reported beside the criterion
  and a **cost-adjusted diagnostic** at §9's locked `c = 5bp` and `b = 40bp/yr` is reported next to
  it. The diagnostic exists so a cost-driven reversal is visible rather than discovered in Phase 4.
  It is never selected on.
- **Every configuration's metrics carry bootstrap intervals** (§11.2). Sixty validation months put a
  standard error near 0.45 on an annualized Sharpe, so the twelve are very unlikely to be
  distinguishable from one another. **That is a result, not an obstacle**: it is the §12
  specification-uncertainty finding arriving early, and the report states it rather than presenting
  the argmax as though it were a discovery.

**The expanding window** *(v2.7)* requires a minimum training length, which §7.3 does not give
because it describes only the fixed case. It is set to **36 months**, the shortest fixed window in
this same grid, and expanding windows are anchored at the start of the panel. It does not bind on
the validation period: by 2011-01 even the 120-month configuration has a full training sample, so
all twelve configurations predict exactly the same 60 months.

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

> **This rule is for the dollar-neutral book and is wrong for a funded one** *(v2.8)*. `long-only-2`
> in §12's grid and §14's equal-weight long-only baseline hold 100% long with no offsetting short,
> so their returns are **total** returns, not excess ones, and no collateral is posted. For those
> series the risk-free rate **is** subtracted before computing a Sharpe ratio. Over a window
> spanning 0%–5.4% rates, applying the dollar-neutral rule to a funded long-only comparison would
> hand it roughly 5%/yr for free — the same error §9.3 warns about, in the other direction. Every
> return series therefore carries a `return_basis` column recording which treatment it received:
> `excess_dollar_neutral` or `total_funded`.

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
def bootstrap_ci(data, stat_fn, n_boot=10_000, block_len=6, alpha=0.05, seed=0):
    """Return (point_estimate, lower, upper) via stationary bootstrap.

    `data` may be 1-D (a return series) or 2-D (DataFrame / ndarray). Rows are
    resampled jointly, so regression statistics — notably the alpha t-statistic,
    which needs strategy and factor returns drawn together — can be bootstrapped.
    """
```
*(v2.1: the original signature took a single `returns` series, which cannot express the joint
resampling that §10.2's alpha t-statistic requires. Built in Phase 0 rather than Phase 4, because
the §6.1 sensitivity betas are §20 headline numbers and the "every metric carries an interval" rule
applies to them too.)*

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

Run the full **192**-configuration space across the test period. *(v2.1: this said 480 with axes `window × model × λ × momentum lookback × breadth`. That figure was inherited from v1 and did not survive v2 — moving λ to in-window `RidgeCV` and fixing momentum and breadth deleted three axes, and 480 did not factor into any stated set of choices. Re-enumerated explicitly below. Do not chase 480.)*

| Axis | Values | Count |
|---|---|---|
| Training window | {36, 60, 120, expanding} | 4 |
| Model | {OLS, Ridge, Pooled Ridge} | 3 |
| Momentum lookback | {1, 3, 6, 12} months | 4 |
| Portfolio breadth | {1/1, 2/2, 3/3, long-only-2} | 4 |
| Ridge penalty λ | always selected in-window by `RidgeCV` | — |
| | **Total** | **192** |

This grid exists for specification uncertainty **only**. The selection grid in §7.4 remains 4 × 3 = 12 and is unchanged.

> **`long-only-2` breaks two invariants** *(v2.1)*. It is not dollar-neutral, so §16.2's weight-identity test (long +0.5, short −0.5, absolute 1.0) must be parameterized by breadth rather than hard-coded, and long-only carries a market beta near 1 with different collateral-interest treatment under §9.3. Handle both explicitly in Phase 4; do not let the grid and the invariant tests be discovered in conflict at runtime.

Produce:

1. **A histogram of out-of-sample Sharpe across all configurations**, with the locked configuration marked with a vertical line.
2. **The fraction of configurations with positive alpha.**
3. **The interquartile range of Sharpe across configurations.**

**Interpretation to state plainly in the README:**

> If the locked configuration sits in the middle of the distribution and the distribution straddles zero, the correct conclusion is that this strategy's performance is not robust to specification choices. That is a real result about the strength of the signal, and it is more informative than any single Sharpe ratio.

This exhibit demonstrates awareness of researcher degrees of freedom — a level of self-critique that most projects lack entirely.

> **No individual intervals on the 192** *(v2.8)*. The 192 Sharpes are point estimates on the *same
> months*; what this exhibit measures is their dispersion under specification choice, which is a
> property of researcher degrees of freedom rather than a sampling estimate of anything. Attaching a
> sampling interval to each would invite the precise misreading the section exists to prevent — that
> the top of the distribution is a result. The locked configuration keeps its full interval, and
> §12.1 supplies the inferential counterpart.

### 12.1 A permutation null for the selection procedure *(v2.8)*

§12 asks how much the answer depends on the specification. It does not answer the question that
decides what the §7.4 selection is worth:

> **How large a "best of twelve" Sharpe would pure noise produce?**

Selecting the maximum of twelve noisy estimates biases that maximum upward, and no bootstrap around
the selected winner corrects for it — the bootstrap resamples months, not the selection. So the null
is simulated directly:

```
for each draw:
    permute the relative-return panel across months, leaving features in place
    run all twelve §7.4 configurations walk-forward
    score each on the validation period
    record max(validation Sharpe)
```

Permuting the target across months destroys any correspondence between a month's features and its
returns while preserving each month's cross-section and the whole series' distribution. Every
configuration is then, by construction, skill-free — and the recorded maximum is what the §7.4
procedure returns from noise alone.

**Pre-registered at 500 draws, seeds 0–499**, fixed before the test was run so the count cannot be
extended until the answer improves (§2.4). Report the null distribution's median and 90th/95th
percentiles, and the observed selected Sharpe's percentile within it. If the observed value sits in
the body of the null, the correct statement is that the selection procedure produced a number
indistinguishable from what it would produce on noise — which is a stronger and more useful claim
than any single Sharpe with an interval.

This is a statement about the **procedure**, not about the strategy. It says nothing about whether
the locked configuration will work out-of-sample; it says what its *selection* is evidence of.

---

## 13. Historical analysis and stress scenarios

### 13.1 Event study

For each event category, report mean and median next-month relative return by sector, share positive, observation count, and bootstrap CI:

- Largest decile of 2-year yield increases / decreases
- Largest decile of curve steepening / flattening
- Largest decile of credit widening / tightening
- Largest decile of oil moves up / down

> **Percentile definition must use an expanding window.** Defining "largest decile" over the full sample uses future information to label past months. Either use expanding-window percentiles, or clearly label the analysis as descriptive-only and exclude it from any predictive claim. State which choice was made.

**The choice made** *(v2.6)*: **expanding-window percentiles.** The full-sample alternative is not
offered at all, so there is nothing to mislabel. A month is in the largest decile of Δ2Y increases
if its Δ2Y ranks in the top 10% of Δ2Y values observed *up to and including that month*.

Three consequences, all reported rather than smoothed over:

- **Labelling needs history.** `MIN_HISTORY_MONTHS = 60`, reusing §7.3's locked estimation window
  so the value is not chosen by counting how many events each candidate produces (§2.4). Over
  1999–2015 that means labelling starts in 2004.
- **The rate categories come out sparse.** 5 up-months and 4 down-months, against roughly 14 for
  the other six categories. The most extreme Δ2Y months in this sample land in 2001 and 2008, and
  the post-2009 zero-rate era never reaches the bar they set. That is what an honest expanding
  percentile does to a series with a regime break in its volatility; the fix would be a full-sample
  threshold, which is the thing this section forbids. Any statistic on 4 observations is reported
  with its count attached and claimed for nothing.
- **An event at month `t` is scored on `t+1`, and `t+1` must lie inside the period.** Without that
  condition the last pre-test month is scored on a return from the locked test window (§15).

Every reported statistic — mean, median, and share positive — carries a stationary-bootstrap
interval (§11.2), from one bootstrap per category resampling event months jointly across sectors.
The block structure is approximate on a scattered subset; see §17.5.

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

**Split across phases** *(v2.6)*. Four of these five episodes sit inside the locked test window,
which §15 reserves for a single evaluation in Phase 5. Realized sector returns there are precisely
the outcome data that rule protects, so the exercise divides:

| Component | Phase 2 | Phase 5 |
|---|---|---|
| Factor moves (the Scenario Lab preset itself) | **all five** | — |
| Predicted rotation from the 1999–2015 coefficients | **all five** | — |
| Realized rotation and rank agreement | **taper tantrum only** | the other four |

The four withheld episodes carry `realized_status = "pending_phase5"` with empty realized columns,
so a deferred check is visible in the artifact rather than absent from it. The comparison machinery
is complete and exercised end to end on the taper tantrum; Phase 5 passes one flag.

*Factor moves are computed for all five, including post-2015.* A yield-curve or oil move carries no
information about which sector outperformed — it is the input side of the scenario, and the
Scenario Lab needs usable presets from Phase 2. That read of test-window macro is disclosed in
`RUN_LOG.md`.

**Accumulation rule.** Basis-point features sum across an episode's months; the oil return
compounds. Over the ten-month 2022 window the two differ materially and both look plausible in a
table.

**In-sample versus out-of-sample.** The taper tantrum falls *inside* the coefficients' fit window,
so it is the one episode here that is not an out-of-sample check. Output carries
`episode_in_fit_window` so the distinction cannot be lost in a table.

**A pre-registered expectation for Phase 5.** The 2022 hiking-cycle prediction ranks XLK *highest*,
because XLK's Δ2Y coefficient is positive on 1999–2015 (t = +2.72) — the wrong-sign era §17.3
documents. Phase 5 should be expected to find this episode's rank agreement poor, and finding it so
is evidence for §17.3's regime dependence rather than against the pipeline. Recorded here, before
the check is run, so it cannot be claimed afterwards.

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

**Sensitivity Model fit periods** *(v2.2)*. The Sensitivity Model is descriptive and produces no
strategy return, but it still respects the table above:

| Purpose | Fit period | Phase |
|---|---|---|
| Phase 0 descriptive fit (era comparison) | 1999–2010 (development) | 0 |
| **Phase 0 pipeline hard gate (§16.3)** | **1999–2015 (development + validation)** *(v2.4; was development only)* | **0** |
| **Scenario Lab / §20 headline coefficients** | **1999–2015 (development + validation)** | **2** |
| Optional full-sample descriptive refit, labeled as such | 1999–2025, the composite period name **`full_sample`** *(v2.10)* | 6 |

Fitting through 2015 uses every month §15 permits before the locked test window, so the discipline
holds exactly, and it gives the application usable coefficients from Phase 2 rather than leaving it
with nothing to serve until the end of the build.

**What else Phase 2 may and may not read** *(v2.6)*. Everything Phase 2 *estimates* runs on
1999–2015: the Scenario Lab fit, the correlation panel, the rolling coefficients, and the event
study, whose events are additionally required to have their `t+1` outcome month inside the window.
Two deliberate exceptions, both recorded:

| Reads 2016–2025? | What | Disposition |
|---|---|---|
| **Yes** | §13.2 stress-scenario **factor moves** — macro levels only | Computed in Phase 2. Carries no sector-performance information and the Scenario Lab needs the presets. Disclosed in `RUN_LOG.md`. |
| **No** | §13.2 **realized sector rotation** for the four post-2015 episodes | Withheld to Phase 5 as `realized_status = "pending_phase5"`. This is outcome data and §15 governs it. |

**Development is training data for the Forecast Model, not a held-out period** *(v2.7)*. The table
above reads as three disjoint windows, and for the Sensitivity Model it is: a fit on 1999–2010 sees
1999–2010 and nothing else. The Forecast Model is different, because §7.3 refits on a *trailing*
window. Every validation-month prediction is produced by a model trained on months reaching back
into the development period — a 120-month window standing at 2011-01 trains almost entirely on
development data. So:

- **Development months feed every validation-window training set.** Development is not held out from
  the Forecast Model in any sense; it is simply never used for *selection*.
- A development-period performance number for the Forecast Model is therefore **not** an independent
  check. It is reported for contrast — a configuration that behaves oppositely in the two eras is
  being ranked by noise, which is worth seeing — and nothing is ever chosen on it.
- The only window that is held out is **2016–2025**, and only until Phase 5.

This follows from §7.3 rather than changing anything, but §15's table does not say it, and "1999–2010
— explore data, verify transformations" invites the opposite reading.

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

**Status by phase** *(v2.5)*. Most of these are defined over machinery that does not exist until
Phases 3–4. Each item is either asserted or present as a skipped test naming the module that
unblocks it, so a pending protection is a visible work item rather than a silent hole. The suite
asserts its own status table is complete, so an item cannot be dropped unnoticed.

| Item | Status after Phase 1 | Form it takes |
|---|---|---|
| 1 | **asserted**, plus a pending clause | Rewriting all prices, or all macro, after T leaves every panel value at or before T bit-identical; and rewriting every month after a fit window leaves every fitted sensitivity coefficient identical. The prediction and portfolio-weight clauses await Phases 3 and 4. |
| 2 | **asserted** | The stored (μ, σ) are the fit window's own moments, not the full panel's, and `beta_standardized = beta_relative × σ_window`. Phase 3's rolling standardizer needs its own case. |
| 3 | **asserted as period isolation** | The Sensitivity Model is contemporaneous, so "training precedes prediction" has no subject yet; the Phase 1 analogue is that months outside the named period — before it as well as after — cannot reach the fit. Also asserts no pre-test window resolves past 2015 and the fixture cannot reach 2016. |
| 4, 5, 8 | **pending Phase 4** | `src/portfolio.py`, `src/costs.py`, `src/risk_decomposition.py`. |
| 6 | **asserted** | A macro hole wider than the lookback yields `NaN` and one logged exclusion, keeps its row, is never filled forward, and is dropped at estimation. |
| 7 | **asserted** | Matches the §5 formula by hand; unchanged by any return after t; *changed* by the return at t; `NaN` until the window is full; the panel's own columns reproduce the definition. |

### 16.2 Sanity tests (`tests/test_sanity.py`) — new

These catch entire categories of bugs that look-ahead tests miss:

1. **Shuffled-target test.** Randomly permute training targets. Out-of-sample performance must collapse to zero. If it doesn't, information is leaking through a path you haven't found.
2. **Random-ranking test.** Replace model rankings with random ones. Mean return must be ≈0 and cost drag must still be charged. If random rankings make money, the backtest engine has a bug.
3. **Zero-signal test.** Set all features to zero. Predictions must equal the intercept and rankings must be arbitrary but stable.
4. **Cost monotonicity.** Net return must be strictly decreasing in the cost parameter.
5. **Weight identity.** Long weights sum to +0.5, short to −0.5, absolute weights to 1.0, in every month — **for dollar-neutral breadths only**. *(v2.1: parameterize this by breadth. The `long-only-2` configuration in §12's grid is not dollar-neutral and must assert its own identity — long weights sum to 1.0, no shorts — rather than failing this one.)*

**Status by phase** *(v2.5)*. All five are defined over the backtest engine, so all five are pending
Phase 4. Item 1's logic does, however, apply to what Phase 1 has, and that version runs now:
permuting a sector's returns against the features must collapse the XLE-on-oil gate from t = +7.05
to insignificance. Item 3 likewise runs against the estimator — zeroed features must reduce the fit
to its intercept.

Three further sanity checks with no §16.2 counterpart were added in Phase 1, all aimed at the one
claim Phase 0 rests on — that XLE-on-oil reflects real month-by-month alignment rather than an
artifact of the fitting code. **A hard gate nothing can fail is not a gate.**

- **Scrambled alignment.** Permuting the feature block against returns must destroy the
  relationship; so must lagging every feature by one month. This is what a broken §4.3 anchor, a
  stale carry-forward, or a misjoined index would look like.
- **Specificity.** XLE must be the largest oil loading by coefficient magnitude, positive, and clear
  of the next sector — measured on the **coefficient**, not the t-statistic, because a t conflates
  effect size with residual volatility and other sectors have genuinely significant oil loadings
  (XLY at t = −3.5 is consumer discretionary hurt by fuel costs, which is economics). Signs must be
  heterogeneous across sectors: a broadcast or positional-join bug gives all nine the same loading
  and so cannot produce both.
- **Label integrity.** Swapping two sectors' return columns must move the oil loading with the data,
  proving the panel joins by label rather than by position.

The suite asserts its own status table is complete, so an item cannot be dropped unnoticed.

### 16.3 Sensitivity Model sign checks (`tests/test_expected_signs.py`)

*(v2.1: this section previously said "assert the §6.1 expected signs on the **full-sample**
contemporaneous regression." That was an error — a full-sample fit touches 2016–2025, which §15
reserves for a single look. It also asserted all five signs, including relationships not strong
enough to bear a hard gate.)*

Run the §6.1 checks on **development + validation (1999–2015)** *(v2.4; was development only)*,
using HC3 standard errors:

- **Hard gate, asserted:** XLE on oil return positive with |t| > 5; XLU on Δ2Y **and** ΔSlope both
  negative with a joint HC3 Wald **p < 0.05** *(v2.3, threshold corrected in v2.4)*. A failure
  blocks Phase 1 and means the data pipeline is broken.
- **Soft checks, computed and reported but never asserted:** XLF on ΔSlope, XLF on ΔCredit,
  XLK on Δ2Y. Record sign, coefficient, and t-statistic. A wrong sign is material for §17
  limitations, not a build blocker.

Tests run against `tests/fixtures/monthly_panel_1999_2015.csv`, a committed pre-test panel, so the
gate needs no network and **structurally cannot** read the test window — the file ends at
2015-12-31. Any test that contacts yfinance or FRED is marked `@pytest.mark.network` and
deselected by default. `test_gate_thresholds_are_conventional` asserts that no joint gate uses a
bar looser than p < 0.05, preventing the v2.3 threshold from drifting back.

---

## 17. Known limitations — document these, don't hide them

These belong in the Methodology page, the README, and the one-page summary.

### 17.1 GICS structural breaks inside the test window

- **September 2016:** real estate was removed from XLF into the new XLRE. Pre-2016 XLF contains REITs, which are highly rate-sensitive. The fitted rate sensitivity for financials is estimated partly on a different underlying asset than the one traded.
- **September 2018:** Alphabet, Meta, and the media names left XLK for the new XLC. Post-2018 XLK is materially more concentrated in software and semiconductors.

Rolling 60-month windows absorb these only slowly — a 2016 break contaminates training windows through 2021. **Required:** annotate both dates as vertical lines on every rolling-coefficient chart, and discuss in limitations.

**Where the annotation lives** *(v2.6)*. Both dates postdate everything Phase 2 may estimate on
(§15), so **no Phase 2 rolling window spans either break** — every `spans_gics_break` flag in
`outputs/rolling_sensitivity.csv` is `False`, because of the calendar rather than because the flag
is inert. The dates ship as `outputs/gics_breaks.csv` and the flag is per window and per ticker, so
a window is marked only for the ETF whose constituents actually changed. The logic is exercised
against synthetic windows that do straddle 2016-09 and 2018-09; without that, Phase 6 would inherit
an annotation nothing had ever seen fire.

### 17.2 The credit feature measures less than intended *(v2.3)*

The credit feature is the Baa − Aaa default spread — a **quality differential within investment
grade**, not a broad risk-appetite gauge. The high-yield OAS originally specified in §4.2 is
unavailable for this period because FRED serves only a rolling ~3-year window for ICE BofA
series. State plainly:

- Conclusions about "credit" are conclusions about investment-grade quality differentials.
- Over the 36-month window where both are observable, the two measures agree on the market-level
  effect and on defensive-sector direction, but agree on only 6 of 10 sector signs. The project
  **cannot** demonstrate that its credit conclusions would survive a high-yield measure.
- The Baa − Aaa spread has roughly one-fifth the monthly volatility of the HY OAS (5.2bp versus
  27.7bp), so it is a less sensitive instrument for detecting stress episodes.
- Reassuringly, the direction of the credit conclusions is unchanged under `BAA10Y` (sign
  agreement 10/10 across the full sample), so the result is not an artifact of this one
  construction.
- **It is not orthogonal to the rate features** *(v2.6)*. Monthly changes in Baa − Aaa correlate
  **−0.230** with Δ10Y over 1999–2015 (95% CI [−0.373, −0.079]) — not the +0.015 v2.3 quoted, which
  §4.2 now corrects. `BAA10Y` is about twice as contaminated at −0.524, so the choice between them
  is unaffected, but the feature block is not the clean decomposition v2.3 described. Practically:
  a §18.3 attribution chart splitting a month's move into "rates" and "credit" is splitting
  correlated quantities, and the split depends on the regression's conditioning rather than being a
  property of the world. Report the contributions; do not describe them as independent channels.
  Baa − Aaa also correlates **−0.337** with the oil return over the same window, so "credit" and
  "oil" are not independent either.

### 17.3 Sensitivities are regime-dependent *(v2.3)*

Phase 0 measured XLK's Δ2Y coefficient at **+2.11% per 50bp (t = +2.63)** over 1999–2010 —
significantly the *opposite* of the expected sign — versus **−1.22% (t = −2.10)** over 2016–2025.
The development period contains the dot-com collapse and the financial crisis, in both of which
the Federal Reserve cut aggressively while technology fell hard, so the growth channel dominated
the discount-rate channel. The textbook duration sign appears only in the later regime.

This is direct evidence that a single full-sample sensitivity estimate can carry the wrong sign
for a given era, and it is the strongest argument for the rolling coefficient estimates of Phase 2
and for the GICS-break annotations of §17.1.

**Phase 2 generalizes this from one sector to the whole feature set** *(v2.6)*. Across 144 rolling
60-month windows on 1999–2015, **only 4 of 36 sector × feature coefficient paths hold a single sign
throughout**:

| Path | Sign | Median (raw units) |
|---|---|---|
| XLE on oil return | positive | +0.283 per unit oil return |
| XLU on ΔSlope | negative | −0.000742 per bp |
| XLP on Δ2Y | negative | −0.000350 per bp |
| XLV on Δ2Y | negative | −0.000287 per bp |

The other 32 change sign at some point. Two things follow. First, **regime dependence is a property
of this feature set, not an XLK anecdote** — any single-number sensitivity is an average over
regimes that disagree, and the Scenario Lab must say so. Second, three of the four survivors are the
relationships §6.1 chose to gate on (XLE on oil; XLU on the long end of the curve) or their nearest
corroborator (XLP, the other classic bond proxy, named in v2.3's epistemic note). The gate design
was fixed before these paths were computed, so their agreement is independent support for it.

XLK's own path is stable *within* this window and positive throughout: +3.1% per 50bp on windows
ending 2004–2005, +0.6% by 2015, with the interval excluding zero in 62 of 144 windows and negative
in none of them. The textbook duration sign never appears before 2016. Whatever produces it is a
post-2015 phenomenon, which is also when XLK's constituents change (§17.1) — two candidate
explanations that this project cannot separate.

### 17.4 Other limitations to state

- **Small sample.** ~115 test months is low power; see §11.1.
- **Regime dependence.** The test period is dominated by one long bull market plus one violent crash.
- **Single-country, single-asset-class.** No international or cross-asset evidence.
- **Linear specification.** Relationships may be non-linear or state-dependent; not tested.
- **No transaction slippage modeling** beyond a flat spread assumption.
- **Survivorship-free but not point-in-time.** Sector definitions are current-vintage; historical GICS classifications are not reconstructed.
- **Borrow availability assumed.** Modeled at a flat rate; short availability is assumed and never constrained.

---

### 17.5 Historical-analysis limitations *(v2.6)*

Specific to what Phase 2 produced. All of these belong in the Methodology page next to the exhibits
they qualify.

- **The event study runs 72 uncorrected cells** — eight categories × nine sectors — with no
  multiple-comparison adjustment. At a 5% level roughly 4 would be expected to exclude zero by
  chance; 21 do. That is more than chance, but no individual cell should be quoted as a discovery,
  and none is the basis of any claim in this project. The pattern worth reporting is the one that
  repeats across categories, not the extremes of the list.
- **Two categories have too few events to support any statistic.** The rate-move deciles contain 5
  and 4 months (§13.1). Their intervals are computed and reported because the alternative is a bare
  point estimate, but 4 observations bound nothing.
- **Bootstrap blocks are approximate on a scattered subset.** §11.2's expected-length-6 blocks
  assume consecutive rows are consecutive months. Event months are not contiguous, so the blocks
  capture dependence only to the extent that extreme macro months cluster in time — which they do,
  but partially. The intervals are honest and slightly optimistic.
- **The taper tantrum check is in-sample.** It is the only §13.2 episode computable before Phase 5
  and it lies inside the coefficients' fit window. Its agreement (Spearman ρ = +0.43, p = 0.24,
  sign agreement 5/9) is not out-of-sample evidence and is not offered as any.
- **Rolling coefficients stop in 2015.** Every window ends before both GICS breaks and before the
  test period, so the chart Phase 2 produces cannot show what §17.1 warns about. Phase 6's
  full-sample descriptive refit is where that becomes visible.
- **The feature block is correlated.** See §17.2: Δ2Y with ΔSlope at −0.25, credit with oil at
  −0.34, credit with Δ10Y at −0.23. The regression handles this correctly, but a
  feature-contribution chart is apportioning shared variance by conditioning, not measuring
  independent channels.

### 17.6 The pooled variant carries no macro information *(v2.7)*

A third of the §7.4 selection grid is the pooled panel model of §6.4, and on this feature set it
**cannot rank sectors on macro at all**. The argument is structural, not empirical:

1. Δ2Y, ΔSlope, ΔCredit and OilRet are **sector-invariant** — one value per month, shared by all
   nine sectors.
2. A pooled model estimates **one shared coefficient** per feature.
3. So each macro feature contributes the *same* number to all nine of a month's predictions, and a
   constant added to every element of a list cannot reorder it.

Cross-sectional demeaning (§6.4) does not create this and does not fix it; it makes it legible, by
sending the four macro columns to exactly zero. The pooled model's rankings come from momentum,
which varies across sectors, and from sector fixed effects, which are a constant per sector. The
per-sector models of §6.2 escape this only because they fit **nine different** coefficient vectors,
so the same Δ2Y move implies different responses for different sectors.

Consequences to state wherever a pooled result is quoted:

- The pooled variant is best read as **momentum plus sector fixed effects**, and §14's
  momentum-only baseline is its natural comparison rather than the per-sector macro models.
- Its §18.3 attribution chart shows **exactly zero** contribution from all four macro features. That
  is the model being reported honestly, not a broken chart.
- If the pooled variant wins the §7.4 selection, the correct reading is *"a momentum ranker beat the
  macro models"*, which is §14's stated expectation and §23's first fully credible outcome — not
  *"pooling the macro information helped"*.
- The repair, were one wanted, is **sector-interacted** macro coefficients estimated under a shared
  ridge penalty — partial pooling that keeps cross-sectional differentiation while shrinking toward
  a common response. That is a different model and a fourth grid cell, so it is a design change and
  is **not** made here.

### 17.7 Phase 3 limitations *(v2.7)*

Specific to the Forecast Model and the §7.4 selection. All of these belong on the Methodology page
next to the exhibits they qualify, and the first two govern how much the selected configuration is
worth.

- **The §7.4 selection is ranking noise, and it can be shown.** Across the twelve configurations,
  the rank correlation between development-period and validation-period Sharpe is **−0.224** — the
  configurations that did well in one era did slightly *worse* in the other. The winner
  (`ridge_36`, validation Sharpe **+0.836**) has a development-period Sharpe of **−0.147**. §7.4
  requires one specification to carry into the locked test, so one is carried; nothing about that
  choice should be read as evidence that it is the best of the twelve.
- **The winner's interval is not a significance statement about the winner.** It is the maximum of
  twelve noisy estimates, so its point estimate is biased upward and the percentile bootstrap
  around it does not correct for the selection. Nine of the twelve configurations have intervals
  that overlap the winner's.
- **The winner's validation result is concentrated in five months.** Its annualized Sharpe is
  **+0.836** over all 60 validation months and **+0.140** over the 55 that remain when the five
  largest-magnitude months are removed. The median monthly spread is +0.0022 against a mean of
  +0.0038, and 34 of 60 months are positive. §11.4 asks this question of the test period; it is
  worth asking of the selection too, and the answer weakens it.
- **The ridge penalty is at the ceiling of §7.2's grid more than half the time.** `RidgeCV` selects
  α = 1000 — the top of `np.logspace(-2, 3, 20)` — in **53%** of the selected configuration's fits,
  and the median selected α is the ceiling. Generalized cross-validation wants more shrinkage than
  the grid offers. The straightforward reading is the estimator reporting that the features carry
  very little, which is §6.2's stated expectation; the competing reading is that the grid is too
  narrow. **The grid is a locked parameter and was not widened**, because widening it after seeing
  which way it binds is the §2.4 problem. It is recorded here as an open question for whoever
  revisits §7.2.
- **The model forecasts a small fraction of what it aims at.** The selected configuration's
  predictions have a standard deviation of 0.0090 against 0.0313 for the relative returns they
  predict. This is what §6.2 predicts and is not a defect, but it means a prediction should never
  be quoted as a point forecast of next month's return.
- **The pooled variant carries no macro information** — see §17.6. Four of the twelve
  configurations are momentum-plus-fixed-effects rankers.
- **The selection criterion is gross of costs**, so it is blind to turnover, which ranges from 0.17
  to 1.33 per month across the twelve. The cost-adjusted diagnostic agrees with the gross criterion
  on this data, so nothing was decided by the omission — but that is an observed fact about this
  run, not a property of the method.
- **Squared error is not comparable across the pooled/per-sector split** (§6.4, v2.7), so no RMSE
  or R² figure is used to compare the two families. Only ranking statistics are.

### 17.8 Phase 4 limitations *(v2.8)*

Specific to the backtest, the cost model and the decompositions. All of these are pre-test numbers
(1999–2015); Phase 5 re-runs the same machinery once on 2016–2025.

- **The §7.4 selection is not distinguishable from noise, and §12.1 now says so with a number.**
  Under a null of no timing skill anywhere in the grid, *best-of-twelve* produces a median
  validation Sharpe of **+0.442**, a 90th percentile of **+0.867** and a maximum of **+1.428** over
  500 draws. The observed selected Sharpe of **+0.836** sits at the **88th percentile** of that null
  — **empirical p = 0.116**. **93%** of null draws produce a *positive* best-of-twelve Sharpe. The
  correct reading is that the §7.4 procedure returned a number pure noise beats about one time in
  nine. This is a statement about the *procedure*, not a prediction about the locked configuration's
  out-of-sample behaviour.
- **Costs consume most of the gross result.** On the pre-test window the locked configuration earns
  **+0.86%/yr gross** and **+0.20%/yr net**: §9's trading and borrow charges take **0.66%/yr**, or
  77% of the gross. At `c = 10bp` — one step up §9.1's own sweep — the net return is **negative**.
  A result that survives only at the lowest cost assumption in its own sweep is not a robust result.
- **Two baselines beat the model.** §14's historical-average baseline (Sharpe **+0.055**) and the
  equal-weight long-only alternative (**+0.499**, funded basis) both outscore the locked
  configuration's **+0.026**. §14's stated bar — beat momentum-only by a margin exceeding the noise
  — is cleared only because momentum-only is itself *negative* (**−0.219**) over this window, which
  is a fact about the window rather than evidence for the model.
- **Alpha is indistinguishable from zero, and negative once momentum is controlled for.** Against
  the market alone, **+0.95%/yr (t = 0.63)**. Against market + momentum, **−0.29%/yr (t = −0.20)**,
  with R² rising from **0.035 to 0.306**. §10.3's own instruction applies: *if alpha vanishes once
  momentum is included, the honest conclusion is that the macro variables contribute nothing beyond
  the momentum signal.* That is the conclusion.
- **The book is market-neutral in practice on this window, so §10.1's warning does not bite here.**
  Realized beta **−0.097**, inside §10.2's ±0.2 band; hedging moves the Sharpe from **+0.094 to
  +0.316** rather than collapsing it. §10.1's scenario — a disguised long-tech position — is a
  *test-window* risk, because that is where the sustained bull market and the sector-tilt exposure
  coincide. Phase 5 is where this check earns its place.
- **The result is carried by 2008–2009.** The five largest-magnitude months are all in that window,
  and removing them turns a Sharpe of **+0.026** into **−0.026**. Excluding calendar 2008 entirely
  gives **+0.063**. §11.4 asks this of 2020 on the test window; asked of the pre-test window, the
  answer is that a near-zero result is a near-zero result either way.
- **§12's 192 configurations share only 71 months.** The common window is set by the longest
  training window crossed with the longest momentum lookback, so the pre-test dispersion exhibit
  rests on six years. The locked configuration's Sharpe *on those 71 months* is **+0.512** — not the
  **+0.026** it scores over its own 164 — and the two must never be quoted as the same number. This
  does not bind on the test window, where every configuration has ample history.
- **The specification distribution straddles zero.** Median Sharpe **−0.170**, IQR **1.011**, only
  **45.8%** of configurations positive and **27.6%** with positive alpha. §12's own interpretation
  rule applies verbatim: the strategy's performance is not robust to specification choices.
- **The ablations are five uncorrected comparisons.** Only removing Δ2Y produces a Sharpe change
  whose interval excludes zero (**−0.215 [−0.494, −0.006]**), and at a 5% level roughly one in five
  such comparisons would be expected to do that by chance. No individual ablation should be quoted
  as a discovery, and none is the basis of any claim here.
- **The factor alignment is approximate.** French's calendar months against §4.3's last-SPY-trading-
  day anchors — see v2.8 item 3. The residual mismatch is at most one session and is not corrected.

### 17.9 Phase 5 limitations *(v2.9)*

The locked test run, 2016-01 → 2025-12, 120 months, evaluated once. These are the out-of-sample
numbers; every figure in §17.8 is a pre-test number and the two are not interchangeable.

- **The strategy lost money out of sample, and the loss is not distinguishable from zero either.**
  Net **−1.15%/yr**, Sharpe **−0.128 (95% CI −0.737 to +0.557)** over 120 months. §10.2's rule cuts
  both ways: an interval this wide around a negative point estimate means the honest statement is
  *no detectable edge*, not *a detectable disadvantage*. Hit rate is exactly **0.500 [0.408, 0.592]**
  and mean Spearman IC is **+0.019**, positive in half the months.
- **The gross result was already negative, so this is not a cost story.** Gross **−0.42%/yr** before
  §9's charges; the 0.73%/yr drag deepened a loss rather than consuming a gain. This differs from
  the pre-test window, where costs took 77% of a positive gross number. Reporting it as "costs ate
  the edge" would be more flattering than the data supports.
- **Three of six §14 baselines beat the model, and §14's stated bar fails in substance.** `ols`
  (−0.007), `macro_only` (−0.104) and `equal_weight_long_only` (+0.731, funded) all outscore
  `ridge_36` (−0.128). The model nominally clears momentum-only (−0.187) and historical-average
  (−0.219), but from *below zero*, and by margins far inside the noise — the same technicality
  §17.8 flagged pre-test, now with both series negative. §14's requirement is to beat momentum-only
  "by a margin exceeding the noise", and −0.128 against −0.187 on 120 months does not.
- **§10.1's beta warning did not bite, and this is a pre-registered miss.** `RUN_LOG.md`'s Phase 5
  pre-registration predicted realized beta would move and possibly exit ±0.2, with the hedged
  variant as the informative exhibit. Measured beta is **+0.099**, inside the band; hedging moved the
  Sharpe from **−0.231 to −0.405**, i.e. the small positive beta was a mild *help* in a rising
  market, not a disguised long position. §10.1's specific scenario — long tech, short utilities,
  hidden market exposure — did not materialize on either window this project measured. The
  decomposition still earned its place: it is what allows that sentence to be asserted rather than
  assumed.
- **Alpha is negative at every rung and significant at none.** Market only **−2.63%/yr (t = −0.79)**;
  market + momentum **−3.75%/yr (t = −1.18)**, R² rising 0.028 → 0.211; market + momentum + size +
  value **−3.89%/yr (t = −1.45)**. §10.3's pre-written conclusion — *if alpha vanishes once momentum
  is included, the macro variables contribute nothing beyond the momentum signal* — holds on the
  test window as it did pre-test, with the added detail that there was no positive alpha to vanish.
- **§11.4's question inverts on this window: removing 2020 makes the result worse.** Sharpe −0.128
  on all 120 months, **−0.389 excluding calendar 2020**, +0.146 excluding the five
  largest-magnitude months. The five are **2021-02, 2022-01, 2022-10, 2016-11, 2020-11** — the
  reflation and hiking-cycle rotations, not the COVID crash. §11.4 was written expecting 2020 to
  dominate; on the measured data it does not, and the concentration that exists is in 2021–2022.
- **§12's dispersion is tighter than pre-test and centred slightly negative.** Median Sharpe
  **−0.041**, IQR **0.565**, **44.3%** of 192 configurations positive, **13.0%** with positive alpha
  (against 27.6% pre-test). All 192 share all 120 months here, so §17.8's 71-month caveat does not
  apply. The locked configuration sits at the **32nd percentile of its own grid** — §12's
  interpretation rule applies verbatim, and it now applies to a distribution that mostly does not
  make money.
- **No ablation interval excludes zero, and two features have the wrong sign.** Removing Δ2Y
  (+0.008) and removing momentum (+0.025) both nominally *improve* the Sharpe. Five uncorrected
  comparisons, every interval spanning zero; nothing here is a finding in either direction.
- **The §13.2 scenario check is the one exhibit that came out positive, and it is the weakest
  powered.** Four of five episodes show positive rank agreement — Q4 2018 **ρ = +0.800 (p = 0.010)**,
  COVID +0.567, taper tantrum +0.433, 2023 banking stress +0.067 — and the 2022 hiking cycle is
  negative at **−0.167**, exactly as the 2026-07-31 `RUN_LOG.md` entry pre-registered from XLK's
  wrong-sign Δ2Y coefficient. But nine sectors give a rank correlation a standard error near 0.35,
  these are five uncorrected tests, and one of the five (taper tantrum) is inside the coefficients'
  own fit window. The pattern is consistent with §0's thesis — contemporaneous sensitivity is real
  while prediction is not — and it is **weak** evidence for it, not proof.
- **Two sectors were structurally redefined inside the evaluated window** (§17.1): XLF lost real
  estate 2016-09 and XLK lost Google/Meta/media 2018-09. The panel treats each ticker as one
  continuous series across both breaks.
- **One window, one look, and it does not generalize on its own.** 120 months of a single decade,
  dominated by one extended bull market, one pandemic crash and one hiking cycle. §11.1's arithmetic
  governs: the standard error on an annualized Sharpe here is ≈0.32, which is why every number above
  carries an interval and why none of them supports a directional claim.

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

**Page 2 — Scenario Lab.** Sliders for Δ2Y, Δ10Y (slope computed automatically and displayed), ΔCredit, oil return. Named stress presets from §13.2. **Uses the Sensitivity Model**, with a persistent banner stating so and linking to the explanation in §6.3. Shows updated sensitivities, ranking, feature-contribution charts, and difference from baseline.

> **No momentum control** *(v2.10)*. This page listed "momentum controls (current / zero / custom)"
> through v2.9, which contradicts §6.1, §6.3 and CLAUDE.md: the Sensitivity Model is
> contemporaneous and **has no momentum term**. There is no coefficient for such a slider to
> multiply against, and the only way to make one do anything is to reach for the Forecast Model's
> momentum beta — the exact mixing the two-model architecture exists to prevent. Enforced at load
> time: `src/scenario_lab.py` refuses any artifact carrying a feature whose name contains "mom",
> and refuses any not tagged `purpose = scenario_lab`.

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
├── CLAUDE.md                      # Agent working rules; points here as source of truth
├── SUMMARY.md                     # Extended plain-English writeup
├── RUN_LOG.md                     # Every locked-test evaluation, dated
├── requirements.txt
├── pytest.ini                     # Registers the `network` marker, deselected by default
├── config.yaml                    # No secrets
├── app.py                         # Streamlit entry point (v2.10)
├── app_pages/                     # The six §18.2 pages; NOT `pages/`, which
│   │                              # would trigger Streamlit's own navigation
│   ├── theme.py                   # Validated palette + figure helpers
│   ├── components.py              # Model banner, window selector, caveat block
│   └── page1_…page6_*.py
├── .streamlit/
│   └── config.toml                # Pins the light theme the palette validates against
├── data/
│   ├── raw/                       # Immutable dated snapshots (gitignored)
│   │   └── MANIFEST.csv           # Tracked: filename, SHA256, rows, range, pull time
│   └── processed/
├── notebooks/
│   ├── 00_sensitivity_model.ipynb # Phase 0
│   ├── 01_data_validation.ipynb
│   ├── 02_event_studies.ipynb
│   ├── 03_model_selection.ipynb
│   └── 04_backtest.ipynb
├── scripts/
│   ├── fetch_data.py              # Only module permitted to hit the network
│   ├── make_fixture.py            # Builds the dev-period test fixture
│   ├── run_phase0.py
│   ├── run_phase2.py              # Historical analysis + Scenario Lab fit (v2.6)
│   ├── run_phase3.py              # Forecast model grid + §7.4 selection (v2.7)
│   ├── run_phase4.py              # Backtest, costs, risk decomposition (v2.8)
│   ├── run_selection_null.py      # §12.1 permutation null, ~16 min (v2.8)
│   ├── run_phase5.py              # THE locked test run, 2016-2025 (v2.9)
│   └── run_phase6.py              # Current-market + descriptive refits (v2.10)
├── src/
│   ├── config.py                  # Config load; FRED key from env only
│   ├── data_loader.py             # Snapshots incl. FF factors (v2.5, v2.8)
│   ├── data_validation.py
│   ├── pipeline.py                # The one validated build path (v2.5)
│   ├── features.py                # Incl. §5 Feature 5 momentum (v2.5)
│   ├── sensitivity_model.py       # Contemporaneous
│   ├── forecast_model.py          # Lagged; walk-forward OLS/Ridge/pooled (v2.7)
│   ├── historical_analysis.py     # Correlations, rolling §6.1 fits (v2.6)
│   ├── event_study.py             # §13.1, expanding-window percentiles (v2.6)
│   ├── stress_scenarios.py        # §13.2 named episodes (v2.6)
│   ├── ranking.py                 # §8 ranks, spread, IC, §7.4 selection (v2.7)
│   ├── portfolio.py               # §8 weights through time, by breadth (v2.8)
│   ├── costs.py                   # §9 trading, borrow, collateral (v2.8)
│   ├── backtest.py                # Engine + §14 baselines (v2.8)
│   ├── attribution.py
│   ├── risk_decomposition.py      # §10 beta/alpha, hedged variant (v2.8)
│   ├── specification.py           # §12, §12.1, §11.5 exhibits (v2.8)
│   ├── scenario_lab.py            # §18.1's single forward pass (v2.10)
│   ├── app_data.py                # Cached artifact loaders, app only (v2.10)
│   └── metrics.py                 # Includes bootstrap_ci
├── tests/
│   ├── fixtures/
│   │   └── monthly_panel_1999_2015.csv   # Development + validation; tracked (v2.4)
│   ├── test_data_alignment.py
│   ├── test_features.py
│   ├── test_no_lookahead.py
│   ├── test_sanity.py
│   ├── test_expected_signs.py
│   ├── test_historical_analysis.py # Correlations, rolling fits, GICS flags (v2.6)
│   ├── test_event_study.py         # Expanding percentiles, event boundaries (v2.6)
│   ├── test_stress_scenarios.py    # §13.2 presets and the §15 gate (v2.6)
│   ├── test_forecast_model.py      # Walk-forward, RidgeCV, pooled (v2.7)
│   ├── test_ranking.py             # §8 ranks and §7.4 selection (v2.7)
│   ├── test_portfolio_weights.py   # §8, §16.2 item 5 (v2.8)
│   ├── test_costs.py               # §9, §16.2 item 4 (v2.8)
│   ├── test_backtest.py            # Engine, §14 baselines (v2.8)
│   ├── test_risk_decomposition.py  # §10, §16.1 item 8 (v2.8)
│   ├── test_specification.py       # §12, §12.1, §11.5 (v2.8)
│   └── test_app.py                 # §18.1 separation, §6.1 guards (v2.10)
└── outputs/
    ├── predictions.csv                     # Phase 3: locked config, walk-forward
    ├── forecast_rankings.csv               # §8 ranks, predicted vs realized (v2.7)
    ├── forecast_attribution.csv            # §18.3, Forecast Model (v2.7)
    ├── model_selection.csv                 # §7.4 twelve configurations (v2.7)
    ├── model_selection_spreads.csv         # per-config monthly spreads (v2.7)
    ├── portfolio_returns.csv
    ├── coefficient_history.csv
    ├── sensitivity_coefficients.csv        # Phase 0: descriptive + gate fits
    ├── scenario_lab_coefficients.csv       # Phase 2: what the app serves (v2.6)
    ├── scenario_lab_fit_summary.csv        # (v2.6)
    ├── correlations.csv                    # (v2.6)
    ├── rolling_sensitivity.csv             # (v2.6)
    ├── rolling_sensitivity_windows.csv     # (v2.6)
    ├── gics_breaks.csv                     # §17.1 annotation dates (v2.6)
    ├── event_studies.csv
    ├── event_labels.csv                    # Which months, and why (v2.6)
    ├── stress_scenario_moves.csv           # (v2.6)
    ├── stress_scenario_rotation.csv        # (v2.6)
    ├── stress_scenario_comparison.csv      # (v2.6)
    ├── risk_decomposition.csv              # §10, single- and multi-factor
    ├── rolling_beta.csv                    # §10.4 (v2.8)
    ├── factor_exposures.csv                # §10.3 (v2.8)
    ├── baselines.csv                       # §14 (v2.8)
    ├── cost_summary.csv                    # §9 decomposed (v2.8)
    ├── ablations.csv                       # §11.5 (v2.8)
    ├── specification_distribution.csv      # §12, 192 configurations
    ├── selection_null.csv                  # §12.1 permutation null (v2.8)
    ├── random_ranking_distribution.csv     # §14's null, 1,000 seeds (v2.8)
    ├── hedged_variant.csv                  # §10.5 (v2.8)
    ├── locked_configuration_caveats.csv    # v2.8 item 8
    ├── performance_summary.csv
    ├── test_window/                        # Phase 5, the locked run (v2.9)
    ├── phase6/                             # Phase 6, app-only artifacts (v2.10)
    │   ├── current_market.csv              # §18.2 Page 1, incl. 2026 (§15)
    │   ├── current_momentum.csv
    │   ├── current_predictions.csv         # Live forward ranking; no `realized`
    │   ├── current_attribution.csv         # §18.3, Forecast Model
    │   ├── sensitivity_full_sample.csv     # §21 descriptive refit, labeled
    │   ├── rolling_sensitivity_full.csv    # Where §17.1's flag finally fires
    │   └── phase6_provenance.json
    └── figures/
```

> **Two coefficient files, one regression** *(v2.6)*. `sensitivity_coefficients.csv` is Phase 0's
> output and carries both the descriptive (1999–2010) and gate (1999–2015) fits, tagged by
> `fit_period`. `scenario_lab_coefficients.csv` is what the application reads and carries the
> 1999–2015 fit tagged `purpose = scenario_lab`. Under §15 the gate window and the Scenario Lab
> window are the same, so those rows are the same regression — asserted in
> `tests/test_expected_signs.py` so the two cannot silently diverge. Keeping them in separate files
> means the app never depends on a Phase 0 artifact, and a future change to either window shows up
> as a test failure rather than as a quietly different number in the interface.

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
Load ETF and macro data, build features over the full history, validate, then run the contemporaneous regression **on the development period 1999–2010 only** and verify the §6.1 tiered checks. This takes a few hours and validates the entire data pipeline before any forecasting work. If XLE's oil coefficient is not strongly positive, there is a data bug — fix it now rather than discovering it inside a null backtest result. *(v2.1: was "full-sample"; see §16.3.)*

**Phase 1 — Data pipeline hardening.** Snapshotting, month-end alignment, validation gates, feature construction, lag tests, sanity tests.

**Phase 2 — Historical analysis.** Correlations, event studies with expanding-window percentiles, rolling contemporaneous coefficients with GICS break annotations, named stress scenarios. **Also fit the 1999–2015 Sensitivity Model that the Scenario Lab and §20 consume** *(v2.2)*.

**Phase 3 — Forecast model.** Rolling OLS, rolling Ridge with in-window `RidgeCV`, pooled panel variant, validation-period selection across 12 configurations, sector rankings, prediction attribution. *(v2.7: the selection criterion is stated in §7.4 and was fixed before the selection was run; the pooled variant's structural limitation is §17.6. Phase 3 estimates nothing on 2016–2025 — walk-forward predictions stop at 2015-12 and `walk_forward` refuses later target months unless a caller opts in, which Phase 5 does and Phase 3 does not.)*

**Phase 4 — Backtest and risk decomposition.** Portfolio construction, full cost model, all baselines, bootstrap confidence intervals, beta/alpha decomposition, hedged variant, ablations, specification-uncertainty distribution. *(v2.8: all of it on the **pre-test window 1999–2015**. §21 assigns this work to Phase 4 and §15 reserves 2016–2025 for Phase 5, so the machinery is built and exercised on months §15 permits and Phase 5 changes one argument — the same resolution v2.6 gave §13.2. Adds §12.1's permutation null for the selection procedure.)*

**Phase 5 — Locked test run.** Run 2016–2025 once. Log it in `RUN_LOG.md`. Write the one-page summary from the actual numbers.

**Phase 6 — Application.** Build the six Streamlit pages against precomputed artifacts. Optionally add a full-sample descriptive Sensitivity Model refit here, clearly labeled as such and never presented as out-of-sample *(v2.2)*.

> **Do not begin with the interface.** A polished front end cannot compensate for an incorrect backtest, and building the UI first creates pressure to keep a result that should be discarded.

---

## 22. Resume claim format

Only actual measured results. Lead with methodology and honesty, not performance.

- Built a walk-forward sector-rotation research platform processing **[N] monthly observations** across nine sector ETFs and four macroeconomic series, with an automated test suite verifying that modifying future prices cannot alter any prior prediction.
- Estimated sector-level macro sensitivities via rolling regressions, quantifying energy's oil beta at **[X]** and utilities' rate sensitivity at **[X]** per 50bp.
- Produced **[N] out-of-sample monthly rankings** with **[X]% top-vs-bottom accuracy (95% CI [a, b])**.
- Measured **[X] Sharpe ratio (95% CI [a, b])** after trading and borrowing costs; decomposition showed realized market beta of **[X]**, with alpha of **[X]%/yr (t = [X])** after controlling for market and momentum factors.
- Quantified specification uncertainty across **192 model configurations**, with **[X]%** producing positive out-of-sample returns.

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
> The result was [X]. What I think matters more than the number is the verification around it. The strategy is dollar-neutral but not beta-neutral — long tech and short utilities carries real market exposure — so I decomposed returns into beta and alpha and reported alpha against market and momentum factors. I reported everything with bootstrap confidence intervals, because 115 months gives a standard error on Sharpe of about 0.32. And I ran all 192 model configurations to show how much the result depends on specification choices rather than presenting a single tuned number.
>
> The honest summary is that macro variables describe sector behavior well and predict it [weakly / not at all], which is roughly what efficient-markets reasoning would lead you to expect.
