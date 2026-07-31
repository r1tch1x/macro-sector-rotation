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
| Optional full-sample descriptive refit, labeled as such | 1999–present | 6 |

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
├── CLAUDE.md                      # Agent working rules; points here as source of truth
├── SUMMARY.md                     # Extended plain-English writeup
├── RUN_LOG.md                     # Every locked-test evaluation, dated
├── requirements.txt
├── pytest.ini                     # Registers the `network` marker, deselected by default
├── config.yaml                    # No secrets
├── app.py
├── data/
│   ├── raw/                       # Immutable dated snapshots (gitignored)
│   │   └── MANIFEST.csv           # Tracked: filename, SHA256, rows, range, pull time
│   └── processed/
├── notebooks/
│   ├── 00_sensitivity_model.ipynb # Phase 0
│   ├── 01_data_validation.ipynb
│   ├── 02_event_studies.ipynb
│   └── 03_model_selection.ipynb
├── scripts/
│   ├── fetch_data.py              # Only module permitted to hit the network
│   ├── make_fixture.py            # Builds the dev-period test fixture
│   ├── run_phase0.py
│   ├── run_phase2.py              # Historical analysis + Scenario Lab fit (v2.6)
│   └── run_research.py            # Precomputes everything in outputs/
├── src/
│   ├── config.py                  # Config load; FRED key from env only
│   ├── data_loader.py             # Snapshots; SHA256 verified on read (v2.5)
│   ├── data_validation.py
│   ├── pipeline.py                # The one validated build path (v2.5)
│   ├── features.py                # Incl. §5 Feature 5 momentum (v2.5)
│   ├── sensitivity_model.py       # Contemporaneous
│   ├── forecast_model.py          # Lagged
│   ├── historical_analysis.py     # Correlations, rolling §6.1 fits (v2.6)
│   ├── event_study.py             # §13.1, expanding-window percentiles (v2.6)
│   ├── stress_scenarios.py        # §13.2 named episodes (v2.6)
│   ├── ranking.py
│   ├── portfolio.py
│   ├── costs.py
│   ├── backtest.py
│   ├── attribution.py
│   ├── risk_decomposition.py      # Beta/alpha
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
│   ├── test_portfolio_weights.py
│   └── test_costs.py
└── outputs/
    ├── predictions.csv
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
    ├── risk_decomposition.csv
    ├── specification_distribution.csv
    ├── performance_summary.csv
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

**Phase 3 — Forecast model.** Rolling OLS, rolling Ridge with in-window `RidgeCV`, pooled panel variant, validation-period selection across 12 configurations, sector rankings, prediction attribution.

**Phase 4 — Backtest and risk decomposition.** Portfolio construction, full cost model, all baselines, bootstrap confidence intervals, beta/alpha decomposition, hedged variant, ablations, specification-uncertainty distribution.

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
