# Run log

Every evaluation that touches the locked test window (2016–2025) is recorded here,
including repeat looks and including evaluations that were not the headline backtest
(DESIGN.md §15). A disclosed look is fine; a silent one is not.

---

## 2026-07-30 — Phase 0 diagnostic, sensitivity model only

**Commit at time of run:** `7ba534b` (working tree dirty; Phase 0 source not yet committed)
**Data snapshots:** `prices_20260730.parquet`, `macro_20260730.parquet`
**Touched the test window:** yes — disclosed below.

Phase 0 itself fits the **development period only** (1999-02 → 2010-12, n=143) and its
artifacts in `outputs/` contain no test-window estimation.

However, when the XLU hard gate failed, the §6.1 diagnostic protocol ("re-check under the
(Δ2Y, Δ10Y) parameterization and on absolute returns") was run across all four periods,
including 2016–2025. That is a look at the locked window and is recorded here for that reason.

What was estimated on 2016–2025:

- Contemporaneous **sensitivity** regressions of `rrel_XLU`, `r_XLU`, `rrel_XLK`, and `r_SPY`
  on the macro features, under both the (Δ2Y, ΔSlope) and (Δ2Y, Δ10Y) parameterizations.

What was **not** done:

- No forecast model, no ranking, no portfolio, no backtest, no cost model, no metric that
  enters any performance claim. Nothing was selected or tuned using these numbers.

Assessment of contamination risk: **low but non-zero.** The observed test-window facts
(XLU's relative Δ2Y coefficient is −0.000148 with t=−0.69; XLK's is −0.000243 with t=−2.10)
are now known to the author and could in principle influence later specification choices.
They were used only to establish that XLU's sign is stable across every period, which is
evidence about the pipeline rather than about strategy performance.

---

## 2026-07-30 — Credit spread robustness check (v2.3 change #2)

**Commit at time of run:** `7ba534b` (working tree dirty)
**Data snapshots:** `prices_20260730.parquet`, `macro_20260730.parquet`
**Touched the test window:** yes — the overlap window is 2023-08 → 2026-07, inside and beyond it.

The ICE BofA HY OAS exists on FRED only from 2023-07-31, so the §4.2 robustness check comparing it
against the Baa − Aaa spread can only run on months that fall inside the locked test window. Run
via `credit_robustness()` in `src/sensitivity_model.py`; output in `outputs/credit_robustness.csv`.

What was estimated: contemporaneous **sensitivity** credit coefficients for nine sectors plus SPY,
under each candidate spread. Result: HY OAS agrees with Baa − Aaa on 6/10 signs over 36 months;
`BAA10Y` agrees 10/10 over the full 330 months.

What was **not** done: no forecast model, ranking, portfolio, backtest, or performance metric.

Assessment of contamination risk: **low.** The check compares two *measurement instruments*
against each other and produces no information about strategy profitability. It did, however,
confirm the choice of a feature that the Forecast Model will also consume — disclosed for that
reason.

---

## 2026-07-30 — Gate threshold corrected (v2.4). No new test-window access.

The XLU joint gate was briefly set at p < 0.10, which was the level the 143-month development
window required to pass — a threshold chosen after seeing the result. Corrected: the gate now
requires a conventional **p < 0.05** and is evaluated on **1999–2015** (development + validation),
where it passes at **p = 0.00049** with n = 203. XLE on oil strengthens to t = 7.05 on the same
window.

**This correction consumed no additional locked-window data.** 1999–2015 lies entirely before the
test period, and the widened test fixture ends 2015-12-31. The change reduces reliance on the
earlier diagnostic peek rather than extending it.

---

## 2026-07-31 — Phase 2, stress-scenario factor moves (macro levels only)

**Commit at time of run:** `068d25e` (working tree dirty; Phase 2 source not yet committed)
**Data snapshots:** `prices_20260730.parquet`, `macro_20260730.parquet`
**Touched the test window:** yes, narrowly — macro only, disclosed below.

Phase 2 estimates nothing on 2016–2025. The Scenario Lab fit, the correlation panel, the rolling
60-month coefficients, and the event study all run on 1999–2015, and the event study additionally
requires each event's `t+1` outcome month to fall inside that window.

The one read that reaches past 2015 is §13.2's **factor moves** for the four post-2015 stress
episodes. Computed via `scenario_factor_moves()`; output in `outputs/stress_scenario_moves.csv`:

| Episode | Window | Δ2Y | ΔSlope | ΔCredit | Oil |
|---|---|---|---|---|---|
| Q4 2018 Selloff | 2018-10 → 2018-12 | −33bp | −3bp | +25bp | −38.3% |
| COVID Crash | 2020-03 | −63bp | +20bp | +109bp | −54.3% |
| 2022 Hiking Cycle | 2022-01 → 2022-10 | +378bp | −120bp | +54bp | +14.9% |
| 2023 Banking Stress | 2023-03 | −75bp | +31bp | +15bp | −1.6% |

What was **not** done: no sector return from 2016–2025 was read, computed, or written. The realized
side of these four episodes is withheld — `realized_status = "pending_phase5"` in
`outputs/stress_scenario_rotation.csv` — along with every rank-agreement statistic that depends on
it. No forecast model, ranking, portfolio, backtest, or performance metric exists yet.

Assessment of contamination risk: **very low.** These are macro observations, the input side of a
scenario. They contain no information about which sector outperformed, which is what every
downstream claim in this project is about. The reason to disclose anyway is that they are read from
the protected window at all, and a rule that permits undisclosed exceptions is not a rule.

**Pre-registered expectation for Phase 5.** The 2022 hiking-cycle prediction ranks XLK highest,
because XLK's Δ2Y coefficient is positive on 1999–2015 (t = +2.72) — §17.3's wrong-sign era. Rank
agreement for that episode is expected to be poor. Recorded before the check runs so it cannot be
claimed afterwards.

---

## 2026-07-31 — Phase 5, THE locked test run (2016–2025). Pre-registration.

**Commit at time of pre-registration:** `adc6c46` (working tree clean)
**Written BEFORE `scripts/run_phase5.py` was written or run.** Results are appended below this
block, in the same entry, after the run. The point of splitting the entry in two is that an
expectation recorded after the fact is not an expectation (§2.4).

**What will be run:** the §21 Phase 4 exhibit suite once on the locked test window, with the
`ridge_36` configuration selected in Phase 3 by the pre-registered §7.4 procedure at the locked
2/2 breadth — backtest, §9 costs and the `c` sweep, §14's six baselines, §10.2/§10.3 nested
decompositions, §10.4 rolling beta, §10.5 hedged variant, §11.4 concentration (2020 rather than
2008), §11.5 ablations, §12's 192 configurations, and §13.2's four `pending_phase5` realized
rotations. §12.1's permutation null is **not** re-run: it is a statement about the *validation-period
selection procedure*, not about the test window, and re-running it on 2016–2025 would answer a
question §12.1 does not ask.

**Pre-registered expectations, in full:**

1. **Sharpe centered near zero, 95% CI roughly ±0.6.** §12.1 puts the selected +0.836 at the 88th
   percentile of the best-of-twelve null (median +0.442, empirical p = 0.116, 93% of draws
   positive), so the selection is not evidence of skill and the prior for the test window is a
   coin flip.
2. **Alpha indistinguishable from zero at every rung, and negative once momentum enters.** Pre-test
   it was +0.95%/yr (t = 0.63) against the market and −0.29%/yr (t = −0.20) against market +
   momentum, R² 0.035 → 0.306. §10.3's instruction is already triggered; the test window is expected
   to repeat it, not to rescue it.
3. **Costs take most of a small gross number.** Turnover ~0.765/month is structural, so ~0.6–0.7%/yr
   of drag at the locked `c = 5bp`, with `c = 10bp` plausibly turning the net return negative.
4. **§10.1's beta warning is expected to bite here, and did not pre-test.** Realized beta was
   −0.097 over 1999–2015, inside the ±0.2 band. Phase 3 measured a persistent long-XLE/XLY,
   short-XLF/XLU tilt, and 2016–2025 is where that tilt meets a sustained bull market. Realized beta
   is expected to move and may exit ±0.2. The informative exhibit is unhedged vs hedged Sharpe: if
   the unhedged number looks healthy and the hedged one collapses, §10.1 called it in advance.
5. **The baselines invert.** Equal-weight long-only should be strong on a funded basis over this
   decade. Momentum-only should be a genuinely hard bar, unlike pre-test where it was *negative*
   (−0.219) and the model cleared §14's stated bar only on that technicality. §14's bar may fail
   outright.
6. **§17.1's GICS breaks are inside this window** — XLF loses real estate 2016-09, XLK loses
   Google/Meta/media 2018-09 — so sector definitions are not constant across the evaluation.
7. **From the 2026-07-31 Phase 2 entry, carried forward:** the 2022 hiking-cycle scenario predicts
   XLK highest, because XLK's Δ2Y coefficient is positive on 1999–2015 (§17.3's wrong-sign era).
   Rank agreement for that episode is expected to be poor.

**Interpretation rule, fixed now.** A null or negative result is the expected outcome and is
reported as-is. A *positive* result is **not** upgraded to a positive claim: under §12.1's null,
noise beats the selected configuration's own selection number about one time in nine, so a positive
test-window Sharpe is consistent with the null already measured. One look. No reselection, no
threshold moves, no configuration changes, whatever comes out (§2.4, §15).

### Results — the single §15 evaluation

**Date of run:** 2026-07-31
**Commit at time of run:** `adc6c46` (working tree dirty: `scripts/run_phase5.py` added, `start`
passthrough added to `src/specification.py` and `src/backtest.py`; no estimation logic changed)
**Data snapshots:** `prices_20260731.parquet`, `macro_20260731.parquet`,
`factors_20260731.parquet` — SHA256 verified against `MANIFEST.csv`, pinned via
`config.yaml: snapshot_date = "2026-07-31"`
**Configuration:** `ridge_36` — 36-month rolling window, Ridge with in-window `RidgeCV`, momentum
lookback L = 3, breadth top-2 / bottom-2, `c = 5bp`, `b = 40bp/yr`. Selected in Phase 3 by the
pre-registered §7.4 procedure and **not reselected**.
**Window evaluated:** 2016-01-31 → 2025-12-31, **120 months**, all seven §14 series on the same
months with every book rebuilt and re-costed on that window. 2026 months excluded (§15).
**Why this run happened:** first and only look, §21 Phase 5.
**Artifacts:** `outputs/test_window/` (Phase 4's pre-test artifacts in `outputs/` are untouched).

**Headline result — the locked configuration lost money out of sample.**

| Metric | Value | 95% CI (stationary bootstrap, block 6, 10,000 reps) |
|---|---|---|
| Annualized net return | **−1.15%** | [−6.94%, +4.74%] |
| **Annualized Sharpe (net)** | **−0.128** | **[−0.737, +0.557]** |
| Annualized volatility | 8.96% | [7.49%, 10.31%] |
| Hit rate | 0.500 | [0.408, 0.592] |
| Mean monthly | −0.096% | [−0.578%, +0.395%] |
| Median monthly | +0.016% | [−0.522%, +0.511%] |
| Max drawdown | −40.1% | — (path statistic, no interval) |
| Mean Spearman IC | +0.019 | — (median +0.008; positive in 50.0% of months) |
| Turnover | 0.883 / month | — |

**§14 baselines, same 120 months.** Annualized return, Sharpe [95% CI]:

| Strategy | Ann. return | Sharpe | 95% CI | Basis |
|---|---|---|---|---|
| equal_weight_long_only | +10.83% | **+0.731** | [+0.29, +1.34] | funded |
| ols | −0.06% | −0.007 | [−0.61, +0.62] | excess |
| macro_only | −0.92% | −0.104 | [−0.71, +0.57] | excess |
| **ridge_36 (locked)** | **−1.15%** | **−0.128** | **[−0.74, +0.56]** | excess |
| momentum_only | −1.68% | −0.187 | [−0.79, +0.33] | excess |
| historical_average | −1.87% | −0.219 | [−0.82, +0.43] | excess |
| random_ranking (median seed) | −1.70% | −0.254 | [−0.87, +0.38] | excess |

**§9 costs.** Turnover 0.883/month; trading 0.53%/yr, borrow 0.20%/yr, **total drag 0.73%/yr**.
Gross **−0.42%/yr** → net **−1.15%/yr**. The gross number is already negative, so unlike the
pre-test window costs did not consume a positive result — they deepened a negative one. §9.1 sweep:
`c = 0bp` −0.62%/yr, **`c = 5bp` −1.15%/yr**, `c = 10bp` −1.68%/yr, `c = 20bp` −2.74%/yr. Collateral
interest **excluded** from the series per §9.3: 2.26%/yr.

**§10 decomposition.** Alpha is negative and statistically indistinguishable from zero at every rung:

| Alpha measured against | Alpha/yr | 95% CI | t (NW, maxlags=6) | R² |
|---|---|---|---|---|
| Market only (SPY) | −2.63% | [−8.61%, +3.81%] | −0.79 | 0.028 |
| Market only (FF `Mkt-RF`) | −2.32% | [−8.09%, +3.94%] | −0.72 | 0.025 |
| Market + momentum (FF `MOM`) | −3.75% | [−9.59%, +2.32%] | −1.18 | 0.211 |
| Market + sector-momentum proxy | −2.38% | [−8.10%, +3.89%] | −0.74 | 0.032 |
| Market + momentum + size + value | −3.89% | [−9.05%, +1.38%] | −1.45 | 0.259 |

**Realized beta +0.099**, inside §10.2's ±0.2 band — the book is market-neutral in practice.
§10.5 hedged variant over the 84 months with a full trailing window: Sharpe **−0.231 unhedged →
−0.405 hedged** (mean trailing beta +0.095).

**§11.4 concentration.** Excluding calendar **2020** makes the result *worse*, not better:
Sharpe −0.128 on all 120 months, **−0.389 excluding 2020**, +0.146 excluding the five
largest-magnitude months (2021-02 −8.32%, 2022-01 −7.99%, 2022-10 +6.44%, 2016-11 −6.32%,
2020-11 −5.93%). Median monthly +0.016% against a mean of −0.096%.

**§12 specification uncertainty, 192 configurations on all 120 shared months.** Median Sharpe
−0.041, IQR 0.565 [−0.182, +0.383], **44.3% positive Sharpe**, **13.0% positive alpha**, 12.5% with
|t(α)| > 2. Dollar-neutral subset (144): median −0.116, 15.3% positive alpha. The locked
configuration sits at the **32nd percentile** of its own grid.

**§11.5 ablations, five uncorrected comparisons.** No interval excludes zero. Removing Δ2Y
(+0.008) and removing momentum (+0.025) both *improve* the Sharpe slightly; removing ΔSlope
(−0.065), ΔCredit (−0.068) and oil (−0.055) worsen it slightly. Nothing here is a discovery.

**§13.2, the four withheld episodes released.** Rank agreement between predicted and realized sector
rotation, Spearman ρ over nine sectors:

| Episode | In fit window | ρ | p | Sign agreement |
|---|---|---|---|---|
| Taper Tantrum (2013) | yes | +0.433 | 0.244 | 0.56 |
| Q4 2018 Selloff | no | **+0.800** | **0.010** | 0.78 |
| COVID Crash (2020-03) | no | +0.567 | 0.112 | 0.67 |
| 2022 Hiking Cycle | no | **−0.167** | 0.668 | 0.44 |
| 2023 Banking Stress | no | +0.067 | 0.865 | 0.44 |

**§12.1's permutation null was NOT re-run** and is carried forward from Phase 4 unchanged. It is a
statement about the validation-period selection procedure, not about this window.

### Scoring the pre-registration above, honestly

| # | Pre-registered | Outcome |
|---|---|---|
| 1 | Sharpe near zero, CI ≈ ±0.6 | **Right.** −0.128 [−0.737, +0.557] |
| 2 | Alpha ≈ 0, negative once momentum enters | **Right**, and stronger: negative at *every* rung |
| 3 | Costs take most of a small gross number | **Partly wrong.** Drag was 0.73%/yr as expected, but gross was already **negative** (−0.42%/yr), so there was no positive result for costs to consume |
| 4 | §10.1's beta warning bites; beta may exit ±0.2; hedged Sharpe collapses | **Wrong.** Realized beta **+0.099**, still inside the band. Hedging made things *worse* (−0.231 → −0.405), the opposite of a collapse-from-healthy. §10.1's disguised-long-tech scenario did not materialize on this window |
| 5 | Baselines invert; momentum-only becomes a hard bar; §14's bar may fail | **Half right.** equal_weight_long_only is strong (+0.731) as expected. But momentum-only stayed *negative* (−0.187) and the model still nominally "beats" it — again on a technicality, and now from below zero. `historical_average` and `ols` both beat the model |
| 6 | GICS breaks inside the window | Factual; unchanged |
| 7 | 2022 hiking cycle rank agreement poor | **Right.** ρ = −0.167, the only negative of the five, exactly as the Phase 2 entry predicted from XLK's wrong-sign Δ2Y coefficient |

**No parameter, threshold, feature, or configuration was changed as a result of this run.** The
window is now spent (§15). Any further evaluation of 2016–2025 is a **second look** and must be
logged here as such.

---

## Scope limit on both 2026-07-30 entries

The knowledge gained from these two looks is scoped to **gate design and data-source selection
only**. It must not influence the Forecast Model's feature set (§6.2), the §7.4 selection grid, or
any portfolio or cost parameter. No feature was added, removed, or transformed as a result of
seeing test-window data.

---

## 2026-07-31 — Phase 6 application build: training reads of the test window, no evaluation

**Commit at time of run:** `1c988ab` (working tree dirty; Phase 6 source not yet committed)
**Data snapshots:** `prices_20260731.parquet`, `macro_20260731.parquet`, `factors_20260731.parquet`
**Script:** `scripts/run_phase6.py`
**Touched the test window:** yes — disclosed below.
**Was this an evaluation of 2016–2025?** **No.** Nothing was scored, no return series was
produced, and no metric here enters any performance claim. Phase 5 remains the single §15
evaluation and `outputs/test_window/` was not written to.

### What read 2016–2025, and why

1. **The live forward forecast for the Current Market page.** Standing at 2026-07-31, the locked
   `ridge_36` configuration was refit on its trailing 36 training pairs — targets 2023-08 through
   2026-07 — and asked for **2026-08**. That training window necessarily spans test-window months.
   The target month has not happened: there is no realized return, `LiveForecast` carries no
   `realized` column, and `tests/test_app.py` asserts that absence. This is the deployed use of
   §6.2 and it is what §15 has in mind when it says *"2026 partial-year data appears only on the
   Current Market page, never in reported performance."*
2. **The §21 Phase 6 full-sample descriptive refits.** The Sensitivity Model fitted on
   `full_sample` (1999-02 → 2025-12, n = 323) and 264 rolling 60-month windows over the same span.
   §15's table and §21 both permit this at Phase 6 and both require it to be labelled descriptive.
   Every row carries `fit_period = full_sample` and `purpose = descriptive_phase6`. These are
   contemporaneous regressions and produce no strategy return.

### What was learned, and its scope

- Six of 36 sector × feature coefficients change sign between the 1999–2015 Scenario Lab fit and
  the full-sample fit: XLK on ΔSlope and oil, XLE on Δ2Y and ΔSlope, XLI on oil, XLY on Δ2Y. This
  is §17.3's regime dependence, now measured across the whole feature set rather than argued from
  XLK alone.
- **480 rolling coefficient rows sit on windows straddling a GICS break.** In Phase 2 that count is
  zero *by calendar* — every window ends before September 2016 — so §17.1's annotation had never
  fired against real data before this run. It fires now.

**Scope limit.** This knowledge is confined to **presentation and to §17.3's limitations text**.
The Scenario Lab continues to serve Phase 2's 1999–2015 coefficients, and `src/scenario_lab.py`
refuses any artifact not tagged `purpose = scenario_lab`. No feature, threshold, period boundary,
cost parameter, or configuration was changed as a result of anything seen here.

---

## 2026-08-01 — Phase 5 re-run: disclosed mechanical fix to `risk_decomposition.csv`

**Commit at time of run:** `1c988ab` (working tree dirty; Phase 6 source not yet committed)
**Data snapshots:** `prices_20260731.parquet`, `macro_20260731.parquet`, `factors_20260731.parquet`
(SHA256 verified against `MANIFEST.csv`; `config.yaml: snapshot_date` still pinned to `2026-07-31`)
**Configuration:** `ridge_36`, 36-month trailing window, breadth 2/2, momentum lookback 3 — the
§7.4 selection carried from Phase 3, **not reselected**.
**Why this run happened:** to correct a **writer defect**, found during Phase 6 while wiring the
Risk Decomposition page. Authorized explicitly by the project owner before it was run.

### This is not a second look at the strategy's performance

Stated plainly, because the distinction is the whole point of §15's discipline:

- **No parameter, threshold, feature, window, period boundary, cost parameter, or configuration was
  touched** — before or after this run. Nothing was tuned, reselected, or re-specified.
- **No performance number changed.** The strategy's returns, Sharpe, hit rate, baselines, costs,
  concentration, ablations, specification distribution and stress-scenario results are **byte-for-byte
  identical** to the 2026-07-31 evaluation.
- The defect was in how one table was *written to disk*, not in anything that was computed. The
  correct values existed in memory during the original run and were printed to the console — which
  is why §17.9, `docs/PHASE5_REPORT.md` and `README.md` have carried the right numbers all along.

### The defect

Both `run_phase4.py` and `run_phase5.py` wrote the §10.3 nested table as
`.assign(**tag, **reading)`, where `reading` is `interpretation()` — a description of the
**market-only** rung. Two of its keys collide with per-model columns emitted by
`FactorRegression.row()`, so every row's `alpha_t_newey_west` was overwritten with the first rung's
value. The artifact showed **five identical t-statistics of −0.791919**, and §10.3's key comparison
— *does alpha survive each rung* — could not be read from the file at all.

Fixed by `single_factor_summary` (DESIGN.md v2.10 item 4), which drops the two colliding keys and
prefixes the four surviving summary columns with `single_factor_` so each names its own scope.
`tests/test_risk_decomposition.py::test_the_nested_table_keeps_one_t_statistic_per_rung` fails
against the old writer.

### What changed on disk

**1 of 18 files in `outputs/test_window/` differs**: `risk_decomposition.csv`. The other 17 are
byte-identical, which is also the determinism check on the re-run.

Within that file, **23 of 24 shared columns are identical** — including `alpha_monthly`,
`alpha_annual`, both CI bounds, `r_squared`, every factor beta and every factor t-statistic. The
single value column that changed is `alpha_t_newey_west`. Four columns were renamed with the
`single_factor_` prefix; no data was lost.

| Rung | α (annualized) | CI | t **before** | t **after** |
|---|---|---|---|---|
| Market only (SPY) | −2.63% | [−8.61%, +3.81%] | −0.79 | **−0.79** |
| Market only (FF Mkt-RF) | −2.32% | [−8.09%, +3.94%] | −0.79 | **−0.72** |
| Market + momentum | −3.75% | [−9.59%, +2.32%] | −0.79 | **−1.18** |
| Market + sector momentum | −2.38% | [−8.10%, +3.89%] | −0.79 | **−0.74** |
| Market + momentum + size + value | −3.89% | [−9.05%, +1.38%] | −0.79 | **−1.45** |

**Alpha point estimates and confidence intervals do not change. Only the per-rung t-statistics are
corrected.**

### No stated conclusion changes

Verified explicitly rather than assumed:

- All five restored t-statistics **match the values already published** in §17.9,
  `docs/PHASE5_REPORT.md` and `README.md`, to two decimal places. Those documents were written from
  the console output, not the CSV, so nothing reported was ever wrong.
- **Every rung remains statistically indistinguishable from zero.** Max |t| across the five is
  **1.453**, against §10.2's threshold of 2.0. No rung becomes significant; none becomes
  insignificant.
- **Every alpha interval still contains zero**, unchanged.
- `alpha_distinguishable_from_zero` is `False` on all five rows, before and after.
- §10.3's pre-written conclusion — *if alpha vanishes once momentum is included, the macro variables
  contribute nothing beyond the momentum signal* — is unaffected, and now legible from the artifact
  as well as from the report: R² rises 0.028 → 0.211 as momentum enters while alpha moves from
  −2.63% to −3.75%.

### Status of the window

The locked test window has now been **evaluated twice**: once on 2026-07-31 as the §15 single look,
and once here to correct a serialization bug that changed no measured quantity. Both are disclosed.
The strategy's performance was not re-examined, re-specified, or re-selected on either occasion, and
§15's substantive rule — that the window is not used to make choices — holds.

---

## Template for future entries

```
## YYYY-MM-DD — <what was evaluated>

**Commit:** `<hash>`
**Data snapshots:** <filenames>
**Configuration:** <window / model / breadth / momentum>
**Result:** <headline metrics with CIs>
**Why this run happened:** <first look / re-run after pipeline change / etc.>
```
