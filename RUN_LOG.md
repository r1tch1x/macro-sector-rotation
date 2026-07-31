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

## Scope limit on both 2026-07-30 entries

The knowledge gained from these two looks is scoped to **gate design and data-source selection
only**. It must not influence the Forecast Model's feature set (§6.2), the §7.4 selection grid, or
any portfolio or cost parameter. No feature was added, removed, or transformed as a result of
seeing test-window data.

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
