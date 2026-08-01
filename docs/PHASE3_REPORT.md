# Phase 3 exit report — the lagged Forecast Model and the §7.4 selection

**Date:** 2026-07-31
**Snapshots:** `prices_20260730.parquet`, `macro_20260730.parquet` (SHA256 verified against `MANIFEST.csv`)
**Design changes:** DESIGN.md **v2.7**, eight entries. Two fix decisions §7 required and did not
supply, both written down before the selection was run. One records a structural finding about
§6.4. No locked parameter, gate threshold, feature, or period boundary moved.
**Status:** **Complete.** Tests: **236 passed, 7 skipped, 1 deselected** (from 176 passed,
9 skipped at Phase 2).
**Locked test window:** **not touched.** `walk_forward` stops at 2015-12 and raises if asked past
it. No `RUN_LOG.md` entry is required or made.

---

## 1. Verdict in one paragraph

The Forecast Model is built, walks forward without look-ahead, and produces rankings and
attribution for all twelve §7.4 configurations. The selection ran and returned `ridge_36`, a
36-month rolling Ridge, with a validation Sharpe of **+0.836 (95% CI +0.008 to +1.517)** over 60
months. **That number should not be believed, and the run says so with three independent
measurements.** The rank correlation between development-period and validation-period Sharpe across
the twelve configurations is **−0.224** — configurations that did well in one era did slightly
*worse* in the other. The winner's own development Sharpe is **−0.147**. And its validation Sharpe
falls from **+0.836 to +0.140** when the five largest-magnitude months are removed from sixty. §7.4
requires one specification to carry into the locked test and one is carried; nothing about the
choice is evidence that it is the best of the twelve. Separately, §6.4's pooled variant turns out
to be structurally incapable of ranking sectors on macro information — four of the five features
are sector-invariant, so a shared coefficient adds the same number to all nine predictions — which
makes a third of the grid a momentum-plus-fixed-effects ranker. That is recorded as §17.6 and
implemented as specified rather than repaired.

---

## 2. What was delivered

| §21 Phase 3 item | Status | Artifact |
|---|---|---|
| Rolling OLS | complete | `src/forecast_model.py`, 4 window options |
| Rolling Ridge, in-window `RidgeCV` (§7.2) | complete | same, α from `logspace(-2, 3, 20)` per window |
| Pooled panel variant (§6.4) | complete, **and degenerate on this feature set** (§17.6) | same |
| Validation selection across 12 configurations (§7.4) | complete | `model_selection.csv`, `model_selection_spreads.csv` |
| Sector rankings (§8) | complete | `forecast_rankings.csv` |
| Prediction attribution (§18.3) | complete, identity asserted | `forecast_attribution.csv` |
| Walk-forward predictions and coefficient history | complete | `predictions.csv`, `coefficient_history.csv` |
| §19's Phase 3 notebook | complete, executed clean | `notebooks/03_model_selection.ipynb` |

Everything reproduces from `python scripts/run_phase3.py` in about 14 seconds. The notebook reads
`outputs/` and does no modeling of its own, per §18.1.

**Coverage.** All twelve configurations predict the same 60 validation months, so the comparison is
like-for-like. Out-of-sample coverage before that differs by design — a 36-month window starts in
2002-05, a 120-month window in 2009-05.

---

## 3. The twelve configurations on the validation period

Gross top-2/bottom-2 spread, 2011-01 → 2015-12, 60 months. `net Sh.` is the cost-adjusted
diagnostic at §9's locked `c = 5bp` and `b = 40bp/yr`; it is reported, never selected on. `dev Sh.`
is the same statistic on 1999–2010 and is reported for contrast, never selected on (§15).

| Configuration | Sharpe | 95% CI | Ann. spread | Mean IC | Hit | Turnover | net Sh. | dev Sh. |
|---|---|---|---|---|---|---|---|---|
| **ridge_36** | **+0.836** | **[+0.01, +1.52]** | +4.53% | +0.068 | 0.57 | 0.63 | +0.730 | **−0.147** |
| ols_36 | +0.315 | [−0.74, +1.28] | +1.71% | −0.039 | 0.43 | 1.33 | +0.131 | −0.075 |
| ridge_60 | +0.139 | [−0.79, +1.04] | +0.68% | −0.004 | 0.53 | 0.61 | +0.023 | +0.048 |
| pooled_ridge_60 | +0.079 | [−0.84, +0.99] | +0.41% | +0.003 | 0.58 | 0.29 | +0.007 | +0.083 |
| pooled_ridge_36 | +0.074 | [−0.67, +0.66] | +0.37% | +0.003 | 0.55 | 0.35 | −0.009 | −0.051 |
| ols_expanding | −0.245 | [−1.15, +0.73] | −1.44% | −0.073 | 0.48 | 1.16 | −0.397 | +0.080 |
| ols_60 | −0.296 | [−0.99, +0.34] | −1.60% | −0.040 | 0.45 | 1.33 | −0.480 | −0.306 |
| ols_120 | −0.577 | [−1.37, +0.16] | −2.98% | −0.089 | 0.38 | 1.00 | −0.734 | −0.124 |
| ridge_120 | −0.772 | [−1.82, +0.24] | −3.78% | −0.094 | 0.40 | 0.36 | −0.858 | −0.044 |
| pooled_ridge_expanding | −0.853 | [−1.51, −0.20] | −4.49% | −0.056 | 0.48 | 0.17 | −0.910 | +0.079 |
| ridge_expanding | −0.913 | [−1.74, −0.05] | −4.30% | −0.070 | 0.48 | 0.28 | −0.991 | −0.126 |
| pooled_ridge_120 | −0.948 | [−2.01, −0.17] | −4.79% | −0.097 | 0.35 | 0.25 | −1.014 | +0.124 |

Seven of the twelve have a negative validation Sharpe. Every mean IC is inside ±0.10, and only
three of the twelve have an IC interval excluding zero — all three on the negative side. **The
winner's own IC is +0.068 with a 95% interval of [−0.021, +0.165]**, which includes zero: the
configuration selected for its spread Sharpe has no detectable ranking skill on the same 60 months.
Its annualized spread is +4.53% [+0.03%, +9.74%], an interval whose lower bound is a rounding error
away from nothing.

---

## 4. The selection, and why it should not be trusted

`ridge_36` is selected by the criterion §7.4 states. Three measurements say the selection carries
almost no information, and they are independent of one another:

**1. It does not replicate across eras.** Rank correlation between development and validation
Sharpe across the twelve: **−0.224**. The winner's own development Sharpe is **−0.147**, near the
bottom of that period's ordering. A ranking that reverses between adjacent halves of the same
sample is a ranking of noise.

**2. The field is not separable.** Nine of the twelve configurations have a 95% interval that
overlaps the winner's, and five have point estimates inside it. §11.1's arithmetic puts the standard
error on an annualized Sharpe at roughly 0.45 over 60 months, which is larger than the entire spread
between the top five configurations.

**3. The winner's own interval is not a statement about the winner.** It is the maximum of twelve
noisy estimates. Selecting the largest of twelve biases that estimate upward, and a percentile
bootstrap around the selected maximum does not correct for the selection. The interval's lower bound
of +0.008 is not "significantly positive"; it is an uncorrected interval around a selected extreme.

**And it is concentrated.** §11.4 asks the test period whether a handful of months carries the
result. Asked of the selection:

| | All 60 months | Without the 5 largest-magnitude |
|---|---|---|
| Annualized Sharpe | **+0.836** | **+0.140** |

The five are 2015-07 (+5.45%), 2015-12 (+4.97%), 2015-02 (+4.04%), 2014-11 (+3.34%) and 2011-09
(+2.40%) — all positive, four of them in the last fourteen months of the validation window. Median
monthly spread +0.22% against a mean of +0.38%; 34 of 60 months positive.

**The cost diagnostic does not change anything here.** `ridge_36` also leads the cost-adjusted
ordering (+0.730), so the gross criterion's blindness to turnover decided nothing on this data. That
is an observed fact about this run, not a property of the method — `ols_36` and `ols_60` turn over
1.33 per month against `pooled_ridge_expanding`'s 0.17, so a cost-driven reversal was available and
simply did not occur.

---

## 5. §6.4's pooled comparison — the answer is structural

§6.4 asks for per-sector versus pooled and expects a performance comparison. The comparison this
project can make is prior to that one:

> Four of §6.2's five features — Δ2Y, ΔSlope, ΔCredit, OilRet — take **one value per month, shared
> by all nine sectors**. A pooled model estimates **one shared coefficient** per feature. So each
> macro feature contributes the *same number* to all nine of a month's predictions, and a constant
> added to every element of a list cannot reorder it.

§6.4's prescribed cross-sectional demeaning does not cause this and does not fix it — it makes it
visible, by sending the four macro columns to exactly zero. What remains to rank on is momentum,
which does vary across sectors, and the sector fixed effects.

Measured, on the pooled configurations: every macro coefficient is zero to machine precision
(max |β| = 1.4e-17), every macro contribution in the §18.3 attribution is zero, and **scrambling
every macro value across months leaves the pooled predictions bit-identical** while moving the
per-sector predictions. Those are three tests in `tests/test_forecast_model.py`, including the
control that momentum's coefficient is *not* zero, so the assertions cannot pass on a model that
simply failed to fit.

**Consequence:** four of the twelve configurations are momentum-plus-fixed-effects rankers, and
§14's momentum-only baseline — not the macro models — is their natural comparison. If a pooled
configuration had won, the correct reading would have been *"a momentum ranker beat the macro
models"*, which is §14's stated expectation, rather than *"pooling the macro information helped"*.

Implemented as specified and reported as a finding (§17.6), **not repaired.** The repair is
sector-interacted macro coefficients under a shared ridge penalty — genuine partial pooling, which
is what §6.4's stated motivation ("spends degrees of freedom estimating nine versions of what may be
one relationship") actually asks for. That is a different model and a thirteenth grid cell, so it is
a design change and needs a decision. See §9 below.

---

## 6. The selected model, described

`ridge_36`: 36-month rolling window, per-sector Ridge, λ selected in-window by GCV, momentum
lookback 3 (locked), breadth 2/2 (locked). 164 out-of-sample months, 2002-05 → 2015-12.

**The penalty is at the ceiling of §7.2's grid 53% of the time.** `RidgeCV` selects α = 1000 — the
top of `np.logspace(-2, 3, 20)` — in over half of all fits, and the median selected α *is* the
ceiling. Generalized cross-validation wants more shrinkage than the grid offers. The straightforward
reading is the estimator reporting that the features carry very little, which is exactly §6.2's
stated expectation. The competing reading is that the grid is too narrow. **The grid was not
widened**: it is a locked parameter (§7.4), and widening it after seeing which way it binds is the
§2.4 error. Recorded as an open question in §17.7 and raised in §9 below.

**The predictions are heavily shrunk**, as that implies: standard deviation 0.0090 against 0.0313
for the relative returns they predict. A prediction from this model is a ranking score, not a
forecast of next month's return, and should never be quoted as one.

**Mean |contribution| per feature** (§18.3, averaged over all months and sectors):

| Feature | Mean abs. contribution | Share |
|---|---|---|
| oil_ret | 0.00138 | 23.5% |
| d_slope_bp | 0.00133 | 22.7% |
| d_credit_bp | 0.00123 | 20.9% |
| momentum | 0.00101 | 17.1% |
| d_2y_bp | 0.00092 | 15.7% |

No feature dominates. Momentum, which §14 calls the hardest baseline to beat, is the
second-*smallest* contributor in the selected model — which is a reason to expect §14's
momentum-only baseline to be competitive when Phase 4 runs it, not a reason to expect otherwise.

**Selection frequency** over the 164 out-of-sample months, of a possible 164 long and 164 short:
XLE is long most often (64) and XLY next (59); XLF is short most often (62) and XLU next (56). The
book is not evenly spread across sectors, which is exactly the §10.1 concern — a persistent long
cyclicals / short financials-and-utilities tilt carries market beta that Phase 4 must decompose.

---

## 7. Correctness

**§16.1 look-ahead protections.** Phase 3 gave items 1, 2 and 3 the subject §16.1 was written for.
Item 4 is now live in its ranking-implied form. Status after Phase 3:

| Item | Status | Form |
|---|---|---|
| 1 future perturbation | **live**, incl. predictions | Rewrite every panel value after T, refit all three models: every prediction for a target month ≤ T is bit-identical, and the perturbation demonstrably bites after T |
| 2 training-window standardization | **live**, incl. the rolling standardizer | Stored (μ, σ) equal the training window's own; rewriting months outside a window leaves its moments unchanged |
| 3 training window precedes prediction | **live** | `train_end == asof_month < target_month` for every row of all twelve configurations; and rewriting the target at month M leaves M's prediction unchanged while moving M+1's, which is the correct boundary |
| 4 weights before realized returns | **live** for ranking-implied weights | Carried portfolio weights pending Phase 4 |
| 5, 8 | pending Phase 4 | `src/costs.py`, `src/risk_decomposition.py` |
| 6, 7 | live since Phase 1 | — |

The sharpest of these is item 3's second form. Training on `(X_t, y_{t+1})` instead of
`(X_{t-1}, y_t)` differs by one index and would produce a backtest that looks excellent and is
worthless. The test rewrites the targets from a cutoff month onward and asserts that the cutoff
month's prediction does not move — and that the *following* month's does, because by then the
rewritten return is legitimately part of the training window. A test that demanded both hold still
would be asserting that the model ignores its own training set.

**§16.2 sanity tests.** Item 1's walk-forward form now runs: permuting the relative-return series
across months and refitting must leave the out-of-sample IC indistinguishable from zero. Its bound
is three standard errors computed from the shuffled series itself rather than a fixed constant,
because a fixed constant here would be a threshold chosen to be passed (§2.4). Note what this test
can and cannot do — §6.2 says the *intact* model's R² will be near zero, so "shuffled collapses
relative to intact" is not available as a comparison. It is a leak detector, not a signal detector,
and it is labelled as one. Item 2's "earns nothing" half and item 5's ranking-implied weight
identity also run now; the cost-drag and carried-weight halves stay pending Phase 4.

**§18.3's identity** is asserted for all three model families and the run script refuses to write
artifacts if it fails: `ŷ = α̂ + Σⱼ β̂ⱼ·Zⱼ` to 1e-9 everywhere.

---

## 8. §15 discipline

Phase 3 read nothing from 2016–2025. `walk_forward` defaults its target-month bound to the pre-test
boundary and raises on anything later unless a caller passes `allow_test_window=True`, mirroring
`stress_scenarios.realized_rotation`; Phase 5 passes it once and logs it. `select_configuration`
refuses any evaluation table that is not the validation period, so neither development nor test can
be selected on even by mistake. Both are tested. **No `RUN_LOG.md` entry.**

---

## 9. Ambiguities in §7 and §15 — decisions needed before Phase 4

Four of these were resolved to keep building and are recorded in v2.7; they can be revisited. Two
are open and want a ruling.

### Resolved, recorded, revisitable

**(a) §7.4 never said what to select on.** It says the twelve are "tuned on the validation period"
and §15 says validation is used to "select among the 12", but neither names a metric. Resolved as:
annualized Sharpe of the gross top-2/bottom-2 spread on validation, ties to the locked 60-month
window then the simpler model — written into §7.4 before the selection was run. Sharpe because it is
what §11.3 and §20 report, and selecting on one quantity while publishing another is how a
configuration comes to look better than it is.

**(b) Gross or net?** The criterion is gross, because §9's cost model is Phase 4 and building it
early to serve a Phase 3 decision inverts §21's build order. A cost-adjusted diagnostic is reported
beside it and agrees here. If you would rather select net, that is a one-line change to
`ranking.SELECTION_CRITERION` and a Phase 4 dependency moved earlier.

**(c) §7.4's "expanding" window has no minimum length.** §7.3 describes only the fixed case.
Resolved as 36 months — the shortest fixed window in the same grid, so the number was not chosen by
looking at what it produced. It does not bind on the validation period.

**(d) §7.1 and §6.4 do not say which comes first for the pooled model.** Standardizing after
cross-sectional demeaning would divide by a zero standard deviation. Resolved as: standardize,
then demean, then absorb fixed effects by the within transformation so they are unpenalized.

### Open — your call

**(e) Does the pooled variant stay as §6.4 specifies?** As built it cannot use macro at all (§5
above, §17.6). Three options: leave it and report the finding, which is what is committed;
**replace** it with sector-interacted macro coefficients under a shared ridge penalty, which is
partial pooling and is what §6.4's own motivation describes; or **add** the interacted variant as a
fourth model, which makes the grid 4 × 4 = 16 and changes a locked parameter. I did not choose
between these — the doc is the source of truth and it says what it says — but option two is the one
that would let §6.4's comparison mean what §6.4 wants it to mean. Either change needs a v2.8 entry
and a re-run of the selection.

**(f) §7.2's α grid binds at its ceiling 53% of the time.** `logspace(-2, 3, 20)` is a locked
parameter and I did not widen it, because widening it after seeing which way it binds is precisely
what §2.4 forbids. But a penalty pinned to a boundary means the reported λ is not the λ GCV wanted,
and the honest options are (i) leave it and state the boundary — committed; (ii) widen the grid as a
**pre-registered** change with the reason stated as "the boundary was hit", re-running everything;
or (iii) note that at α = 1000 on 36 standardized observations the model is close to an
intercept-only forecaster, and treat that as the finding. My recommendation is (i) for now and (ii)
only if Phase 4's ablations make the boundary consequential.

### §15 — one thing worth stating plainly

§15's table assigns the validation period to "select among the 12 configurations", and Phase 3 did
exactly that. **But the development period is not neutral ground for the Forecast Model the way it
is for the Sensitivity Model.** Every validation-month prediction is produced by a model trained on
data reaching back through the development period, so development is training data here, not a
second evaluation window. The development Sharpe column in §3 is reported for contrast only and
nothing was selected on it. This is not a conflict in §15 — it follows from §7.3's rolling window —
but §15 does not say it, and a reader could reasonably take "Development 1999–2010: explore data"
to mean development results are an independent check on the Forecast Model. They are not.

---

## 10. What Phase 4 inherits

- A selected configuration, `ridge_36`, with the honest caveat attached to it in §17.7.
- `predictions.csv` and `forecast_rankings.csv` for that configuration, 164 out-of-sample months
  ending 2015-12, ready for portfolio construction.
- `model_selection.csv` with all twelve configurations, which is the seed of §12's
  specification-uncertainty exhibit — though §12's grid is 192, not 12, and adds momentum lookback
  and breadth as axes.
- Three §16.1 protections and two §16.2 items still pending, each present as a skipped test naming
  the module that unblocks it: `src/costs.py`, `src/portfolio.py`, `src/risk_decomposition.py`.
- A concrete beta warning: the selected model is long XLE and XLY and short XLF and XLU far more
  often than chance, which is the §10.1 hidden-market-exposure scenario in a specific form.
