# Phase 4 exit report — backtest, costs and risk decomposition

**Date:** 2026-07-31
**Snapshots:** `prices_20260731.parquet`, `macro_20260731.parquet`, `factors_20260731.parquet`
(SHA256 verified against `MANIFEST.csv`; `config.yaml: snapshot_date` now **pinned**)
**Design changes:** DESIGN.md **v2.8**, eleven entries. Three record decisions §9–§12 required and
did not supply, all written before the backtest was first run. One closes a §15/§21 conflict the way
v2.6 closed §13.2's. One adds §12.1. No locked parameter, gate threshold, feature, period boundary,
or selected configuration moved.
**Status:** **Complete.** Tests: **322 passed, 0 skipped, 1 deselected** (from 236 passed / 7
skipped at Phase 3). **Every §16.1 and §16.2 item is now asserted — the suite has no skips.**
**Locked test window:** **not touched.** No `RUN_LOG.md` entry.

---

## 1. Verdict in one paragraph

The backtest is built, leak-free by test, and charges §9's three cost components correctly. On the
pre-test window the locked configuration returns **+0.20%/yr net** with a Sharpe of **+0.026 (95% CI
−0.45 to +0.54)** — indistinguishable from zero, and beaten by §14's historical-average baseline
(+0.055). Costs take **77% of the gross result**, and one step up §9.1's own sweep turns the net
return negative. Alpha against the market alone is **+0.95%/yr (t = 0.63)**; against market plus
momentum it is **−0.29%/yr (t = −0.20)**, with R² rising from **0.035 to 0.306** — §10.3's
pre-stated conclusion applies verbatim: *the macro variables contribute nothing beyond the momentum
signal.* And the exhibit that answers the question this phase was really about: **§12.1's permutation
null puts the §7.4 selection at the 88th percentile of what pure noise produces** (median +0.442,
p90 +0.867, empirical **p = 0.116**), with **93%** of null draws yielding a positive best-of-twelve
Sharpe. The selection is not distinguishable from chance. Nothing here is an out-of-sample claim —
Phase 5 spends the locked window once.

---

## 2. What was delivered

| §21 Phase 4 item | Status | Artifact |
|---|---|---|
| Portfolio construction (§8) | complete, breadth-parameterized | `src/portfolio.py` |
| Full cost model (§9): trading, borrow, collateral | complete | `src/costs.py`, `cost_summary.csv` |
| All six baselines (§14) | complete, on shared months | `baselines.csv` |
| Bootstrap CIs on every metric (§11) | complete | `performance_summary.csv` |
| Beta/alpha decomposition (§10.2, §10.3) | complete, five nested rungs | `risk_decomposition.csv` |
| Rolling beta (§10.4), hedged variant (§10.5) | complete | `rolling_beta.csv`, `hedged_variant.csv` |
| Specification distribution (§12), 192 configs | complete | `specification_distribution.csv` |
| Feature ablations (§11.5) with intervals | complete | `ablations.csv` |
| **Permutation null for the selection (§12.1)** | complete, 500 draws | `selection_null.csv` |
| Locked-configuration caveats (v2.8 item 8) | complete | `locked_configuration_caveats.csv` |
| Phase 4 notebook | complete, executed clean | `notebooks/04_backtest.ipynb` |

`python scripts/run_phase4.py` takes about 2 minutes; `scripts/run_selection_null.py` takes 17.

### 2.1 Which exhibits include the pooled variant, and why

Phase 4's exhibits **split** on this, deliberately, and it is worth stating precisely rather than
summarising in one direction:

| Exhibit | Pooled variant | Why |
|---|---|---|
| Backtest of the locked configuration | **excluded** | `ridge_36` is per-sector; the selection picked it |
| §9 cost sweep | **excluded** | Re-costs the same per-sector book |
| §11.5 ablations | **excluded** | Ablations of `ridge_36`'s own feature set |
| §14 baselines | **excluded** | momentum-only, macro-only, OLS, historical-average, random, equal-weight — none pooled |
| **§12 specification grid** | **included** — 64 of 192 rows | §12 *defines* the axis as {OLS, Ridge, Pooled Ridge}; dropping it would make the grid 128 and contradict the doc |
| **§12.1 permutation null** | **included** — 4 of 12 configurations | The null must simulate the **actual** §7.4 procedure that produced +0.836, and that procedure selected over all twelve |

So the single sentence "all Phase 4 exhibits ran per-sector only" would be **false**, and the two
exhibits that include pooled are the two where excluding it would be an error:

- **§12's grid is defined with pooled in it.** Removing a model axis to avoid an inconvenient
  variant is a specification choice made after seeing the result, which is what §12 exists to expose.
- **§12.1's null would be biased by excluding it, in the direction that flatters this project.**
  Pooled configurations win **156 of the 500 null draws (31%)** — they are lower-variance rankers, so
  under noise they are not the ones that spike. Dropping them from the null would *lower* the null
  distribution and *inflate* the apparent significance of the observed +0.836. Including them is the
  conservative choice and the only one that simulates the procedure actually run.

The pooled variant's §17.6 finding — that it cannot rank on macro at all, because four of five
features are sector-invariant — is what makes it a *momentum-plus-fixed-effects ranker*, not what
makes it ineligible. It remains a legitimate cell of §12's grid and of the twelve the selection chose
among, and it is labelled as such wherever it appears.

---

## 3. The backtest (§8, §9, §14)

164 months, 2002-05 → 2015-12, all seven series on the same months with each book rebuilt and
re-costed on that window.

| Strategy | Ann. return | Sharpe | 95% CI | Hit | Max DD | Turnover | Cost/yr | Basis |
|---|---|---|---|---|---|---|---|---|
| equal_weight_long_only | +7.22% | **+0.499** | [−0.15, +1.26] | 0.64 | −50.1% | 0.006 | 0.00% | funded |
| historical_average | +0.42% | **+0.055** | [−0.51, +0.57] | 0.49 | −34.0% | 0.320 | 0.39% | excess |
| **ridge_36 (locked)** | **+0.20%** | **+0.026** | **[−0.45, +0.54]** | 0.50 | −25.9% | 0.765 | 0.66% | excess |
| macro_only | −0.10% | −0.014 | [−0.56, +0.59] | 0.52 | −31.9% | 0.784 | 0.67% | excess |
| ols | −0.70% | −0.105 | [−0.62, +0.45] | 0.46 | −33.3% | 1.302 | 0.98% | excess |
| momentum_only | −1.62% | −0.219 | [−0.67, +0.19] | 0.48 | −26.3% | 0.906 | 0.74% | excess |
| random_ranking (median seed) | −1.39% | −0.267 | [−0.89, +0.24] | 0.46 | −25.8% | 1.573 | 1.14% | excess |

Three things to read off this table:

**The model's interval spans zero and most of the plausible range around it.** A Sharpe of +0.026
[−0.45, +0.54] on 164 months is a null result stated precisely.

**§14's historical-average baseline beats it.** Predicting each sector's training-window mean
relative return — no features at all — scores +0.055 against the model's +0.026, at less than half
the turnover. That is §14's floor, and the model does not clear it.

**§14's stated bar is cleared only on a technicality.** §14 requires beating momentum-only "by a
margin exceeding the noise". Momentum-only is *negative* here (−0.219), so the model beats it — but
that is a fact about 2002–2015, not evidence for the macro features. The §10.3 decomposition below
shows what the model's return actually consists of.

**On the funded row.** `equal_weight_long_only` is 100% long with no shorts, so its Sharpe *is* net
of the risk-free rate (§9.3, v2.8). Without that correction it would have been credited with roughly
another 1.3%/yr of cash interest it never earned. Its −50% drawdown is the 2008 crash, and it is the
honest reminder that a 0.50 Sharpe from being long equities is not the same product as a
market-neutral book.

---

## 4. Costs (§9)

| Component | Annualized |
|---|---|
| Turnover | 0.765 /month |
| Trading (§9.1, `c = 5bp`) | 0.46% |
| Borrow (§9.2, `b = 40bp/yr`) | 0.20% |
| **Total drag** | **0.66%** |
| Gross return | +0.86% |
| **Net return** | **+0.20%** |
| Collateral interest **excluded** (§9.3) | 1.31% |

**Costs take 77% of the gross result**, and §9.1's own sweep shows how little headroom that leaves:

| `c` | 0bp | **5bp** | 10bp | 20bp |
|---|---|---|---|---|
| Net return | +0.66% | **+0.20%** | −0.26% | −1.18% |

A result that is positive at 5bp and negative at 10bp is not robust to a cost assumption that a real
desk would argue about.

The collateral line is worth stating plainly because it is larger than everything else in the table:
a dollar-neutral book over 2002–2015 would have earned about **1.31%/yr** on posted collateral. §9.3
excludes it deliberately so the series is a genuine excess return and the Sharpe ratio does not
double-count — and `tests/test_costs.py` asserts the exclusion in both directions.

---

## 5. Beta/alpha decomposition (§10)

| Alpha measured against | Alpha/yr | 95% CI | t (NW) | R² |
|---|---|---|---|---|
| Market only (SPY) | +0.95% | [−2.59%, +4.23%] | +0.63 | 0.035 |
| Market only (FF `Mkt-RF`) | +0.89% | [−2.65%, +4.16%] | +0.59 | 0.037 |
| **Market + momentum (FF `MOM`)** | **−0.29%** | **[−3.27%, +2.54%]** | **−0.20** | **0.306** |
| Market + sector-momentum proxy | +0.84% | [−2.69%, +4.22%] | +0.55 | 0.131 |
| Market + momentum + size + value | −0.39% | [−3.16%, +2.05%] | −0.32 | 0.406 |

**Alpha is statistically indistinguishable from zero at every rung**, which §10.2 is explicit is a
legitimate finding rather than a failure. But the interesting number is R²: adding a momentum factor
takes it from **0.035 to 0.306**, and alpha goes *negative*. §10.3 wrote the conclusion in advance —
*if alpha vanishes once momentum is included, the honest conclusion is that the macro variables
contribute nothing beyond the momentum signal* — and that is what the data says.

The two momentum controls disagree in magnitude and it is worth saying why. French's `MOM` is
cross-sectional single-stock momentum (β = +0.25) and absorbs most of the strategy's variance; the
panel-derived sector-momentum proxy (β = +0.33) absorbs less (R² 0.131). They are different objects
— one is built from thousands of stocks, the other from the nine ETFs this strategy actually trades
— and reporting both was the point of v2.8 item 2. The conclusion is the same under either: whatever
this strategy is doing, a momentum factor explains most of it.

**Realized beta is −0.097**, inside §10.2's ±0.2 band, so the book is market-neutral in practice on
this window. §10.1's specific worry — long tech, short utilities, a disguised market position — does
**not** bite here, and hedging moves the Sharpe from **+0.094 to +0.316** rather than collapsing it
(the small negative beta was a mild drag in a rising market). This is precisely the check that
cannot be assumed and must be re-run in Phase 5: the test window is where a sustained bull market
and the persistent long-XLE/short-XLF tilt Phase 3 flagged would coincide.

---

## 6. §12.1 — the permutation null for the selection procedure

This is the exhibit that answers the question the user asked for and that everything else circles.

Selecting the largest of twelve noisy estimates biases that maximum upward, and no bootstrap around
the selected winner corrects for it — the bootstrap resamples months, not the selection. So the null
was simulated directly: permute the target panel across months, re-run all twelve §7.4
configurations walk-forward, score each on the validation period, record the maximum. **500 draws,
pre-registered in v2.8 before the test was run.**

| Under a true null of no skill anywhere in the grid | Best-of-twelve validation Sharpe |
|---|---|
| Median | **+0.442** |
| 90th percentile | **+0.867** |
| 95th percentile | **+0.982** |
| Maximum over 500 draws | **+1.428** |
| Share of draws positive | **93%** |
| | |
| **Observed selected Sharpe** | **+0.836** |
| **Percentile within the null** | **88th** |
| **Empirical p-value** | **0.116** |

**Read the 93% first.** Under a null where *no configuration has any skill at all*, simply taking the
best of twelve produces a positive validation Sharpe 93% of the time, with a median around +0.44.
The positive number Phase 3 reported is what this procedure does by construction.

The observed +0.836 sits at the 88th percentile — pure noise beats it about one time in nine. This
is a statement about the **procedure**, not a prediction about how `ridge_36` will behave
out-of-sample. What it establishes is that the *selection* is not evidence of skill.

It also corroborates the three Phase 3 caveats independently: those said the selection did not
replicate across eras and rested on five months; this says the whole selection step produces numbers
like +0.836 from noise routinely.

---

## 7. Specification uncertainty (§12)

192 configurations — 4 windows × 3 models × 4 momentum lookbacks × 4 breadths — on the 71 months
they all share.

| | All 192 | Dollar-neutral 144 |
|---|---|---|
| Median Sharpe | −0.170 | −0.313 |
| IQR of Sharpe | 1.011 [−0.519, +0.492] | — |
| Share with positive Sharpe | 45.8% | — |
| Share with positive alpha | 27.6% | 29.9% |
| Share with \|t(α)\| > 2 | 21.9% | — |

§12's own interpretation rule applies without modification: *if the locked configuration sits in the
middle of a distribution that straddles zero, the correct conclusion is that this strategy's
performance is not robust to specification choices.* It does, and it is not.

Which axis moves the answer (median Sharpe):

| Axis | Values |
|---|---|
| Model | ols −0.201, pooled_ridge −0.175, **ridge +0.076** |
| Window | 120 −0.332, **36 +0.377**, 60 +0.044, expanding −0.550 |
| Momentum lookback | 1 −0.187, 3 −0.194, **6 +0.169**, 12 −0.196 |
| Breadth | 1/1 −0.177, 2/2 −0.301, 3/3 −0.413, **long-only-2 +0.745** |

Two cautions. `long-only-2` is a *funded equity book* over 2009–2015 and its +0.745 is a bull market,
not a signal — it is scored on a funded basis and is not comparable to the dollar-neutral rows.
And the locked configuration's Sharpe **on these 71 months is +0.512**, at the 78th percentile of
the grid — a different number from the +0.026 it scores over its own 164 months, because the window
is different. The two must never be quoted as the same figure.

**No per-configuration intervals**, per v2.8 item 6: these are point estimates on the same months,
and the exhibit measures dispersion under specification choice, not sampling error.

---

## 8. Feature ablations (§11.5)

Paired bootstrap, base and ablated resampled on the same months.

| Removed | Base Sharpe | Ablated | ΔSharpe | 95% CI | Excludes 0 |
|---|---|---|---|---|---|
| d_2y_bp | +0.026 | −0.189 | **−0.215** | [−0.494, −0.006] | **yes** |
| d_credit_bp | +0.026 | −0.075 | −0.101 | [−0.369, +0.168] | no |
| oil_ret | +0.026 | −0.033 | −0.059 | [−0.285, +0.181] | no |
| momentum | +0.026 | −0.014 | −0.040 | [−0.285, +0.217] | no |
| d_slope_bp | +0.026 | −0.009 | −0.035 | [−0.245, +0.168] | no |

Every feature's removal makes things slightly worse and only Δ2Y's interval excludes zero — barely,
at an upper bound of −0.006. **These are five uncorrected comparisons**, so roughly one in five would
be expected to exclude zero by chance at a 5% level. No row here is quoted as a discovery and none
is the basis of any claim.

Note the ordering: removing **momentum** costs the model almost nothing (−0.040), which sits oddly
next to §10.3's finding that momentum explains 30% of its variance. The resolution is that the model
holds momentum exposure whether or not momentum is in its feature set — the macro features are
themselves correlated with the sector momentum they are being fitted against.

---

## 9. What the engine itself proved (§16)

**All thirteen §16.1 and §16.2 items are asserted. The test suite has no skips**, down from 7 at
Phase 3 and 9 at Phase 1.

The single most informative engine check is §16.2 item 2, on 1,000 random-ranking seeds:

| | Measured | Expected if the engine is correct |
|---|---|---|
| Mean gross return | **−0.015%/yr** | ≈ 0 |
| Mean cost drag | **1.132%/yr** | > 0 |
| Mean net return | **−1.147%/yr** | ≈ minus the cost drag |

Random rankings earn nothing and still pay to trade, to within 1.5bp/yr. That is what establishes
that the engine charges what it claims to charge — and a zero-cost control run confirms the net
equals the gross exactly when `c = b = 0`.

Retired this phase: §16.1 item 1's portfolio-weight clause, item 4 (carried weights), item 5 (costs
charged on every weight change, asserted in both directions), item 8 (the hedge ratio never uses the
month it hedges); §16.2 items 2, 4 and 5.

---

## 10. §15 discipline, and one thing that had to be fixed

Phase 4 read nothing from 2016–2025. `walk_forward` bounds target months at the pre-test boundary
and raises past it; `select_configuration` refuses any non-validation table. **No `RUN_LOG.md`
entry.**

**One reproducibility hole was found and closed.** Fetching the §10.3 factor snapshot also produced
fresh `prices` and `macro` snapshots dated 2026-07-31, and `config.yaml: snapshot_date` was `null` —
"newest available". Phases 0–3 would silently have moved onto a different price pull. This is exactly
what §4.1 warns about, so:

- `snapshot_date` is now **pinned** to `"2026-07-31"`, which §4.1 says is what a reproducible re-run
  uses;
- the two pulls were **measured** against each other before pinning: over the pre-test window they
  differ by at most **2.3e-06**, in momentum columns only, from re-adjusted closes;
- Phases 0, 2 and 3 were **re-run** on the pinned snapshot and every reported number reproduces —
  the hard gate (XLE t = +7.05; XLU F = 7.918, p = 0.00049, n = 203), the Scenario Lab coefficient
  table, and the §7.4 selection (`ridge_36`, +0.836, 53% at the α ceiling, +0.140 without five
  months).

---

## 11. The caveats carried with `ridge_36`

Per your instruction and v2.8 item 8, these are a **computed artifact**
(`locked_configuration_caveats.csv`) with **four rows**, embedded in every Phase 4 provenance block
and asserted present by `tests/test_ranking.py`. They are required in the README and in any phase
report that quotes the configuration.

1. **`ridge_36` scores −0.147 on the development period** against +0.836 on the validation period it
   was selected on.
2. **Rank correlation between development and validation Sharpe across the twelve is −0.224** — a
   ranking that does not replicate between adjacent halves of the same sample is a ranking of noise.
3. **Selection-period Sharpe falls from +0.836 to +0.140** when the five largest-magnitude months of
   sixty are removed.
4. **§12.1's null puts the selection at the 88th percentile of pure noise** (median +0.442 over 500
   draws, positive in 93% of them, empirical p = 0.116), so the selection is not distinguishable from
   chance. This is the strongest of the four: the first three say the selection did not replicate,
   this one says how often chance alone does as well.

**Where they are read.** Both the run script and the notebook now print the whole block **before the
first Sharpe ratio**, not after the last one — `scripts/run_phase4.py` opens with a banner block, and
`notebooks/04_backtest.ipynb` §0 sits ahead of the backtest table. A reader who meets the headline
number first has already formed an impression by the time the qualification arrives.

**The fourth row is emitted even when §12.1 has not been run**, marked `not_computed` with a pointer
to `scripts/run_selection_null.py`, so the row count is fixed at four and "not run" can never be
mistaken for "nothing to report". `test_the_selection_null_caveat_is_emitted_even_when_the_null_is_
missing` asserts both branches.

The selection stands — it was made by the pre-registered §7.4 procedure and a configuration's own
performance profile is not grounds to reselect.

---

## 12. What Phase 5 inherits

- A complete, tested backtest that changes window by one argument: `walk_forward(...,
  end=test_end, allow_test_window=True)`, and the same for `realized_rotation` and the §12/§12.1
  exhibits.
- The locked specification `ridge_36` at 2/2 breadth, with four caveats attached to it.
- A pre-registered expectation worth writing down before the run, in the spirit of §13.2's: **§10.1's
  beta warning has not yet bitten.** Realized beta is −0.097 pre-test, but Phase 3 showed the model
  is long XLE and XLY and short XLF and XLU far more often than chance, and 2016–2025 is where that
  tilt meets a sustained bull market. If the unhedged Sharpe looks healthy and the hedged one
  collapses, §10.1 called it.
- The four §13.2 stress episodes whose realized side is still `pending_phase5`.
- §11.4's with-and-without-2020 comparison, which only has a subject on the test window.
- A `RUN_LOG.md` entry to write, with date and commit hash, for the single evaluation.

**Nothing is committed.** The working tree holds the Phase 4 additions.
