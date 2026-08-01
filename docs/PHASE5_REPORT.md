# Phase 5 exit report — the locked test run

**Date:** 2026-07-31
**Commit at time of run:** `adc6c46`
**Snapshots:** `prices_20260731.parquet`, `macro_20260731.parquet`, `factors_20260731.parquet`
(SHA256 verified against `MANIFEST.csv`; `config.yaml: snapshot_date` pinned to `2026-07-31`)
**Design changes:** DESIGN.md **v2.9**, five entries — two plumbing arguments, an output-location
rule, one deferral released, and new §17.9. **No locked parameter, gate threshold, feature, period
boundary, cost parameter, or selected configuration moved**, before or after the numbers were seen.
**Locked test window:** **evaluated, once.** `RUN_LOG.md` carries a pre-registration written before
the run and the results appended to the same entry.
**Artifacts:** `outputs/test_window/`. Phase 4's pre-test artifacts in `outputs/` are untouched.
**Tests:** **325 passed, 0 skipped, 1 deselected** (network-marked), up from 324 at Phase 4 — one
new test asserting that v2.9's `start` bound scopes months without moving an estimate.

---

## 1. Verdict in one paragraph

The locked `ridge_36` configuration **lost money out of sample**: **−1.15%/yr net, Sharpe −0.128
(95% CI −0.737 to +0.557)** over 120 months, with a hit rate of exactly **0.500** and a mean
Spearman IC of **+0.019**. The interval is wide enough that the correct statement is *no detectable
edge in either direction*, not *a detectable disadvantage*. The result was **already negative gross**
(−0.42%/yr), so this is not a cost story. Alpha is negative at every rung and significant at none:
**−2.63%/yr (t = −0.79)** against the market, **−3.75%/yr (t = −1.18)** against market plus
momentum. Three of six §14 baselines beat it — including plain OLS and equal-weight long-only —
and §14's stated bar of beating momentum-only by a margin exceeding the noise **fails in substance**,
since −0.128 against −0.187 on 120 months is inside the noise and both are negative. §12.1's
permutation null, computed in Phase 4 before this window was opened, had already established that
the selection procedure produces a positive number from pure noise **93% of the time**; the
out-of-sample result is consistent with that and adds nothing to the case for the model. The one
exhibit that came out positive is §13.2's scenario check, which is also the weakest powered.

---

## 2. What was run, and the three arguments that changed

`scripts/run_phase5.py` is Phase 4's machinery with `start=2016-01-01`, `end=2025-12-31`,
`allow_test_window=True`.

| §21 Phase 5 item | Status | Artifact (`outputs/test_window/`) |
|---|---|---|
| Backtest of the locked configuration (§8, §9) | complete, 120 months | `performance_summary.csv`, `portfolio_returns.csv` |
| §14's six baselines, shared months | complete | `baselines.csv` |
| §9 cost decomposition and `c` sweep | complete | `cost_summary.csv` |
| §10.2/§10.3 nested decomposition | complete, five rungs | `risk_decomposition.csv` |
| §10.4 rolling beta, §10.5 hedged variant | complete | `rolling_beta.csv`, `hedged_variant.csv` |
| §11.4 concentration, asked of 2020 | complete | `concentration.csv` |
| §11.5 ablations with intervals | complete | `ablations.csv` |
| §12's 192 configurations, test window | complete, all on 120 shared months | `specification_distribution.csv` |
| §14's random-ranking null, 1,000 seeds | complete | `random_ranking_distribution.csv` |
| §13.2's four `pending_phase5` episodes | **released** | `stress_scenario_rotation.csv`, `stress_scenario_comparison.csv` |
| Locked-configuration caveats (v2.8 item 8) | complete, four rows, printed first | `locked_configuration_caveats.csv` |
| §20 one-page summary | complete | `README.md` |
| `RUN_LOG.md` entry | complete, pre-registered then filled in | `RUN_LOG.md` |

**§12.1's permutation null was deliberately not re-run.** §12.1 is explicit that it is "a statement
about the **procedure**, not about the strategy" — about what best-of-twelve produces on the
validation months the selection was made on. Permuting the test window would answer a question §12.1
does not ask. Its Phase 4 result is carried forward verbatim into the caveats artifact and the
provenance block.

**Why a separate output directory.** §17.8 already required that pre-test and test numbers never be
quoted as the same figure. Writing to `outputs/test_window/` makes conflating them impossible rather
than merely discouraged, and leaves Phase 6 able to serve both windows side by side.

---

## 3. The backtest (§8, §9, §14)

120 months, 2016-01 → 2025-12, all seven series on the same months, every book rebuilt and re-costed
on that window.

| Strategy | Ann. return | Sharpe | 95% CI | Hit | Max DD | Basis |
|---|---|---|---|---|---|---|
| equal_weight_long_only | +10.83% | **+0.731** | [+0.29, +1.34] | 0.65 | −23.8% | funded |
| ols | −0.06% | −0.007 | [−0.61, +0.62] | 0.53 | −23.6% | excess |
| macro_only | −0.92% | −0.104 | [−0.71, +0.57] | 0.47 | −36.0% | excess |
| **ridge_36 (locked)** | **−1.15%** | **−0.128** | **[−0.74, +0.56]** | 0.50 | −40.1% | excess |
| momentum_only | −1.68% | −0.187 | [−0.79, +0.33] | 0.47 | −23.8% | excess |
| historical_average | −1.87% | −0.219 | [−0.82, +0.43] | 0.47 | −32.7% | excess |
| random_ranking (median seed) | −1.70% | −0.254 | [−0.87, +0.38] | 0.43 | −33.0% | excess |

Four things to read off this table.

**The model is negative and its interval spans most of the plausible range.** −0.128 [−0.74, +0.56]
on 120 months is a null result stated precisely, not a demonstration that the strategy loses money.

**§14's bar fails in substance.** §14 requires beating momentum-only "by a margin exceeding the
noise". The model does beat momentum-only — −0.128 against −0.187 — but by 0.06 of a Sharpe against
a standard error near 0.32, and from below zero. Pre-test this was flagged as clearing the bar "only
on a technicality"; out of sample the technicality is thinner still.

**Plain OLS beat the regularized model it was a baseline for**, at −0.007. §7.2's whole premise is
that Ridge helps on noisy data. On this window it did not, which is one more line of evidence that
what was being fit was noise.

**Equal-weight long-only is the honest reminder.** +0.731 on a funded basis, net of the risk-free
rate per §9.3 — buying all nine sectors and holding was the best thing on this table by a wide
margin, and required no model at all. Its −23.8% drawdown is the COVID crash.

**Worst drawdown belongs to the model, at −40.1%**, deeper than any baseline including the random
one. That is not a claim of significance; it is what a 9%-vol book with no edge and 0.88/month
turnover does over ten years.

---

## 4. Costs (§9) — and why this is *not* a cost story

| Component | Annualized |
|---|---|
| Turnover | 0.883 /month |
| Trading (§9.1, `c = 5bp`) | 0.53% |
| Borrow (§9.2, `b = 40bp/yr`) | 0.20% |
| **Total drag** | **0.73%** |
| **Gross return** | **−0.42%** |
| **Net return** | **−1.15%** |
| Collateral interest **excluded** (§9.3) | 2.26% |

| `c` | 0bp | **5bp** | 10bp | 20bp |
|---|---|---|---|---|
| Net return | −0.62% | **−1.15%** | −1.68% | −2.74% |

Pre-test, costs took **77% of a positive gross result** and the story was "a small edge does not
survive frictions". **That story does not apply here.** The gross number is already negative:
costs deepened a loss rather than consuming a gain. Saying otherwise would be the more flattering
description and the data does not support it.

The collateral line is again the largest number in the table — a dollar-neutral book over 2016–2025
would have earned about **2.26%/yr** on posted collateral — and §9.3 excludes it deliberately so the
series is a genuine excess return and the Sharpe ratio does not double-count.

---

## 5. Beta/alpha decomposition (§10) — the pre-registered check, and a pre-registered miss

| Alpha measured against | Alpha/yr | 95% CI | t (NW) | R² |
|---|---|---|---|---|
| Market only (SPY) | −2.63% | [−8.61%, +3.81%] | −0.79 | 0.028 |
| Market only (FF `Mkt-RF`) | −2.32% | [−8.09%, +3.94%] | −0.72 | 0.025 |
| **Market + momentum (FF `MOM`)** | **−3.75%** | **[−9.59%, +2.32%]** | **−1.18** | **0.211** |
| Market + sector-momentum proxy | −2.38% | [−8.10%, +3.89%] | −0.74 | 0.032 |
| Market + momentum + size + value | −3.89% | [−9.05%, +1.38%] | −1.45 | 0.259 |

**Alpha is negative at every rung and statistically indistinguishable from zero at every rung.** R²
rises 0.028 → 0.211 when French's momentum factor enters, the same pattern as pre-test: a momentum
factor explains most of what the strategy is doing. §10.3's pre-written conclusion — *if alpha
vanishes once momentum is included, the macro variables contribute nothing beyond the momentum
signal* — holds, with the added detail that there was no positive alpha to vanish.

**§10.1's warning did not bite, and that was pre-registered the other way.** `RUN_LOG.md`'s Phase 5
pre-registration predicted realized beta would move and might exit §10.2's ±0.2 band, with the
unhedged-vs-hedged comparison as the informative exhibit. Measured:

- **Realized beta +0.099** — inside the band. The book was market-neutral in practice.
- **Hedging made it worse**: Sharpe **−0.231 → −0.405** over the 84 months with a full trailing
  window (mean trailing beta +0.095). The small positive beta was a mild *help* in a rising market,
  not a disguised long position.

§10.1's specific scenario — long tech, short utilities, hidden market exposure inflating a Sharpe —
**did not materialize on either window this project measured**. That is a miss on the prediction and
a success for the check: without §10 the sentence "the book was genuinely market-neutral" would have
been an assumption rather than a measurement. §10.5 calls this comparison one of the most
informative outputs in the project and it earned that here by ruling something out.

---

## 6. §11.4 concentration — the 2020 question inverts

| Basis | n | Sharpe | Mean monthly | Median monthly |
|---|---|---|---|---|
| All months | 120 | **−0.128** | −0.096% | +0.016% |
| Excluding five largest-magnitude months | 115 | **+0.146** | +0.092% | +0.078% |
| **Excluding calendar 2020** | 108 | **−0.389** | −0.274% | −0.071% |

Five largest-magnitude months: **2021-02 −8.32%, 2022-01 −7.99%, 2022-10 +6.44%, 2016-11 −6.32%,
2020-11 −5.93%.**

§11.4 was written expecting 2020 to dominate every statistic. **It does not.** Removing 2020 makes
the result *worse*, and four of the five defining months are the 2016 election reflation, the 2021
value rotation and the 2022 hiking cycle — regime turns, not the pandemic crash. Four of the five
went against the strategy.

The median monthly return is **positive** (+0.016%) while the mean is negative (−0.096%), which is
the signature §11.4 asks to be reported: a handful of large adverse months, not a persistent bleed.

---

## 7. Specification uncertainty (§12) — on the test window

192 configurations — 4 windows × 3 models × 4 momentum lookbacks × 4 breadths — all on the same
**120 months**. §17.8's 71-month caveat does not apply here: by 2016 every window length has ample
history, exactly as §12's module note anticipated.

| | Test window (all 192) | Pre-test (all 192, 71 months) |
|---|---|---|
| Median Sharpe | **−0.041** | −0.170 |
| IQR of Sharpe | **0.565** [−0.182, +0.383] | 1.011 [−0.519, +0.492] |
| Share with positive Sharpe | **44.3%** | 45.8% |
| Share with positive alpha | **13.0%** | 27.6% |
| Share with \|t(α)\| > 2 | 12.5% | 21.9% |
| Dollar-neutral subset median | −0.116 (144 configs) | −0.313 |
| **Locked configuration** | **−0.128, 32nd percentile** | +0.512, 78th percentile |

The distribution is **tighter** than pre-test and centred slightly negative. §12's own interpretation
rule applies verbatim — *if the locked configuration sits in the middle of a distribution that
straddles zero, the strategy's performance is not robust to specification choices* — and here it
applies to a distribution that mostly does not make money at all. Only 13% of configurations produce
positive alpha.

The locked configuration landing at the **32nd percentile** is worth stating plainly and worth *not*
over-reading: a configuration chosen in advance had no reason to land anywhere in particular, and one
draw from a distribution this wide is not informative about the choice.

**No per-configuration intervals**, per v2.8 item 6.

---

## 8. Feature ablations (§11.5)

Paired bootstrap, base and ablated resampled on the same months.

| Removed | Base Sharpe | Ablated | ΔSharpe | 95% CI | Excludes 0 |
|---|---|---|---|---|---|
| momentum | −0.128 | −0.104 | **+0.025** | [−0.149, +0.178] | no |
| d_2y_bp | −0.128 | −0.121 | **+0.008** | [−0.292, +0.283] | no |
| oil_ret | −0.128 | −0.184 | −0.055 | [−0.226, +0.089] | no |
| d_slope_bp | −0.128 | −0.194 | −0.065 | [−0.368, +0.207] | no |
| d_credit_bp | −0.128 | −0.196 | −0.068 | [−0.423, +0.263] | no |

**Not one interval excludes zero**, and the two features whose removal nominally *improves* the
Sharpe are momentum and Δ2Y — the two that mattered most pre-test, with opposite signs. Five
uncorrected comparisons on 120 months; nothing here is a finding in either direction, and the
inversion relative to Phase 4 is itself evidence that the pre-test ablation ordering was noise.

---

## 9. §13.2 — the four withheld episodes, released

v2.6 item 3 deferred the realized side of the four post-2015 stress episodes to "the §15 test-window
run" precisely so they would cost no *additional* look. They are released here, in the same run.

| Episode | In fit window? | Spearman ρ | p | Sign agreement |
|---|---|---|---|---|
| Taper Tantrum (2013) | **yes** | +0.433 | 0.244 | 0.56 |
| **Q4 2018 Selloff** | no | **+0.800** | **0.010** | 0.78 |
| COVID Crash (2020-03) | no | +0.567 | 0.112 | 0.67 |
| **2022 Hiking Cycle** | no | **−0.167** | 0.668 | 0.44 |
| 2023 Banking Stress | no | +0.067 | 0.865 | 0.44 |

**This is the one exhibit in Phase 5 that came out positive, and it is the weakest powered.** Four of
five point the right way; one is individually significant; nine sectors give a rank correlation a
standard error near 0.35; these are five uncorrected tests; and one of the five (taper tantrum) is
inside the coefficients' own fit window and is therefore not an out-of-sample check at all — which
is why v2.6 item 4 put `episode_in_fit_window` on every row.

**The 2022 failure was pre-registered.** The 2026-07-31 Phase 2 `RUN_LOG.md` entry recorded, before
the realized side was computable, that the 2022 hiking-cycle prediction ranks XLK highest because
XLK's Δ2Y coefficient is positive over 1999–2015 (§17.3's wrong-sign era), and that rank agreement
would therefore be poor. It is the only negative ρ of the five. A regime-dependent coefficient
predicted its own failure and then failed on cue.

The overall pattern is consistent with §0's thesis — contemporaneous sensitivity is real, prediction
is not — and it is supporting evidence for it, not a demonstration.

---

## 10. Scoring the pre-registration

`RUN_LOG.md` carries seven pre-registered expectations, written and committed to the log **before**
`run_phase5.py` existed. Scored honestly:

| # | Pre-registered | Outcome |
|---|---|---|
| 1 | Sharpe near zero, CI ≈ ±0.6 | **Right.** −0.128 [−0.737, +0.557] |
| 2 | Alpha ≈ 0, negative once momentum enters | **Right**, and stronger: negative at every rung |
| 3 | Costs take most of a small gross number | **Partly wrong.** Drag was 0.73%/yr as expected, but gross was already negative — no positive result existed for costs to consume |
| 4 | §10.1's beta warning bites; hedged Sharpe collapses | **Wrong.** Beta +0.099, inside the band; hedging made things worse, not better |
| 5 | Baselines invert; momentum-only becomes a hard bar | **Half right.** equal-weight long-only strong as predicted; momentum-only stayed negative, so §14's bar again fails only on a technicality |
| 6 | GICS breaks inside the window | Factual |
| 7 | 2022 hiking cycle rank agreement poor | **Right.** ρ = −0.167, the only negative of five |

Three of seven landed, two partly, two missed. That ratio is the point of pre-registering: the two
misses (§10.1's beta warning and the cost narrative) are both cases where the *more flattering*
story was the one written in advance, and neither was retrofitted after the fact.

---

## 11. §15 discipline

- **One evaluation.** `walk_forward` refuses target months past 2015-12 unless `allow_test_window=True`
  is passed; `run_phase5.py` is the only caller in the repository that passes it.
- **Pre-registration first.** The `RUN_LOG.md` entry was opened with seven expectations and an
  interpretation rule at commit `adc6c46`, before `scripts/run_phase5.py` was written. Results were
  appended to the same entry immediately after the run.
- **Nothing was tuned.** No parameter, threshold, feature, cost assumption or configuration was
  changed as a result of seeing these numbers. §2.4's rule — never set a threshold to what the data
  needs to pass it — had no opportunity to bind, because there was no threshold left to set.
- **Phase 4's artifacts are intact.** Everything new is under `outputs/test_window/`.
- **The window is now spent.** Any further evaluation of 2016–2025 is a second look and must be
  logged as one.

---

## 12. What Phase 6 inherits

- A finished, honestly reported **null result** with intervals on every number, and §17.9 stating
  its limitations in the author's own words.
- Two sets of exhibits that must be displayed side by side and never merged: `outputs/` (pre-test,
  1999–2015) and `outputs/test_window/` (locked test, 2016–2025).
- The four caveats that travel with `ridge_36` wherever it is named, as a computed artifact, and the
  requirement that they be shown **before** the first Sharpe ratio on any page that quotes it.
- The §20 one-page summary at the top of `README.md`, written from measured output.
- The optional full-sample descriptive sensitivity refit (§15, v2.2), which **must** be labelled
  descriptive and never presented as out-of-sample.
- §1's glossary and the six Streamlit pages of §18.2, none of which exist yet — Phase 6 is the whole
  application.
