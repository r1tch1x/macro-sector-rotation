# Phase 2 exit report — historical analysis and the Scenario Lab coefficients

**Date:** 2026-07-31
**Snapshots:** `prices_20260730.parquet`, `macro_20260730.parquet` (SHA256 verified against `MANIFEST.csv`)
**Design changes:** DESIGN.md **v2.6**, seven entries. One corrects a number this document quoted;
the rest record decisions Phase 2 had to make. No estimation choice, locked parameter, gate
threshold, or feature moved.
**Status:** **Complete, with one deliverable deliberately partial.** Tests: **176 passed, 9 skipped,
1 deselected** (from 101 passed at Phase 1).
**Locked test window:** touched narrowly — §13.2 macro factor moves only, no sector returns. Logged
in `RUN_LOG.md`.

---

## 1. Verdict in one paragraph

The Scenario Lab now has coefficients to serve: the §6.1 fit on 1999–2015, which is the same
regression the Phase 0 hard gate passed, in a separate artifact the application reads. Around it
sit four descriptive exhibits, all on the pre-test window. Two produced findings that change what
this project can claim. First, §4.2's justification for the credit feature does not reproduce: the
Baa − Aaa spread correlates **−0.23** with Δ10Y on this panel, not the +0.015 quoted, so it is not
orthogonal to the rate features and the attribution charts separate credit from rates less cleanly
than v2.3 asserted — the *choice* of feature is unaffected, the strength of the claim is not.
Second, the rolling estimates turn §17.3's regime dependence from an XLK anecdote into a property
of the feature set: **only 4 of 36 coefficient paths hold one sign across 144 windows**, and three
of those four are the relationships §6.1 already chose to gate on. One deliverable is partial by
design: §13.2 asks for predicted-versus-realized rotation on five episodes, four of which sit
inside the window §15 reserves for Phase 5, so the realized side of those four is withheld with the
machinery built and the flag ready.

---

## 2. What was delivered

| §21 Phase 2 item | Status | Artifact |
|---|---|---|
| Correlation analysis | complete | `correlations.csv` — 96 pairs (10 feature × feature, 50 feature × sector, 36 sector × sector), each with a bootstrap interval |
| Event studies, expanding-window percentiles (§13.1) | complete | `event_studies.csv`, `event_labels.csv` |
| Rolling contemporaneous coefficients (§17.3) | complete on 1999–2015 | `rolling_sensitivity.csv`, `rolling_sensitivity_windows.csv` |
| GICS break annotations (§17.1) | logic built and tested; **no Phase 2 window spans a break** | `gics_breaks.csv`, `spans_gics_break` column |
| Named stress scenarios (§13.2) | **partial by §15** — factor moves and predictions for all five, realized for one | `stress_scenario_moves.csv`, `_rotation.csv`, `_comparison.csv` |
| **1999–2015 Sensitivity fit for the Scenario Lab (v2.2)** | complete | `scenario_lab_coefficients.csv`, `scenario_lab_fit_summary.csv` |

Everything reproduces from `python scripts/run_phase2.py` in about 30 seconds.

---

## 3. The Scenario Lab coefficients

n = 203 months, 1999-02 → 2015-12. Relative-return response in percent, at the shock sizes §20
quotes:

| Sector | Δ2Y +50bp | ΔSlope +25bp | ΔCredit +50bp | Oil +10% | R² |
|---|---|---|---|---|---|
| XLF | +0.22 | +0.67 | −1.01 | −0.60 | 0.036 |
| XLK | **+1.99** | +0.03 | −0.96 | +0.19 | 0.077 |
| XLE | −0.17 | −0.22 | +2.54 | **+2.89** | 0.286 |
| XLI | +0.56 | +0.31 | −0.03 | −0.06 | 0.015 |
| XLU | −1.71 | **−1.98** | +1.79 | −0.47 | 0.161 |
| XLB | +0.85 | +0.61 | −0.96 | +0.44 | 0.052 |
| XLP | −1.85 | −0.49 | +1.77 | −0.64 | 0.162 |
| XLV | −0.91 | −0.19 | +0.10 | −0.65 | 0.092 |
| XLY | +0.07 | +0.38 | −0.96 | −0.89 | 0.095 |

These are the *same estimates* the hard gate passed — §15 puts the gate window and the Scenario Lab
window both on 1999–2015 — and `test_the_scenario_lab_serves_gate_passing_coefficients` asserts the
identity, so a future edit that moves one window cannot ship ungated coefficients to the
application. They live in a separate file so the app never depends on a Phase 0 artifact.

**The soft checks on this window** (§6.1, reported and never asserted):

| Check | Expected | Observed | Verdict |
|---|---|---|---|
| XLF on ΔSlope | + | β = +0.000269, t = **+1.04** | right sign, indistinguishable from zero |
| XLF on ΔCredit | − | β = −0.000201, t = **−0.47** | right sign, indistinguishable from zero |
| XLK on Δ2Y | − | β = +0.000398, t = **+2.72** | **wrong sign, significantly so** |

The XLK result is §17.3's regime dependence measured on the exact window the application will
serve. **The Scenario Lab will tell a user that a rate rise helps technology.** That is what
1999–2015 says, it is the opposite of the textbook duration argument, and §17.3 now carries the
rolling evidence that the sign only turns after 2016. This needs a visible caveat on the Scenario
Lab page, not a footnote in the methodology.

---

## 4. Correlations — and a correction to §4.2

### 4.1 The credit feature is not orthogonal to rates

§4.2 justified `DBAA − DAAA` over `BAA10Y` with a measured correlation against Δ10Y: **+0.015**
versus **−0.245**. Neither figure reproduces from the pinned snapshot on any window.

| Candidate | Δ10Y corr., 1999–2015 | Δ10Y corr., full panel | Daily, 1999+ |
|---|---|---|---|
| **`DBAA − DAAA` (used)** | **−0.230** (CI [−0.373, −0.079]) | −0.204 | −0.041 |
| `BAA10Y` (rejected) | **−0.524** | −0.458 | −0.435 |

The daily Baa − Aaa figure is the only one close to +0.015 in spirit, and the features are monthly
changes on month-end anchors, so the monthly number governs.

**What survives:** the decision. `BAA10Y` is roughly twice as Treasury-contaminated on every window
measured, which is exactly what v2's change #4 rejected it for. **What does not survive:** the
phrase "essentially orthogonal to the rate features". Baa − Aaa carries real negative correlation
with rate changes — economically expected, since rates fall as credit widens in a flight to quality
— and it also correlates **−0.337** with the oil return. The §18.3 attribution charts are therefore
apportioning shared variance by regression conditioning, not measuring independent channels. §17.2
now says so and §4.2 carries the corrected table.

This is the correction I would most want a reader to notice: a number in the design document was
wrong, it was found by building the exhibit that reproduces it, and the conclusion it supported is
weaker than stated but not overturned.

### 4.2 The rest of the feature block

| Pair | Correlation | 95% CI |
|---|---|---|
| Δ2Y × ΔSlope | −0.249 | [−0.465, +0.021] |
| ΔCredit × Oil | −0.337 | [−0.476, −0.148] |
| Δ2Y × Oil | +0.157 | [−0.012, +0.309] |
| ΔSlope × ΔCredit | −0.030 | [−0.310, +0.186] |

Mild collinearity throughout; nothing that threatens identification. The strongest feature-sector
relationship is the one the gate is built on — oil with XLE relative return at **+0.513**
[+0.338, +0.654].

Sector relative returns have a **median pairwise correlation of −0.082**, ranging from −0.605
(XLK/XLP) to +0.559 (XLU/XLP). Low average correlation is the precondition for any cross-sectional
ranking to have room to work; that it holds says nothing about whether a model can exploit it.

---

## 5. Rolling coefficients — regime dependence, generalized

144 fitted windows of 60 months, ending 2003-12 through 2015-12. One window was skipped rather than
fitted short: the first contains 1999-01, whose feature values are undefined by construction (a
first difference has no predecessor).

**Only 4 of 36 sector × feature paths hold a single sign across all 144 windows:**

| Path | Sign | Median | Range |
|---|---|---|---|
| XLE on oil | positive in 144/144 | +0.283 | +1.36% to +4.94% per 10% oil |
| XLU on ΔSlope | negative in 144/144 | −0.000742 | — |
| XLP on Δ2Y | negative in 144/144 | −0.000350 | — |
| XLV on Δ2Y | negative in 144/144 | −0.000287 | — |

The other 32 change sign somewhere. Two conclusions:

1. **Regime dependence is a property of the feature set, not of XLK.** Any single-number
   sensitivity is an average over regimes that disagree with each other. The Scenario Lab has to say
   this on the page, not in the methodology.
2. **The two hard gates picked the durable relationships.** XLE-on-oil and XLU-on-the-long-end are
   two of the four survivors, and XLP — v2.3's named corroborator for the utilities gate — is a
   third. That ordering was fixed in v2.1/v2.3, before any of these paths were computed, so the
   agreement is independent support rather than a post-hoc rationalization.

XLE's oil loading is the strongest evidence the pipeline is sound: positive in every window,
interval excluding zero in **141 of 144**, ranging +1.36% to +4.94% per 10% oil move.

**XLK's path within this window is stable and positive throughout** — +3.1% per 50bp on windows
ending 2004–2005, +0.6% by 2015, interval excluding zero in 62 of 144 windows and negative in none
of them. The textbook sign never appears before 2016. Whether the post-2016 flip is a regime change
or the September 2018 constituent change (§17.1) is not separable with this data, and §17.3 now
says so.

**On the GICS annotations.** Both break dates postdate every window Phase 2 may estimate on, so
every `spans_gics_break` flag is `False` — because of the calendar, not because the flag is inert.
Since a flag that never fires in production is indistinguishable from a broken one, the logic is
exercised against synthetic windows straddling 2016-09 and 2018-09, and asserted per-ticker so a
window is marked only for the ETF whose constituents changed. Phase 6 inherits a tested annotation.

---

## 6. Event studies

Expanding-window percentiles, `MIN_HISTORY_MONTHS = 60` (§7.3's locked window, reused so the value
was not chosen by counting the events it produced). Labelling starts 2004-01. An event at `t` is
scored on `t+1`, and `t+1` must lie inside the period — without that, the fixture's last month
would be scored on a return from the locked test window.

| Category | Events | Category | Events |
|---|---|---|---|
| Credit widening | 20 | Curve steepening | 14 |
| Curve flattening | 16 | Credit tightening | 14 |
| Oil down | 13 | Oil up | 7 |
| **Rates up** | **5** | **Rates down** | **4** |

**The rate categories are nearly empty, and that is the honest output of the required definition.**
The most extreme Δ2Y months in this sample arrive in 2001 and 2008; the post-2009 zero-rate era
never reaches the bar they set, so the expanding decile stops firing. A full-sample threshold would
produce a comfortable ~14 events per category by using the future to set the bar, which is exactly
what §13.1 forbids. Statistics on 4 observations are reported with their count attached and are
claimed for nothing.

**21 of 72 sector × category cells have a mean-return interval excluding zero.** Against ~4 expected
by chance at 5% across 72 uncorrected cells, that is more than noise — but no individual cell is
quoted here as a discovery, and §17.5 records the multiplicity caveat in writing. The pattern that
repeats rather than the extremes of the list:

- **XLF underperforms next month after every kind of extreme month** — rate falls (−4.03%), oil
  falls (−3.19%), curve flattening (−2.84%), curve steepening (−2.75%) — all four intervals
  excluding zero. Financials lag after macro turbulence regardless of its direction.
- **XLU and XLP outperform after large oil declines** (+3.04% and +2.03%), consistent with the
  defensive rotation their sensitivity coefficients already imply.
- **XLE underperforms after large oil *increases*** (−2.26%), which is the opposite sign to its
  contemporaneous loading. Descriptive only, and precisely the kind of reversal §6.3 warns against
  reading as predictive.

---

## 7. Stress scenarios — and what §15 forced

§13.2 asks for predicted rotation against what actually happened, for five episodes, and calls it a
genuine out-of-sample check. Four of the five lie inside the window §15 reserves for a single
evaluation in Phase 5.

**The split taken** (recorded as v2.6 change #3):

| Component | Phase 2 | Phase 5 |
|---|---|---|
| Factor moves — macro only | **all five** | — |
| Predicted rotation from 1999–2015 coefficients | **all five** | — |
| Realized rotation, rank agreement | **taper tantrum only** | the other four |

Factor moves read test-window macro. That is disclosed in `RUN_LOG.md`, and the reasoning is that a
yield-curve move carries no information about which sector outperformed — it is the input side of
the scenario, and the Scenario Lab needs usable presets. Realized sector returns are outcome data
and are the thing §15 protects, so those wait. The comparison machinery is complete and runs end to
end on the one episode that predates the window; Phase 5 passes one flag.

**Factor moves, all five:**

| Episode | Window | Δ2Y | ΔSlope | ΔCredit | Oil |
|---|---|---|---|---|---|
| Taper Tantrum | 2013-05 → 06 | +14bp | +68bp | +20bp | +3.4% |
| Q4 2018 Selloff | 2018-10 → 12 | −33bp | −3bp | +25bp | −38.3% |
| COVID Crash | 2020-03 | −63bp | +20bp | +109bp | −54.3% |
| 2022 Hiking Cycle | 2022-01 → 10 | +378bp | −120bp | +54bp | +14.9% |
| 2023 Banking Stress | 2023-03 | −75bp | +31bp | +15bp | −1.6% |

**Predicted rotation:**

| Episode | Predicted best | Predicted worst |
|---|---|---|
| Taper Tantrum | XLB (+1.67%) | XLU (−5.29%) |
| Q4 2018 Selloff | XLP (+4.62%) | XLE (−9.65%) |
| COVID Crash | XLP (+9.28%) | XLE (−10.09%) |
| 2022 Hiking Cycle | **XLK (+14.16%)** | XLP (−10.69%) |
| 2023 Banking Stress | XLP (+2.80%) | XLK (−3.27%) |

**The one check that can run: the taper tantrum.** Spearman ρ = **+0.433** (p = 0.244), sign
agreement 5 of 9 sectors. And it is **in-sample** — May–June 2013 sits inside the coefficients' fit
window, so this is not out-of-sample evidence and is not offered as any. The output carries
`episode_in_fit_window` so a reader cannot mistake it.

**A pre-registered expectation for Phase 5**, recorded in DESIGN.md §13.2 and `RUN_LOG.md` before
the check is run: the 2022 hiking-cycle prediction ranks XLK *highest*, driven by the positive
Δ2Y coefficient §17.3 identifies as the wrong-sign era. Rank agreement for that episode should be
expected to be poor. If it is, that is evidence for §17.3's regime dependence, not against the
pipeline.

---

## 8. Testing

**176 passed, 9 skipped, 1 deselected**, up from 101 passed at Phase 1. The nine skips are unchanged
— §16 items with no subject before Phases 3–4, each naming its blocker.

New coverage: **75 tests** across six files (18 event study, 22 historical analysis, 22 stress
scenarios, 6 metrics, 5 look-ahead, 2 expected signs), weighted toward negative cases on the principle Phase 1
established: a guarantee nothing can violate is not a guarantee.

| Guarantee | Positive case | Negative case |
|---|---|---|
| Expanding percentiles (§13.1) | rank = share of history at or below; unchanged when the future is rewritten | full-sample ranking labels *different* months — so the definition is load-bearing |
| Event outcome boundary | outcome is `t+1` and inside the period | the period's final month is never an event |
| Rolling windows read only themselves | a window's coefficients match a hand-refit on its months | rewriting everything outside a window leaves it identical |
| Incomplete rolling windows | fitted windows all have full `n_obs` | blanking one month removes all 24 windows containing it, rather than shrinking them |
| GICS break flags (§17.1) | fires on synthetic windows spanning 2016-09 / 2018-09, per ticker | does not fire before, after, or for other sectors; no Phase 2 window fires |
| Scenario accumulation | bp sums, oil compounds | summing oil gives a *different* number (+100% vs +159%) |
| §15 realized-return gate | default withholds the four post-2015 episodes | opening the flag changes the output — otherwise the gate is decoration |
| Scenario Lab identity | serves the same regression the hard gate passed | asserted against `phase0_gate_period`, so the windows cannot drift apart |
| Rank comparison | perfect prediction scores ρ = +1 | reversed prediction scores ρ = −1 |
| Two-model separation (§6.1) | — | correlations *and* rolling fits both raise on a momentum feature |

`tests/test_no_lookahead.py` gained five tests for the three new estimators and its §16.1 status
table is updated; CLAUDE.md requires new estimation code to ship with coverage there.

---

## 9. What Phase 2 could not do, and why

| Not done | Reason | Unblocked by |
|---|---|---|
| Rolling coefficients past 2015 | §15; §15's own fit table assigns the full-sample descriptive refit to Phase 6 | Phase 6 |
| A rolling chart showing a GICS break | both breaks postdate the estimable window | Phase 6 |
| Realized rotation for four §13.2 episodes | §15 — outcome data inside the locked window | Phase 5 |
| An out-of-sample check on the Sensitivity Model | the only currently computable episode is in-sample | Phase 5 |
| Reproducing §4.2's +0.015 | not reproducible on any window from the pinned snapshot; corrected instead | — |
| Figures | §21 assigns the interface to Phase 6; artifacts carry everything a chart needs, including the break dates | Phase 6 |

---

## 10. Carried into later phases

- **The Scenario Lab must caveat XLK.** It will serve a coefficient saying rate rises help
  technology. True of 1999–2015, false after, and §17.3 has the rolling evidence. A page-level
  caveat, not a methodology footnote.
- **Attribution charts are not independent channels** (§17.2, v2.6). Credit correlates −0.23 with
  Δ10Y and −0.34 with oil. Report contributions; do not describe them as separate causes.
- **Phase 5 opens two gates together:** `realized_rotation(..., allow_test_window=True)` and the
  backtest run. Both belong in one `RUN_LOG.md` entry.
- **Phase 6's full-sample refit** is where §17.1's break annotations become visible and where the
  event study's rate categories finally get events, since 2022 supplies them.
