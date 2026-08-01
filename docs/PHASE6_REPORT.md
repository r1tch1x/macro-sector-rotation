# Phase 6 exit report — the application

**Date:** 2026-07-31 (Phase 5 re-run 2026-08-01)
**Commit at time of run:** `1c988ab`
**Snapshots:** `prices_20260731.parquet`, `macro_20260731.parquet`, `factors_20260731.parquet`
(SHA256 verified against `MANIFEST.csv`; `config.yaml: snapshot_date` pinned to `2026-07-31`)
**Design changes:** DESIGN.md **v2.10**, five entries — one page-spec contradiction resolved, one
period name, one new entry point, one artifact-schema correction, one repo-structure update. **No
locked parameter, gate threshold, feature, period boundary, cost parameter, or selected
configuration moved.**
**Locked test window:** **read, not evaluated.** Two training reads, both disclosed in `RUN_LOG.md`.
Phase 5 remains the single §15 evaluation and `outputs/test_window/` was not written to.
**Artifacts:** `outputs/phase6/`, plus a regenerated `outputs/risk_decomposition.csv` (see §4).
**Tests:** **364 passed, 0 skipped, 1 deselected** (network-marked), up from 325 at Phase 5 — 38 new
in `tests/test_app.py` and one new in `tests/test_risk_decomposition.py`.

---

## 1. What was built

Six Streamlit pages against precomputed artifacts, per §18.2:

| Page | Model it reads | What it shows |
|---|---|---|
| 1 — Current Market | Forecast (§6.2) | Latest macro with expanding percentiles, sector momentum, the live ranking for 2026-08, §18.3 drivers |
| 2 — Scenario Lab | **Sensitivity (§6.1)** | Δ2Y / Δ10Y / ΔCredit / oil sliders, five §13.2 presets, rotation, contributions, coefficient intervals, the §13.2 episode check |
| 3 — Backtest | Forecast (§6.2) | The four caveats, §12.1's null, the interval, then the Sharpe; equity curve, monthly returns, drawdown, selections, turnover, costs, all six §14 baselines, §11.4 |
| 4 — Diagnostics | Forecast (§6.2) | The §7.4 grid in both halves, §12's 192-configuration histogram, coefficient heatmap, rolling coefficients with §17.1 breaks, prediction errors, ablations |
| 5 — Risk | Forecast (§6.2) | §10.2/§10.3's nested ladder, rolling beta, hedged vs unhedged |
| 6 — Methodology | Both, stated | §4 sources, §5 features, the timing diagram, §8/§9, §15, all of §17, `RUN_LOG.md` verbatim, §1's glossary |

`streamlit run app.py`. If `outputs/` is stale the app names the missing file and the script that
writes it rather than raising inside a page.

## 2. §18.1's separation, enforced rather than intended

> The model must run independently of the interface. The browser calls the model; it never contains
> model logic.

- Every number is read from a CSV. The only computation any page performs on interaction is
  `scenario_lab.apply_shock` — the single forward pass §18.1 permits by name — which is linear,
  microseconds, and lives in `src/`.
- `tests/test_app.py::test_no_page_imports_an_estimation_module` parses the AST of `app.py` and
  every page module and fails if any of them imports `src.backtest`, `src.forecast_model`,
  `src.specification`, or twelve other estimation modules. The rule is checkable, not aspirational.
- All loaders are `@st.cache_data`; the Scenario Lab's coefficient object is `@st.cache_resource`.

## 3. The three things the design got wrong, and how they were resolved

**§18.2 asked for a momentum control on the Scenario Lab.** §6.1, §6.3 and CLAUDE.md all state that
the Sensitivity Model has no momentum term and that the two models' inputs are never mixed. A
momentum slider there has no coefficient to multiply against, and the only way to make one do
anything is to reach for the Forecast Model's momentum beta — the exact error the architecture
exists to prevent. **The narrower rule won.** `src/scenario_lab.py` refuses at load time any
artifact carrying a feature whose name contains "mom", and any not tagged `purpose = scenario_lab`;
both refusals have negative-case tests. DESIGN.md v2.10 item 1 strikes the sentence.

**§18.2's Page 1 needs a prediction `walk_forward` cannot make.** Its loop requires
`targetable[position + 1]` because every row it emits carries the realized return it is scored
against, and next month has none. New `forecast_next_month` performs the identical arithmetic for
the unobserved month. §15 anticipates exactly this — *"2026 partial-year data appears only on the
Current Market page, never in reported performance"* — and the guarantee is structural: the artifact
has no `realized` column, so nothing on that page can reach a performance metric.

**§19 specified a `run_research.py` that precomputes everything.** It was never built, and it
should not be: an orchestrator that re-runs every phase re-evaluates the locked test window on every
invocation, turning §15's disciplined single look into an accidental one per run. Replaced by
`scripts/run_phase6.py`, one per phase like the other six.

## 4. A defect found in the Phase 4 and Phase 5 artifacts

Wiring Page 5 surfaced a real bug in both phase runners. The §10.3 nested table was written as
`.assign(**tag, **reading)`, where `reading` is `interpretation()` — a description of the
**market-only** rung. Two of its keys collide with per-model columns emitted by
`FactorRegression.row()`, so **every row's `alpha_t_newey_west` was overwritten with the first
rung's value**. The artifact showed five identical t-statistics, and §10.3's key comparison — *does
alpha survive each rung* — could not be read from it at all.

Point estimates, intervals and R² were never affected, which is why it survived four phases: only
the column §10.2 calls "the number that determines whether there is a result" was wrong. §17.8 and
§17.9 quote the **correct** per-model values, having taken them from the console rather than the
file, so nothing reported in the design or the README is wrong — only the artifact was.

- **Fixed** by `single_factor_summary`, which drops the two colliding keys and prefixes the four
  surviving summary columns with `single_factor_`, so every column names its own scope.
- **Regression test** in `tests/test_risk_decomposition.py`, which fails against the old writer.
- **Phase 4 regenerated.** `risk_decomposition.csv` was the only one of 39 files that changed — the
  determinism check — and the restored t-statistics match §17.8 exactly: market only **+0.63**,
  market + momentum **−0.20**.
- **Phase 5 regenerated too**, on explicit authorization, and logged in `RUN_LOG.md` as a
  disclosed mechanical fix. Again `risk_decomposition.csv` was the only one of 18 files that
  changed, and within it 23 of 24 shared columns are byte-identical — every alpha, both CI bounds,
  R², every factor beta and t-statistic. The one value column that moved is `alpha_t_newey_west`:
  five identical −0.79s become −0.79 / −0.72 / −1.18 / −0.74 / −1.45.
- **No stated conclusion changed**, verified rather than assumed. All five restored t-statistics
  match what §17.9, `PHASE5_REPORT.md` and `README.md` already publish — those were written from
  console output, so nothing reported was ever wrong. Every rung remains indistinguishable from
  zero (max |t| = **1.453** against §10.2's threshold of 2.0) and every alpha interval still
  contains zero.
- **The detector is retained as a guard.** `nested_t_statistics_are_flattened` now finds nothing,
  and Page 5 renders the t-column; if the symptom ever recurs the page suppresses it again.

## 5. §21's optional descriptive refit, and what it made visible

§21 permits a full-sample Sensitivity Model refit at Phase 6, "clearly labeled as such and never
presented as out-of-sample". Run on the new `full_sample` period (1999-02 → 2025-12, n = 323), and
tagged `fit_period = full_sample`, `purpose = descriptive_phase6` on every row.

- **Six of 36 sector × feature coefficients change sign** against the 1999–2015 fit the Scenario Lab
  serves: XLK on ΔSlope and oil, XLE on Δ2Y and ΔSlope, XLI on oil, XLY on Δ2Y. §17.3 argued regime
  dependence from XLK's Δ2Y coefficient alone; this is the whole feature set's version of it.
- **480 rolling coefficient rows sit on windows straddling a GICS break.** In Phase 2 that count is
  zero *by calendar* — every window ends before September 2016 — so §17.1's annotation had never
  fired against real data. §17.5 anticipated this: *"Phase 6's full-sample descriptive refit is
  where that becomes visible."* It is.

**The Scenario Lab does not read any of it.** It continues to serve Phase 2's 1999–2015
coefficients, and the loader refuses anything not tagged for it.

## 6. What the pages had to say plainly, and do

§23's sixth criterion is that limitations are stated by the author rather than discovered by the
reader. In an application that is a layout problem, not a prose problem:

- **Page 3 renders the four locked-configuration caveats above the fold**, then §12.1's statement
  and the interval, and only then the Sharpe ratio. A Sharpe shown first and qualified afterwards
  reads as a result with caveats; the same numbers in the other order read as what they are. The
  ordering is asserted in `tests/test_app.py`, so it is part of the page's contract.
- **Page 1 carries the null finding at the same weight as the live ranking.** A live ranking is the
  most persuasive thing this application can display and the least supported by its own evidence.
- **The test window is the default everywhere**, with the pre-test window available for contrast and
  announcing on selection that it is not out-of-sample.
- **`RUN_LOG.md` ships verbatim** on Page 6 rather than summarized.

## 7. Charts

Nine sectors exceeds the eight-slot categorical ceiling, and a generated ninth hue is
indistinguishable from an existing one under colorblind simulation. Sector charts therefore use
**emphasis** (the long/short book in accent, the flat middle in gray) or a **diverging** scale keyed
to the value, with the roles repeated in an adjacent table so identity never rests on color alone.
Signed quantities — contributions, coefficients, monthly returns — are blue↔red on a neutral gray
midpoint. There are no dual-axis charts. The palette was validated as a set against the light
surface the app pins itself to in `.streamlit/config.toml`.

## 8. What only looking at the rendered pages caught

Three defects survived a green test suite and a headless render of every page with every control
moved. All three are the same class — output that is *structurally* correct and *reads* wrong — and
none would have been found without opening the app:

1. **`st.metric`'s delta slot put a green ↑ beside every confidence interval.** Streamlit infers
   the arrow's direction from the leading number of the delta string, so a Sharpe ratio of −0.128
   displayed as "−0.128 ↑ 95% CI [−0.737, +0.557]" — an up-arrow, because the interval text starts
   with "95". `delta_color="off"` greys the arrow but does not remove it. The interval is now a
   caption beneath the value. Every headline number in the app was affected.
2. **The §6.1 gate table printed `+nan` for the XLU hard gate.** That gate is a *joint* test across
   Δ2Y and ΔSlope, so it has an F and a p and no single coefficient — rendering it through a β
   column showed "nan" beside a gate that **passed**, which reads as a broken check on the page
   §23 asks to be the honest one. The table now shows the artifact's own `detail` string, which
   carries whichever statistic each check actually used, and an explicit outcome column that also
   surfaces XLK's wrong-sign soft check as *reported* rather than hiding it in a numeric cell.
3. **A labelled vertical rule on a date axis crashed the page.** `add_vline(annotation_text=…)`
   positions its label by averaging the shape's endpoints, arithmetic a `Timestamp` does not
   support. This one the headless harness *did* catch — it is the only one of the three that
   raised — and it is why §17.1's GICS break lines are drawn as a shape plus a separate annotation.

## 9. Provenance check

Confirmed after the build rather than assumed:

- **No new pull happened.** `data/raw/` contains no 2026-08 snapshot. The newest files are
  `prices_20260731.parquet`, `macro_20260731.parquet` and `factors_20260731.parquet`, last written
  at 15:16 on 2026-07-31 — hours before Phase 6 ran (21:48) and before Phase 4 was regenerated
  (21:53). Only `scripts/fetch_data.py` can write there and it was not run.
- **All five snapshots verify live against `MANIFEST.csv`** by SHA256.
- **`config.yaml: snapshot_date` is pinned to `2026-07-31`**, and Phases 4, 5 and 6 each record the
  same two files in their provenance blocks, with the same 331-month panel ending 2026-07-31.
- **The 5-minute ordering gap is immaterial.** Phase 6 ran before Phase 4 was regenerated, but
  `run_phase6.py` reads only the panel and `scenario_lab_coefficients.csv` — it never touches
  `risk_decomposition.csv`, so no Phase 6 artifact depends on the file that changed.

## 10. Status

Phase 6 complete. §21's build order is finished. The one outstanding item is the Phase 5 re-run
described in §4, which is a §15 decision rather than an engineering one.
