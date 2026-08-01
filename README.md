# Macro Sector Rotation: What I Built and What I Found

*The one-page summary required by DESIGN.md §20. Every number below is measured output from
`outputs/` and `outputs/test_window/`; none is illustrative. The out-of-sample figures come from a
single evaluation of 2016–2025, run once and recorded in [`RUN_LOG.md`](RUN_LOG.md).*

## The question

U.S. stocks can be grouped into sectors — technology, banks, energy, utilities, and so on. These
sectors don't all react the same way when interest rates move, when lending conditions tighten, or
when oil prices swing. I wanted to answer two questions:

1. **How sensitive is each sector** to changes in interest rates, credit conditions, and oil prices?
2. **Is that information useful for prediction** — does knowing this month's moves help forecast
   which sectors will beat the market next month?

These are different questions, and the central design decision of the project is that they are
answered by two separate models that never share coefficients.

## What I built

A research platform covering nine U.S. sector ETFs from 1999 to 2025:

- A **data pipeline** producing **331 monthly observations** from market and Federal Reserve
  sources, with automated tests asserting that changing future prices cannot alter any earlier
  value, prediction, or portfolio weight.
- A **sensitivity model** measuring how each sector responds to macro shocks *within the same
  month*. Fit on 1999–2015.
- A **forecasting model** using a rolling 36-month window to predict next-month performance
  relative to the S&P 500, refit from scratch every month on past data only.
- A **backtest** buying the two highest-ranked sectors and shorting the two lowest, rebalanced
  monthly, charged trading cost (5bp per unit of turnover) and stock-borrow cost (40bp/yr on the
  short leg).
- **364 automated tests**, including permutation, scrambled-alignment and zero-signal checks
  designed to make the pipeline fail if it were silently leaking information.

A **web application** serving all of this, in six pages: the current market view, an interactive
scenario tool, the backtest, model diagnostics, the risk decomposition, and the methodology
including every limitation below. It reads precomputed results only and never re-runs a model on a
click.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Question 1: How sensitive are sectors? — Clear results

Measured on 1999–2015 (203 months), same-month response of each sector's return *relative to the
S&P 500*, with 95% confidence intervals:

- **Energy rises 2.89% [1.96%, 3.81%] for a +10% move in oil** (t = 7.0; oil explains 28% of the
  variation in energy's relative return by itself). This is the strongest and most mechanical relationship in
  the data — energy company revenues are a direct function of the crude price.
- **Utilities fall 3.95% [1.90%, 6.03%] when the 10-year yield rises 50bp** on its own, and 1.71%
  [0.32%, 3.03%] when the whole yield curve shifts up 50bp. Utilities behave like long-dated bonds,
  so their sensitivity runs mainly through the long end.
- **Consumer staples fall 1.85% [0.64%, 2.98%] per 50bp parallel rise in rates** — the other classic
  bond-proxy sector, and independent corroboration of the utilities result.
- **Financials gain 0.67% when the yield curve steepens 25bp, but the interval is [−0.06%, +1.58%]
  and includes zero.** The bank/curve relationship is the one every textbook cites and it is *not*
  statistically resolvable at monthly frequency in this sample. It was designated a soft check in
  advance, precisely so a negative finding here would be reported rather than debugged away.

Pushing five named historical shocks through these coefficients and comparing the predicted sector
ranking against what actually happened, the ranking points the right way in four of five episodes —
Q4 2018 (rank correlation +0.80, the only one individually significant), the 2020 COVID crash
(+0.57), the 2013 taper tantrum (+0.43) and the 2023 banking stress (+0.07, which is agreement in
name only) — and gets the **2022 rate-hiking cycle backwards (−0.17)**. That failure was predicted
in writing before it was checked: technology's rate coefficient is positive over 1999–2015, a
leftover from the era when rising rates meant a strong economy, and 2022 is the regime where that
stopped being true. With nine sectors per episode these correlations are individually noisy, so this
is supporting evidence rather than a demonstration.

## Question 2: Is it predictive? — No. This is a null result.

Over the locked out-of-sample test period (**2016–2025, 120 months**), evaluated exactly once:

| Result | Value | 95% confidence interval |
|---|---|---|
| Annualized return after costs | **−1.15%** | [−6.94%, +4.74%] |
| **Sharpe ratio** | **−0.13** | **[−0.74, +0.56]** |
| Alpha vs. market | −2.63%/yr (t = −0.79) | [−8.61%, +3.81%] |
| **Alpha vs. market + momentum** | **−3.75%/yr (t = −1.18)** | **[−9.59%, +2.32%]** |
| Correct ranking rate | 50.0% | [40.8%, 59.2%] |
| Maximum drawdown | −40.1% | — |

**Plain interpretation:** the strategy made no money out of sample and there is no statistically
detectable advantage in either direction. The macro variables describe sector behavior well and do
not predict it. Three of the six comparison strategies — including plain unregularized regression,
and including simply buying all nine sectors equally — did better than the model. Adding a momentum
factor to the analysis explains most of what the strategy was doing, and what remains is negative.

Two things this project does *not* get to claim:

- **It is not "costs ate the edge."** The result was already negative *before* any trading or
  borrowing cost was charged (−0.42%/yr gross). Costs made a loss slightly larger; they did not
  destroy a gain.
- **It is not "we were unlucky."** Before the test window was opened, a simulation established
  that the procedure used to pick this model configuration produces a *positive* result from pure
  noise 93% of the time, with a median as high as the one it actually produced 44% of the time.
  The selection was never evidence of skill, and the out-of-sample result is consistent with that.

## The most important check

The strategy holds equal dollars long and short, which sounds market-neutral — but different
sectors carry different market sensitivity. Buying high-sensitivity technology and shorting
low-sensitivity utilities would leave meaningful hidden market exposure. I measured it: realized
market beta was **+0.099**, comfortably inside the ±0.2 band that defines market-neutral in
practice. Hedging that exposure out moved the Sharpe ratio from −0.231 to −0.405 over the 84 months
where a trailing hedge ratio could be estimated without using future data.

**The result survived this check in the sense that matters and failed in the sense that counts:**
the performance was *not* disguised market exposure — there was simply no performance. Removing the
market did not remove the result, because there was no result to remove. This check was worth
running anyway: without it, a reader would have had to take "market-neutral" on trust.

## What I'd flag about these results

- **Only 120 months of out-of-sample data.** The uncertainty ranges above are wide by construction:
  a Sharpe ratio measured on this sample has a standard error of roughly 0.32, so nothing in the
  table could have reached significance without an implausibly large effect.
- **Two sectors were structurally redefined during the test window** — financials lost real estate
  in September 2016, technology lost several of its largest companies in September 2018. Each
  ticker is treated as one continuous series across both breaks.
- **44.3% of the 192 tested model configurations produced positive returns** and 13.0% produced
  positive alpha, so the result is *not* robust to specification choices — and the specific
  configuration that was locked in advance sits at the 32nd percentile of that distribution.
- **The credit measure is narrower than intended.** The high-yield spread this study specified is
  not available from FRED before 2023 for licensing reasons, so an investment-grade quality spread
  stands in. It carries real correlation with rate changes (−0.20), so "credit" and "rates" separate
  less cleanly than intended.
- **The test period was one extended bull market, one pandemic crash and one hiking cycle.** Ten
  years is one macro regime, not a sample of them.

## What this project demonstrates

- Building a leak-free walk-forward backtest, verified by an automated test asserting that changing
  future prices cannot alter any earlier prediction.
- Distinguishing between measuring a relationship and predicting with it, and keeping the two models
  that do those jobs structurally incapable of contaminating each other.
- Separating skill from market exposure through factor decomposition, and calibrating a model
  selection against what the same selection procedure produces from noise.
- Reporting a **null result** with appropriate statistical uncertainty, including the parts that
  contradict what was predicted in advance, rather than a selectively chosen configuration.

## Reproducing these results

**A fresh clone cannot reproduce the numbers above on its own, and it will say so rather than
quietly produce different ones.** `data/raw/` is gitignored, so a clone arrives with no price or
macro data — only `data/raw/MANIFEST.csv`, which *is* tracked and records the SHA256, row count,
date range and pull time of every snapshot the project has used.

Every number in this README came from the snapshot pinned in `config.yaml` as
`snapshot_date: "2026-07-31"` — the files `prices_20260731.parquet`, `macro_20260731.parquet` and
`factors_20260731.parquet`. Downstream code never touches the network; it reads that pinned
snapshot and verifies its SHA256 against the manifest before use.

### If you have the original snapshot files

Restore them to `data/raw/`. The manifest is how you confirm they are the right ones — any mismatch
raises `SnapshotIntegrityError` on read rather than being silently accepted. Then:

```bash
pip install -r requirements.txt
export FRED_API_KEY=...                      # read from the environment only, never config.yaml

pytest                                        # 364 tests, offline, against the committed fixture

python scripts/run_phase0.py                  # validation gates, §6.1 sensitivity model + hard gate
python scripts/run_phase2.py                  # historical analysis, Scenario Lab coefficients
python scripts/run_phase3.py                  # forecast model, §7.4 selection across 12 configs
python scripts/run_selection_null.py          # §12.1 permutation null, 500 draws   (~16 min)
python scripts/run_phase4.py                  # backtest + risk decomposition, pre-test  (~2 min)
python scripts/run_phase5.py                  # THE locked test run, 2016-2025          (~5 min)
python scripts/run_phase6.py                  # current-market + descriptive refits      (~3 min)

streamlit run app.py
```

Order matters: Phase 4 reads Phase 3's selection and the permutation null, Phase 5 re-runs Phase 4's
machinery on the locked window, and Phase 6 reads Phase 2's Scenario Lab coefficients. There is no
`run_phase1.py` — Phase 1 hardened the pipeline and added tests rather than producing artifacts, and
Phase 0's script writes the validation report. There is deliberately no single "regenerate
everything" entry point: it would re-evaluate the locked test window on every invocation, which is
exactly what §15 exists to prevent.

**`run_phase5.py` touches the locked test window.** Every run of it must be recorded in
[`RUN_LOG.md`](RUN_LOG.md) with the date and commit hash, repeat looks included (§15).

### If you do not have the snapshot files

`scripts/fetch_data.py` is the only module permitted to hit the network, and it **stamps each
snapshot with today's date** — running it now writes `prices_<today>.parquet`, not
`prices_20260731.parquet`. With `snapshot_date` still pinned to `2026-07-31`, the next phase script
fails immediately with `config.yaml pins snapshot_date='2026-07-31' but prices_20260731.parquet is
not present`. That failure is the intended behaviour: it is preferable to silently computing
different numbers under the same filenames.

To run the pipeline on fresh data you must re-pin `snapshot_date` to the new pull date. **The
results will not be identical to those reported here**, for three reasons:

- **Adjusted closes are revised retroactively.** Dividends and splits re-adjust the whole history,
  so a later pull changes returns going back to 1999. This project measured the effect between two
  consecutive pulls a day apart: at most **2.3e-06** over the pre-test window (see `config.yaml`).
  Small, but not zero, and it compounds with distance.
- **FRED series are revised**, and the ICE BofA spreads are served only over a rolling ~3-year
  window, so their coverage moves with the pull date.
- **The panel gets longer.** A later pull adds months, which changes the Current Market page and can
  move any statistic computed over a window that extends to the panel's end.

A re-pull therefore produces a *new* run of this research, not a reproduction of this one — and
re-running `run_phase5.py` against it is a fresh look at the locked test window, to be logged as
such. The reported numbers are reproducible only from the pinned snapshot, which is what the
manifest exists to let you verify.

---

*Full methodology: [`docs/DESIGN.md`](docs/DESIGN.md). Phase reports:
[Phase 0](docs/PHASE0_REPORT.md) · [1](docs/PHASE1_REPORT.md) · [2](docs/PHASE2_REPORT.md) ·
[3](docs/PHASE3_REPORT.md) · [4](docs/PHASE4_REPORT.md) · [5](docs/PHASE5_REPORT.md) · [6](docs/PHASE6_REPORT.md). Known
limitations: DESIGN.md §17, including §17.9 for this test run. Every look at the locked test window,
including the diagnostic ones, is recorded in [`RUN_LOG.md`](RUN_LOG.md).*
