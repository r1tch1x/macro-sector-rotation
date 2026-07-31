# CLAUDE.md — macro-sector-rotation

`docs/DESIGN.md` is the source of truth. Read the relevant section before writing code and cite it
(e.g. "per §7.2"). This file does not restate it — if the two disagree, DESIGN.md wins and this file
gets fixed. Amend DESIGN.md in the same commit as any design change, with a v2.x changelog entry.

## The rule that matters most

Two models, never mixed:

- **Sensitivity model** (`src/sensitivity_model.py`, §6.1) — *contemporaneous*. No lag, no momentum
  feature. Drives the Scenario Lab only.
- **Forecast model** (`src/forecast_model.py`, §6.2) — *lagged* t → t+1, includes momentum. Drives
  the backtest only.

Never answer "what if rates move now" with forecast coefficients, never add momentum to the
sensitivity model, and never let one model's artifacts feed the other's page or output file.

## Non-negotiables

- **No look-ahead, ever.** Standardize with training-window μ/σ only (§7.1). The training window
  strictly precedes the predicted month. Event and percentile labels use expanding windows (§13.1).
  Rolling beta for the hedged variant uses trailing data only. New estimation code ships with a
  test in `tests/test_no_lookahead.py`.
- **Every reported metric carries a bootstrap CI** — stationary bootstrap, expected block length 6,
  10,000 reps, via `bootstrap_ci` in `src/metrics.py` (§11.2). A bare point estimate is not a result
  and does not enter an output file, a figure, or the README.
- **`data/raw/` snapshots are immutable.** Dated filenames, never overwritten, never edited;
  `write_snapshot` raises if the target exists. Downstream code reads the snapshot pinned by
  `config.yaml: snapshot_date`, never the live API (§4.1). Only `scripts/fetch_data.py` touches the
  network.
- **FRED key comes from `os.environ["FRED_API_KEY"]`** — never `config.yaml`, code, notebooks,
  fixtures, or logs. Fail loudly with a clear message if unset.
- **Run the tests.** `pytest` before claiming anything passes; report observed output, never a
  predicted result. The §6.1 hard gate blocks Phase 1 — it is not a formality.

## Build order (§21) — do not skip ahead

Phase 0 sensitivity model + hard sign gate → 1 pipeline hardening → 2 historical analysis, including
the 1999–2015 Scenario Lab coefficients → 3 forecast model → 4 backtest + risk decomposition →
5 locked test run → 6 application. Do not start the interface early. Do not write backtest code
until the hard gate passes.

## Locked-test discipline (§15)

Development 1999–2010, validation 2011–2015, locked test 2016–2025 evaluated **once**. Phase 0's
hard gate and the Scenario Lab coefficients both fit 1999–2015; full-sample waits for Phase 6 and is
labeled descriptive. Every test-period evaluation gets a `RUN_LOG.md` entry with date and commit
hash, repeat looks included — a disclosed second look is fine, a silent one is not. **Never set a
threshold to what the data needs to pass it**: widen the window or report the failure (§2.4).

## Conventions

- Locked parameters (§7.3, §7.4, §8, §9) are locked. Changing one is a design change.
- Rates and spreads in basis points, returns in decimals. Units named in every column name or
  docstring. Sensitivity coefficients stored in raw units, standardized alongside.
- Model logic in `src/`; `scripts/run_research.py` precomputes to `outputs/`; Streamlit only loads
  artifacts (§18.1).
- Null and weak results are results (§23). Report them plainly, never tune toward a positive number,
  and send soft-check sign failures to the limitations section rather than into a debugging spiral.
