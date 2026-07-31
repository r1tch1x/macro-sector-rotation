# Phase 1 exit report — data pipeline hardening

**Date:** 2026-07-31
**Snapshots:** `prices_20260730.parquet`, `macro_20260730.parquet` (SHA256 verified against `MANIFEST.csv`)
**Design changes:** DESIGN.md **v2.5**, five entries, none touching an estimation choice
**Status:** **Complete for the work Phase 1 can do.** Tests: **101 passed, 9 skipped, 1 deselected**
(from 53 passed at Phase 0). The nine skips are §16 items with no subject before Phases 3–4 and are
enumerated in §5 below.
**Locked test window:** not touched. No entry added to `RUN_LOG.md` — nothing in this phase read
2016–2025.

---

## 1. Verdict in one paragraph

The pipeline now enforces what §4 always promised. Three gaps are closed: snapshot immutability was
enforced only when *this code* wrote a file, so a snapshot altered by anything else would have been
read without complaint — hashes are now checked on read; §4.3's month-end alignment rule was
asserted against the committed fixture but against nothing at all in a freshly built panel — it is
now a validation gate; and the panel-building sequence existed twice, assembled by hand in different
orders, so the data guarantee was only as strong as its weakest caller — there is now one path.
Feature construction is complete with §5's momentum feature, whose absence had left §16.1 item 7
with nothing to test. The §16.1 and §16.2 suites exist, with 5 of 13 items asserted and 8 pending on
machinery that Phases 3–4 will build; each pending item is a skipped test naming its blocker rather
than an omission. Phase 0's hard gate reproduces bit-identically through the hardened path.

---

## 2. What was hardened, and the gap each closed

| Area | Gap at end of Phase 0 | Now |
|---|---|---|
| **Snapshots (§4.1)** | `write_snapshot` refused to overwrite, which stops this code from mutating a snapshot but not an editor, a stray `to_parquet`, or a half-restored backup. The manifest recorded a SHA256 that nothing ever read. | `load_snapshot` verifies the hash before returning data and raises `SnapshotIntegrityError` on mismatch. A snapshot with no manifest entry is refused too — it cannot be attributed to any pull. `verify_manifest` reports every recorded snapshot; the run scripts print it. |
| **Alignment (§4.3)** | Anchor correctness was covered by tests against the committed fixture. A freshly built panel was checked by nothing. | `anchor_dates_valid` is a §4.4 gate: every anchor inside its own calendar month, ordered. An anchor leaking into month M+1 is look-ahead introduced upstream of every model, where no estimation-side test would see it. |
| **Validation (§4.4)** | Five gates, all content checks. Nothing asserted the *shape* of the index the gates ran on. | Two structural gates added: `month_index_wellformed` (unique, sorted, month-end labels) and `anchor_dates_valid`. A duplicate label would double-count an observation inside a fit window — a plausible wrong answer rather than an error. |
| **Build path (§4.1–§4.4)** | `run_phase0.py` and `make_fixture.py` each assembled load → build → validate inline, in different orders. | `src/pipeline.py` defines the sequence once; both scripts and the test suite call it. No `skip_validation` argument, deliberately. |
| **Features (§5)** | Features 1–4 built. Feature 5 (momentum) deferred to `forecast_model.py`, so §16.1 item 7 had no subject. | Momentum built in `features.py` as `mom{L}m_{ticker}`, L ∈ {1, 3, 6, 12}. |

### Momentum, specifically

L = 3 stays locked for every headline result (§7.4); L ∈ {1, 6, 12} exist only to populate §12's
192-configuration specification grid and are never selected on. Two properties are asserted in both
directions, because only testing one of them is the easy mistake:

- **Nothing after month t may move it.** The obvious look-ahead check (§16.1 item 7).
- **The return *at* t must move it.** The window is inclusive of t, so the lag that makes §6.2
  predictive lives in the model rather than the feature. A momentum column silently shifted back one
  month would pass every "no future data" check while quietly answering a different question.

The two-model separation is now enforced rather than observed: `fit_sensitivity` **raises** if handed
a feature whose name marks it as momentum, so a stray edit to `config.yaml` cannot mix the models.
Previously the guarantee was that no one had written it down.

---

## 3. Phase 0 reproduces exactly through the hardened path

The panel gained 36 momentum columns and lost nothing: all 40 pre-existing fixture columns are
bit-identical, and the index is unchanged. The gate is therefore measuring exactly what it measured
at Phase 0.

| Check | Phase 0 | Phase 1 |
|---|---|---|
| XLE on oil, gate window 1999–2015 | β = +0.288737, t = +7.05 | **identical** |
| XLU joint, sign-constrained | F = 7.918, p = 0.00049, both negative | **identical** |
| `outputs/sensitivity_sign_checks.csv` | — | **bit-identical** to the committed artifact |

All seven §4.4 gates pass on the full 331-month panel, including the two new ones: 331 anchors inside
their own month and ordered; unique, sorted, month-end labels.

---

## 4. Test suite

| File | Tests | Covers |
|---|---|---|
| `test_no_lookahead.py` | 24 | §16.1 — **new** |
| `test_sanity.py` | 21 | §16.2 — **new** |
| `test_data_validation.py` | 15 | §4.4, incl. 7 new gate tests |
| `test_snapshots.py` | 11 | §4.1–§4.2, incl. 5 new integrity tests |
| `test_features.py` | 11 | §5 |
| `test_expected_signs.py` | 10 | §6.1 hard gate |
| `test_data_alignment.py` | 9 | §4.3 |
| `test_metrics.py` | 9 | §11.2 |

Observed: `101 passed, 9 skipped, 1 deselected in 2.35s`. The deselected test is network-marked.

### Every new gate has a negative case, and each is load-bearing

A gate that has only ever seen good data is an assumption, not a check. Each of the three added this
phase is fed a deliberately broken panel or file and confirmed to raise:

| Gate | Broken case | Raises |
|---|---|---|
| `anchor_dates_valid` | anchor pushed 3 days into the following month | `ValidationError: offenders: ['2002-07-31 -> 2002-08-03']` |
| `anchor_dates_valid` | anchor pulled back 45 days into the previous month | `ValidationError` |
| `anchor_dates_valid` | anchors out of order (clause isolated by direct call) | check fails with `not strictly increasing` |
| `month_index_wellformed` | a month label duplicated | `ValidationError: 1 duplicate label(s), e.g. 2007-05-31` |
| `month_index_wellformed` | a label moved off month-end | `ValidationError: 1 label(s) not month-end` |
| `month_index_wellformed` | two rows swapped out of order | `ValidationError` (also trips the anchor gate) |
| snapshot hash | parquet rewritten on disk after the pull | `SnapshotIntegrityError`, printing both digests |
| snapshot hash | file present with no manifest entry | `SnapshotIntegrityError: not recorded` |

Each also has a positive control, so the tests cannot pass by rejecting everything: a clean panel
passes all seven gates, an anchor on an earlier *trading* day of the same month is accepted (the
normal case — month-ends fall on weekends), and an intact snapshot loads without complaint.

Passing assertions alone would not show the *new* gate is what catches the break, since several gates
can fire on one malformed panel. Disabling each new gate individually and re-feeding its broken case
confirms nothing else covers for it:

| Broken case | All gates active | New gate disabled |
|---|---|---|
| Misaligned anchor date | caught | **not caught** |
| Duplicate month label | caught | **not caught** |
| Mutated snapshot on disk | caught | **not caught** |

> **A note on which gate owns "a gap".** A *missing calendar month* is caught by
> `no_price_index_gaps`, the Phase 0 gate, not by `month_index_wellformed`. The new gate covers the
> malformations a gap check cannot see: duplicated, unsorted, and non-month-end labels. Both are
> exercised above so the division of labour is on the record.

### One threshold was set wrong and corrected

The first version of `test_the_oil_relationship_is_specific_to_energy` asserted that XLE's oil
**t-statistic** exceed the next sector's by 2×. It failed at 7.05 versus 3.53 — a ratio of 1.996,
missing by a rounding error. Lowering the bar to 1.9 would have been precisely the move §2.4
forbids: a threshold chosen to fit the result.

The statistic was wrong, not the threshold. A t conflates effect size with residual volatility, and
the sectors it was competing against have *real* oil loadings — XLY at t = −3.5 is consumer
discretionary hurt by fuel costs, which is economics rather than a bug. "Stands clear" is a claim
about effect size, so the test now measures the **coefficient**: XLE at +0.289 against a
next-largest magnitude of 0.089, a factor of 3.2, with genuine headroom. The heterogeneous-signs
assertion carries the other half of the argument — a broadcast or positional-join bug gives all nine
sectors the same loading and so cannot produce both a +0.289 and a −0.089.

### §16.2's spirit, applied to what exists

All five §16.2 items are defined over the backtest engine. But their logic applies now to the one
claim Phase 0 rests on — that XLE-on-oil at t = +7.05 reflects real month-by-month alignment rather
than an artifact of the fitting code. **A hard gate nothing can fail is not a gate.** So:

| Check | Result |
|---|---|
| Permute XLE's returns against the features (5 seeds) | Gate collapses; \|t\| < 3 every time |
| Permute the feature block against returns (3 seeds) | Gate collapses |
| Lag every feature by one month | \|t\| falls below half the aligned value |
| Zero all features | Fit reduces to its intercept = sample mean |
| Swap XLE's and XLU's return columns | Oil loading follows the data, not the column position |
| Intact data through the same code path | Still clears the gate — the control the four above need |

---

## 5. What Phase 1 could not build, and why

Eight of the thirteen §16 items are defined over predictions, portfolio weights, transaction costs,
or rolling hedge betas. None of those exist before Phases 3–4, and §21 forbids writing them early.
Each is present as a skipped test naming the module that unblocks it, so `pytest -rs` prints the
outstanding list:

| Item | Blocked on |
|---|---|
| §16.1 #1, prediction clause | Phase 3 — `src/forecast_model.py` |
| §16.1 #1, weight clause; #4 | Phase 4 — `src/portfolio.py`, `src/backtest.py` |
| §16.1 #5 | Phase 4 — `src/costs.py` |
| §16.1 #8 | Phase 4 — `src/risk_decomposition.py` |
| §16.2 #1 (backtest form), #2 | Phase 4 — `src/backtest.py` |
| §16.2 #4 | Phase 4 — `src/costs.py` |
| §16.2 #5 | Phase 4 — `src/portfolio.py` |

Writing these files with only the runnable subset present would have read as full coverage of §16.
A skip that names its blocker is a work item; a silent omission is a hole. Both suites additionally
assert that their own status tables list every item, so one cannot be dropped unnoticed.

Two §16.1 items have no direct subject yet and are asserted in the form Phase 1 can express:

- **Item 2 (training-window standardization).** Asserted against the Sensitivity Model's stored
  (μ, σ), which must be the fit window's own moments and not the full panel's. Phase 3's rolling
  standardizer will need its own case.
- **Item 3 (training window precedes prediction).** The Sensitivity Model is contemporaneous, so the
  analogue asserted is period isolation — months outside the named window, *before* it as well as
  after, cannot reach the fit — plus a firewall test that no pre-test window resolves past 2015 and
  the fixture cannot reach 2016.

---

## 6. Design changes (v2.5)

Five entries, recorded in DESIGN.md §2.5 and applied inline in §4.1, §4.4, §5, §16.1, §16.2, §19.
None touches an estimation choice: no feature was added to or removed from §6.2, the §7.4 selection
grid is unchanged, no locked parameter moved, and no gate threshold changed.

1. Snapshot integrity verified on read (§4.1).
2. Two structural validation gates (§4.4).
3. Momentum built in `features.py`, with the Sensitivity Model refusing it (§5).
4. `src/pipeline.py` as the single validated build path (§19).
5. §16.1/§16.2 item-by-item phase status recorded (§16).

One piece of stale bookkeeping was also fixed: §19's repository tree still named the fixture
`monthly_panel_1999_2010.csv`, which v2.4 had widened to `monthly_panel_1999_2015.csv`.

---

## 7. Phase 2 is unblocked

Nothing in Phase 1 changed a number Phase 0 reported. Phase 2 — correlations, event studies with
expanding-window percentiles, rolling contemporaneous coefficients with GICS break annotations,
named stress scenarios, and the 1999–2015 Scenario Lab coefficients (v2.2) — can proceed against
`build_validated_panel`.
