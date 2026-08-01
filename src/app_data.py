"""Artifact loading for the application (DESIGN.md §18.1).

> The model must run independently of the interface. The browser calls the
> model; it never contains model logic.

Every function here reads a file out of `outputs/` and returns it. Nothing fits,
backtests, bootstraps, or ranks. The one computation the application performs on
interaction is the Scenario Lab's forward pass, which §18.1 permits explicitly and
which lives in `src/scenario_lab.py`.

**Two windows, never merged.** Phase 4 wrote pre-test results (1999-2015) to
`outputs/`; Phase 5 wrote the locked test results (2016-2025) to
`outputs/test_window/`. §17.8 is blunt about it — the locked configuration's
Sharpe is +0.026 on one and −0.128 on the other, and "the two must never be quoted
as the same number". `Window` is an enum-ish string here rather than a boolean so
that no call site can end up with an unlabelled frame: every loader that can read
either takes a window and every frame it returns carries `fit_period` from the
artifact itself.

**Loaders are cached, not memoized by hand.** §18.1 requires `@st.cache_data`, and
the decorator's copy-on-return semantics are load-bearing beyond speed: pages
mutate frames for display, and an uncached loader would let Page 3's formatting
reach Page 5.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = REPO_ROOT / "outputs"

# The two evaluation windows, and the directory each phase wrote to.
PRE_TEST = "pre_test"
TEST = "test"

WINDOW_DIRS = {PRE_TEST: OUTPUTS, TEST: OUTPUTS / "test_window"}

WINDOW_LABELS = {
    PRE_TEST: "Pre-test 1999–2015 (Phase 4)",
    TEST: "Locked test 2016–2025 (Phase 5)",
}

WINDOW_NOTES = {
    PRE_TEST: (
        "Development plus validation. The window the model was built and selected on, so "
        "these numbers are **not** out-of-sample and are shown for contrast only."
    ),
    TEST: (
        "The locked test window, evaluated once (§15). These are the out-of-sample numbers "
        "and the only ones that count."
    ),
}

PHASE6 = OUTPUTS / "phase6"

# What must exist before the app can render anything, and what produces it. Used
# by `missing_artifacts` to fail with an instruction rather than a traceback.
REQUIRED = {
    "outputs/scenario_lab_coefficients.csv": "python scripts/run_phase2.py",
    "outputs/scenario_lab_fit_summary.csv": "python scripts/run_phase2.py",
    "outputs/stress_scenario_moves.csv": "python scripts/run_phase2.py",
    "outputs/stress_scenario_rotation.csv": "python scripts/run_phase2.py",
    "outputs/model_selection.csv": "python scripts/run_phase3.py",
    "outputs/selection_null.csv": "python scripts/run_selection_null.py",
    "outputs/performance_summary.csv": "python scripts/run_phase4.py",
    "outputs/test_window/performance_summary.csv": "python scripts/run_phase5.py",
    "outputs/test_window/locked_configuration_caveats.csv": "python scripts/run_phase5.py",
    "outputs/phase6/current_predictions.csv": "python scripts/run_phase6.py",
}


def missing_artifacts() -> dict[str, str]:
    """Required artifacts that are absent, mapped to the command that writes them."""
    return {p: cmd for p, cmd in REQUIRED.items() if not (REPO_ROOT / p).exists()}


def _read(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path.relative_to(REPO_ROOT)} is missing. The application only reads "
            "precomputed artifacts (§18.1); run the phase script that writes it."
        )
    return pd.read_csv(path, **kwargs)


# --------------------------------------------------------------------------
# Window-parameterized loaders — Phase 4 and Phase 5 wrote the same schemas
# --------------------------------------------------------------------------


@st.cache_data
def load_windowed(name: str, window: str, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
    """Read `name` from the directory belonging to `window`.

    The `fit_period` column travels in the artifact, so a frame loaded here is
    self-identifying even after a caller drops the window argument on the floor.
    """
    if window not in WINDOW_DIRS:
        raise KeyError(f"Unknown window {window!r}; expected one of {sorted(WINDOW_DIRS)}.")
    return _read(WINDOW_DIRS[window] / name, parse_dates=list(parse_dates) or None)


def performance_summary(window: str) -> pd.DataFrame:
    return load_windowed("performance_summary.csv", window)


def baselines(window: str) -> pd.DataFrame:
    return load_windowed("baselines.csv", window)


def portfolio_returns(window: str) -> pd.DataFrame:
    return load_windowed("portfolio_returns.csv", window, parse_dates=("month",))


def cost_summary(window: str) -> pd.DataFrame:
    return load_windowed("cost_summary.csv", window)


def risk_decomposition(window: str) -> pd.DataFrame:
    return load_windowed("risk_decomposition.csv", window)


def nested_t_statistics_are_flattened(frame: pd.DataFrame) -> bool:
    """Whether this artifact predates the v2.10 writer fix.

    Before v2.10 both phase runners wrote the nested §10.3 table with
    `.assign(**tag, **reading)`, and `reading` is the **market-only** rung's
    `interpretation()`. Two of its keys collide with per-model columns, so every
    row's `alpha_t_newey_west` was overwritten with the first rung's value and
    §10.3's key comparison — does alpha survive each rung — became unreadable
    from the file. Point estimates were never affected.

    Detection is by the symptom rather than by a schema version: five nested
    models that genuinely share a t-statistic to machine precision do not occur.
    A page that finds this must suppress the column and say why, because §10.2
    calls that number the one that determines whether there is a result, and
    showing a wrong one under a caveat is worse than showing none.
    """
    return len(frame) > 1 and frame["alpha_t_newey_west"].nunique() == 1


def rolling_beta(window: str) -> pd.DataFrame:
    return load_windowed("rolling_beta.csv", window, parse_dates=("month",))


def hedged_variant(window: str) -> pd.DataFrame:
    return load_windowed("hedged_variant.csv", window, parse_dates=("month",))


def factor_exposures(window: str) -> pd.DataFrame:
    return load_windowed("factor_exposures.csv", window, parse_dates=("month",))


def ablations(window: str) -> pd.DataFrame:
    return load_windowed("ablations.csv", window)


def specification_distribution(window: str) -> pd.DataFrame:
    return load_windowed("specification_distribution.csv", window)


def random_ranking_distribution(window: str) -> pd.DataFrame:
    return load_windowed("random_ranking_distribution.csv", window)


def locked_configuration_caveats(window: str) -> pd.DataFrame:
    return load_windowed("locked_configuration_caveats.csv", window)


def predictions(window: str) -> pd.DataFrame:
    return load_windowed("predictions.csv", window, parse_dates=("month", "asof_month"))


# --------------------------------------------------------------------------
# Single-location artifacts
# --------------------------------------------------------------------------


@st.cache_data
def concentration() -> pd.DataFrame:
    """§11.4's with-and-without-2020 table. Phase 5 only — the question is about
    the test window, and Phase 4 answered its own version inside the caveats."""
    return _read(WINDOW_DIRS[TEST] / "concentration.csv")


@st.cache_data
def selection_null() -> pd.DataFrame:
    """§12.1's permutation null, 500 pre-registered draws.

    Phase 4's artifact, and deliberately not re-run on the test window: §12.1 is a
    statement about the *validation-period selection procedure*, and re-running it
    against test-window returns would be answering a question it does not ask.
    """
    return _read(OUTPUTS / "selection_null.csv")


@st.cache_data
def model_selection() -> pd.DataFrame:
    """§7.4's twelve configurations, scored on development and validation."""
    return _read(OUTPUTS / "model_selection.csv")


@st.cache_data
def model_selection_spreads() -> pd.DataFrame:
    return _read(OUTPUTS / "model_selection_spreads.csv", parse_dates=["month"])


@st.cache_data
def coefficient_history() -> pd.DataFrame:
    """Forecast Model coefficients through time (§18.2 Page 4). Pre-test."""
    return _read(OUTPUTS / "coefficient_history.csv", parse_dates=["asof_month", "target_month"])


@st.cache_data
def forecast_rankings(window: str) -> pd.DataFrame:
    """Monthly ranking statistics. The two windows have different schemas.

    Phase 4's file is per sector-month (`sector`, `predicted_rank`, `weight`);
    Phase 5's is per month (`spread`, `ic`, `hit`, `turnover`). They are not the
    same table and are not merged — the caller asks for the one it wants.
    """
    return load_windowed("forecast_rankings.csv", window, parse_dates=("month",))


@st.cache_data
def sensitivity_coefficients() -> pd.DataFrame:
    """Phase 0's fits — both the descriptive and gate windows, tagged by `fit_period`."""
    return _read(OUTPUTS / "sensitivity_coefficients.csv")


@st.cache_data
def sensitivity_sign_checks() -> pd.DataFrame:
    """§6.1's tiered gate results — two hard, three soft."""
    return _read(OUTPUTS / "sensitivity_sign_checks.csv")


@st.cache_data
def rolling_sensitivity(full_sample: bool = False) -> pd.DataFrame:
    """Rolling §6.1 coefficients (§17.3).

    `full_sample=False` is Phase 2's, which stops in 2015 and therefore cannot
    show what §17.1 warns about — every `spans_gics_break` flag is False by
    calendar. `full_sample=True` is Phase 6's descriptive refit, where the flag
    fires. The distinction is on the page, not buried here.
    """
    if full_sample:
        return _read(PHASE6 / "rolling_sensitivity_full.csv", parse_dates=["window_start", "window_end"])
    return _read(OUTPUTS / "rolling_sensitivity.csv", parse_dates=["window_start", "window_end"])


@st.cache_data
def gics_breaks() -> pd.DataFrame:
    """§17.1's two structural break dates, for the rolling-chart annotations."""
    return _read(OUTPUTS / "gics_breaks.csv", parse_dates=["date"])


@st.cache_data
def correlations() -> pd.DataFrame:
    return _read(OUTPUTS / "correlations.csv")


@st.cache_data
def credit_robustness() -> pd.DataFrame:
    """§17.2's alternative credit measures, and how much they agree."""
    return _read(OUTPUTS / "credit_robustness.csv")


@st.cache_data
def event_studies() -> pd.DataFrame:
    return _read(OUTPUTS / "event_studies.csv")


@st.cache_data
def validation_report() -> pd.DataFrame:
    """§4.4's gates, as they stood on the pinned snapshot."""
    return _read(OUTPUTS / "validation_report.csv")


@st.cache_data
def stress_scenario_moves() -> pd.DataFrame:
    """§13.2's five episodes as macro moves — the Scenario Lab's presets."""
    return _read(OUTPUTS / "stress_scenario_moves.csv")


@st.cache_data
def stress_scenario_rotation(window: str = TEST) -> pd.DataFrame:
    return load_windowed("stress_scenario_rotation.csv", window)


@st.cache_data
def stress_scenario_comparison(window: str = TEST) -> pd.DataFrame:
    """§13.2's predicted-vs-realized rank agreement.

    Defaults to the Phase 5 artifact, which is the only one with all five
    episodes resolved — Phase 2 could compute the taper tantrum and marked the
    other four `pending_phase5`, because their realized rotation is test-window
    outcome data (§15).
    """
    return load_windowed("stress_scenario_comparison.csv", window)


# --------------------------------------------------------------------------
# Phase 6 — the Current Market page
# --------------------------------------------------------------------------


@st.cache_data
def current_market() -> pd.DataFrame:
    return _read(PHASE6 / "current_market.csv", parse_dates=["month"])


@st.cache_data
def current_momentum() -> pd.DataFrame:
    return _read(PHASE6 / "current_momentum.csv", parse_dates=["asof_month"])


@st.cache_data
def current_predictions() -> pd.DataFrame:
    return _read(PHASE6 / "current_predictions.csv", parse_dates=["month", "asof_month"])


@st.cache_data
def current_attribution() -> pd.DataFrame:
    return _read(PHASE6 / "current_attribution.csv", parse_dates=["month", "asof_month"])


@st.cache_data
def sensitivity_full_sample() -> pd.DataFrame:
    """§21's optional Phase 6 descriptive refit. Never out-of-sample."""
    return _read(PHASE6 / "sensitivity_full_sample.csv")


@st.cache_data
def sensitivity_full_sample_comparison() -> pd.DataFrame:
    """Full-sample betas beside the 1999-2015 ones — §17.3's regime evidence."""
    return _read(PHASE6 / "sensitivity_full_sample_comparison.csv")


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


@st.cache_data
def provenance(phase: int) -> dict:
    """A phase's provenance block: snapshots, windows, and what it was allowed to see."""
    locations = {
        0: OUTPUTS / "phase0_provenance.json",
        2: OUTPUTS / "phase2_provenance.json",
        3: OUTPUTS / "phase3_provenance.json",
        4: OUTPUTS / "phase4_provenance.json",
        5: WINDOW_DIRS[TEST] / "phase5_provenance.json",
        6: PHASE6 / "phase6_provenance.json",
    }
    path = locations[phase]
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(REPO_ROOT)} is missing.")
    return json.loads(path.read_text())


@st.cache_data
def snapshot_manifest() -> pd.DataFrame:
    """`data/raw/MANIFEST.csv` — the tracked record of every immutable pull (§4.1)."""
    return _read(REPO_ROOT / "data" / "raw" / "MANIFEST.csv")


@st.cache_data
def run_log() -> str:
    """`RUN_LOG.md`, rendered verbatim on the Methodology page.

    Every look at the locked test window is in there, including the ones that
    were not the headline backtest. Shipping it in the app rather than
    summarizing it is the point: a disclosure a reader has to take on trust is
    weaker than one they can read.
    """
    return (REPO_ROOT / "RUN_LOG.md").read_text()


# --------------------------------------------------------------------------
# Formatting — one place, so no page invents its own interval notation
# --------------------------------------------------------------------------


def fmt_ci(point: float, lower: float, upper: float, pct: bool = False, digits: int = 3) -> str:
    """`"+0.026 [−0.445, +0.538]"`. The house format for §11.2's intervals.

    Centralized because CLAUDE.md's rule — "a bare point estimate is not a result"
    — is only as good as its weakest rendering, and six pages each formatting
    their own is six chances to drop the interval.
    """
    if pct:
        return f"{point:+.{digits - 1}%} [{lower:+.{digits - 1}%}, {upper:+.{digits - 1}%}]"
    return f"{point:+.{digits}f} [{lower:+.{digits}f}, {upper:+.{digits}f}]"


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}%}"


def fmt_bp(value: float, digits: int = 0) -> str:
    return f"{value:+,.{digits}f}bp"


def excludes_zero(lower: float, upper: float) -> bool:
    """Whether an interval sits entirely on one side of zero."""
    return (lower > 0 and upper > 0) or (lower < 0 and upper < 0)
