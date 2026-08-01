"""The application layer (DESIGN.md §18, Phase 6).

Three things are worth testing about a Streamlit app in this project, and they
are not "does the chart look right":

1. **§18.1's separation.** The app must load precomputed artifacts and never fit,
   backtest, or bootstrap. Tested by asserting that no page module imports an
   estimation module, and that the only computation reachable from a page is the
   Scenario Lab's forward pass — which §18.1 permits by name.
2. **§6's two models never mix.** The Scenario Lab must refuse any artifact
   carrying a momentum feature, and must refuse one not tagged for it. This is
   the rule CLAUDE.md calls the one that matters most, and here it is a loader
   guard with a negative case rather than a convention.
3. **Every page renders, with every control moved.** `AppTest` executes the real
   script, so a page that raises on the third preset fails here rather than in
   front of a reader.

`test_the_nested_table_keeps_one_t_statistic_per_rung` in
`tests/test_risk_decomposition.py` covers the artifact defect this phase found.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import app_data
from src.scenario_lab import (
    SCENARIO_FEATURES,
    Shock,
    apply_shock,
    contribution_table,
    load_scenario_coefficients,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
APP = REPO_ROOT / "app.py"
PAGE_DIR = REPO_ROOT / "app_pages"

PAGES = [
    "Current Market", "Scenario Lab", "Backtest",
    "Model Diagnostics", "Risk Decomposition", "Methodology",
]

# Modules that estimate something. A page importing one of these has moved model
# logic into the interface, which is the thing §18.1 forbids.
ESTIMATION_MODULES = {
    "src.sensitivity_model", "src.forecast_model", "src.backtest", "src.portfolio",
    "src.ranking", "src.specification", "src.risk_decomposition", "src.historical_analysis",
    "src.event_study", "src.stress_scenarios", "src.metrics", "src.pipeline",
    "src.data_loader", "src.features", "src.costs",
}


@pytest.fixture(scope="module")
def stored():
    return load_scenario_coefficients(app_data.OUTPUTS)


def _app(page: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    at.sidebar.radio[0].set_value(page).run()
    return at


# --------------------------------------------------------------------------
# §18.1 — the browser calls the model, it never contains it
# --------------------------------------------------------------------------


def test_no_page_imports_an_estimation_module():
    """§18.1, enforced statically rather than by review.

    The app is allowed `src.app_data` (loading) and `src.scenario_lab` (the one
    permitted forward pass). Importing `src.backtest` from a page would mean a
    slider drag could re-run a 300-month backtest, which is precisely what
    §18.1's "it never re-runs a 300-month backtest on a slider drag" rules out.
    """
    offenders = {}
    for path in [APP, *sorted(PAGE_DIR.glob("*.py"))]:
        tree = ast.parse(path.read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(f"{node.module}.{a.name}" for a in node.names)
        forbidden = imported & ESTIMATION_MODULES
        if forbidden:
            offenders[path.name] = sorted(forbidden)
    assert not offenders, f"Estimation modules reached the interface: {offenders}"


def test_every_required_artifact_exists_and_names_its_producer():
    """A stale `outputs/` must fail with an instruction, not a traceback."""
    for path, command in app_data.REQUIRED.items():
        assert (REPO_ROOT / path).exists(), f"{path} missing; produced by `{command}`"
    assert app_data.missing_artifacts() == {}


def test_the_two_windows_are_never_merged():
    """§17.8: +0.026 pre-test and −0.128 out-of-sample are different numbers.

    The loader takes a window and returns a frame whose own `fit_period` column
    agrees with it, so a caller that loses track of which one it asked for can
    still tell from the data.
    """
    pre = app_data.performance_summary(app_data.PRE_TEST)
    test = app_data.performance_summary(app_data.TEST)

    assert set(pre.fit_period) == {"development_plus_validation"}
    assert set(test.fit_period) == {"test"}
    assert set(pre.phase) == {4} and set(test.phase) == {5}

    pre_sharpe = float(pre.loc[pre.strategy == "ridge_36", "ann_sharpe"].iloc[0])
    test_sharpe = float(test.loc[test.strategy == "ridge_36", "ann_sharpe"].iloc[0])
    assert pre_sharpe != pytest.approx(test_sharpe)


def test_an_unknown_window_is_refused():
    with pytest.raises(KeyError, match="Unknown window"):
        app_data.load_windowed("performance_summary.csv", "whatever")


# --------------------------------------------------------------------------
# §6.1 — the Scenario Lab reads the Sensitivity Model and nothing else
# --------------------------------------------------------------------------


def test_the_scenario_lab_serves_the_1999_2015_sensitivity_fit(stored):
    assert stored.fit_period == "development_plus_validation"
    assert set(stored.features) == set(SCENARIO_FEATURES)
    assert "momentum" not in " ".join(stored.features)
    assert len(stored.sectors) == 9


def test_the_scenario_lab_refuses_a_forecast_model_artifact(tmp_path):
    """CLAUDE.md's central rule, as an executable guard.

    The failure worth defending against is not a developer typing the wrong
    number — it is a later refactor pointing this loader at
    `coefficient_history.csv`, because both files have a sector/feature/beta
    shape and would load without complaint.
    """
    contaminated = pd.read_csv(app_data.OUTPUTS / "scenario_lab_coefficients.csv")
    contaminated.loc[contaminated.feature == "oil_ret", "feature"] = "momentum"
    contaminated.to_csv(tmp_path / "scenario_lab_coefficients.csv", index=False)
    pd.read_csv(app_data.OUTPUTS / "scenario_lab_fit_summary.csv").to_csv(
        tmp_path / "scenario_lab_fit_summary.csv", index=False
    )

    with pytest.raises(ValueError, match="momentum feature"):
        load_scenario_coefficients(tmp_path)


def test_the_scenario_lab_refuses_an_artifact_not_tagged_for_it(tmp_path):
    mistagged = pd.read_csv(app_data.OUTPUTS / "scenario_lab_coefficients.csv")
    mistagged["purpose"] = "phase0_descriptive"
    mistagged.to_csv(tmp_path / "scenario_lab_coefficients.csv", index=False)
    pd.read_csv(app_data.OUTPUTS / "scenario_lab_fit_summary.csv").to_csv(
        tmp_path / "scenario_lab_fit_summary.csv", index=False
    )

    with pytest.raises(ValueError, match="purpose"):
        load_scenario_coefficients(tmp_path)


def test_a_missing_coefficient_fails_at_load_rather_than_silently(tmp_path):
    """One dropped row must fail, because a missing channel is invisible downstream.

    A row count cannot catch this on its own: drop all four of a sector's rows
    and the count and its expectation fall together, so the artifact validates
    while the Scenario Lab has quietly lost a sector. Both cases are checked.
    """
    fits = pd.read_csv(app_data.OUTPUTS / "scenario_lab_fit_summary.csv")
    source = pd.read_csv(app_data.OUTPUTS / "scenario_lab_coefficients.csv")

    one_row_missing = source.drop(
        source[(source.sector == "XLE") & (source.feature == "oil_ret")].index
    )
    one_row_missing.to_csv(tmp_path / "scenario_lab_coefficients.csv", index=False)
    fits.to_csv(tmp_path / "scenario_lab_fit_summary.csv", index=False)
    with pytest.raises(ValueError, match="missing coefficients"):
        load_scenario_coefficients(tmp_path)

    whole_sector_missing = source[source.sector != "XLE"]
    whole_sector_missing.to_csv(tmp_path / "scenario_lab_coefficients.csv", index=False)
    with pytest.raises(ValueError, match="disagree on sectors"):
        load_scenario_coefficients(tmp_path)


# --------------------------------------------------------------------------
# The forward pass
# --------------------------------------------------------------------------


def test_the_slope_is_derived_from_the_two_yields_not_entered():
    """§5's basis conversion, in one place so the display cannot drift from it."""
    shock = Shock(d_2y_bp=50.0, d_10y_bp=20.0)
    assert shock.d_slope_bp == pytest.approx(-30.0)
    assert shock.as_features()["d_slope_bp"] == pytest.approx(-30.0)

    round_tripped = Shock.from_features(shock.as_features())
    assert round_tripped.d_2y_bp == pytest.approx(shock.d_2y_bp)
    assert round_tripped.d_10y_bp == pytest.approx(shock.d_10y_bp)


def test_a_zero_shock_produces_a_zero_response(stored):
    scenario = apply_shock(stored, Shock())
    assert scenario.predicted_relative.abs().max() == pytest.approx(0.0, abs=1e-12)


def test_contributions_sum_to_the_prediction(stored):
    """§18.3's identity. If it fails, the contribution chart is a decoration."""
    scenario = apply_shock(stored, Shock(d_2y_bp=50.0, d_10y_bp=75.0, d_credit_bp=25.0, oil_ret=0.1))
    for sector in stored.sectors:
        contributions = contribution_table(scenario, sector)
        predicted = float(scenario.loc[scenario.sector == sector, "predicted_relative"].iloc[0])
        assert contributions.contribution.sum() == pytest.approx(predicted, abs=1e-12)


def test_the_absolute_response_is_the_relative_one_plus_the_market(stored):
    """§6.1 v2.1's exact identity, not an approximation."""
    scenario = apply_shock(stored, Shock(d_2y_bp=50.0, oil_ret=-0.2))
    reconstructed = scenario.predicted_relative + scenario.predicted_benchmark
    assert reconstructed.to_numpy() == pytest.approx(scenario.predicted_absolute.to_numpy())


def test_the_market_response_is_the_same_for_every_sector(stored):
    """It is one benchmark regression, so all nine sectors see one market leg."""
    scenario = apply_shock(stored, Shock(d_2y_bp=50.0, d_credit_bp=30.0))
    # Compared with a tolerance rather than by `nunique`: the nine values are
    # summed in the same order but accumulate differently in the last bits, so
    # exact equality is a floating-point claim rather than the intended one.
    benchmark = scenario.predicted_benchmark.to_numpy()
    assert benchmark == pytest.approx(benchmark[0])


def test_doubling_the_shock_doubles_the_response(stored):
    """Linearity, which is what makes a single forward pass the whole model."""
    one = apply_shock(stored, Shock(d_2y_bp=25.0, oil_ret=0.05))
    two = apply_shock(stored, Shock(d_2y_bp=50.0, oil_ret=0.10))
    merged = one.merge(two, on="sector", suffixes=("_one", "_two"))
    assert (merged.predicted_relative_one * 2).to_numpy() == pytest.approx(
        merged.predicted_relative_two.to_numpy()
    )


def test_energy_rises_on_an_oil_shock(stored):
    """The §6.1 hard gate, visible where a reader would actually meet it.

    XLE's oil coefficient is the strongest macro-sector relationship in the data
    and is close to definitional. If the Scenario Lab ever stops reproducing it,
    something upstream of the page is wrong.
    """
    scenario = apply_shock(stored, Shock(oil_ret=0.10))
    assert scenario.iloc[0].sector == "XLE"
    assert float(scenario.loc[scenario.sector == "XLE", "predicted_relative"].iloc[0]) > 0.02


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


@pytest.mark.parametrize("page", PAGES)
def test_the_page_renders(page):
    at = _app(page)
    assert not at.exception, [e.message for e in at.exception]


def test_the_backtest_page_puts_the_caveats_before_the_sharpe_ratio():
    """The reading order §12.1 argues for, asserted rather than trusted.

    §12.1's claim is that a null-referenced statement is stronger than a Sharpe
    with an interval. That only holds if the reader meets it first — a caveat
    below the headline arrives too late to do its job — so the ordering is part
    of the page's contract and not a styling choice.
    """
    at = _app("Backtest")
    body = [element.value for element in at.markdown]
    joined = "\n".join(body)

    caveat_position = joined.find("Before the result")
    null_position = joined.find("indistinguishable from what pure noise produces")
    headline_position = joined.find("Headline metrics")

    assert caveat_position != -1, "the four-row caveat block is missing"
    assert null_position != -1, "§12.1's permutation-null statement is missing"
    assert headline_position != -1

    assert caveat_position < null_position < headline_position, (
        "Page 3 must render the caveats, then the null and the interval, then the "
        "point estimate."
    )


def test_all_four_caveats_are_rendered_not_summarized():
    at = _app("Backtest")
    joined = "\n".join(element.value for element in at.markdown)
    caveats = app_data.locked_configuration_caveats(app_data.TEST)

    assert len(caveats) == 4
    for statement in caveats.statement:
        assert statement in joined, f"caveat not rendered verbatim: {statement[:60]}…"


@pytest.mark.parametrize("preset", [
    "Taper Tantrum", "Q4 2018 Selloff", "COVID Crash",
    "2022 Hiking Cycle", "2023 Banking Stress",
])
def test_every_stress_preset_loads(preset):
    at = _app("Scenario Lab")
    at.selectbox(key="preset").set_value(preset).run()
    assert not at.exception, [e.message for e in at.exception]


@pytest.mark.parametrize("page,key", [
    ("Backtest", "backtest_window"),
    ("Risk Decomposition", "risk_window"),
    ("Model Diagnostics", "spec_window"),
])
@pytest.mark.parametrize("window", [app_data.TEST, app_data.PRE_TEST])
def test_both_windows_render(page, key, window):
    at = _app(page)
    at.radio(key=key).set_value(window).run()
    assert not at.exception, [e.message for e in at.exception]


def test_the_locked_test_window_is_the_default_everywhere():
    """Out-of-sample is what counts, so it is what loads without a click."""
    for page, key in [("Backtest", "backtest_window"), ("Risk Decomposition", "risk_window")]:
        at = _app(page)
        assert at.radio(key=key).value == app_data.TEST, page


def test_the_pre_test_window_announces_that_it_is_not_out_of_sample():
    at = _app("Backtest")
    at.radio(key="backtest_window").set_value(app_data.PRE_TEST).run()
    warnings = "\n".join(w.value for w in at.warning)
    assert "not** out-of-sample" in warnings or "not out-of-sample" in warnings


def test_the_current_market_page_carries_the_null_finding():
    """A live ranking is the most persuasive thing here and the least supported."""
    at = _app("Current Market")
    errors = "\n".join(e.value for e in at.error)
    assert "no detectable edge" in errors
    assert "not investment advice" in "\n".join(c.value for c in at.caption).lower()


def test_the_current_market_prediction_has_no_realized_column():
    """§15's confinement of 2026 data, enforced by the artifact's shape.

    The target month has not happened. A `realized` column here is the only way
    this page's numbers could reach a performance metric, so its absence is the
    guarantee rather than a convention.
    """
    predictions = app_data.current_predictions()
    assert "realized" not in predictions.columns
    assert predictions.month.max() > pd.Timestamp("2025-12-31")
    assert predictions.month.nunique() == 1
