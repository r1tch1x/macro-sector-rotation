"""The §6.1 sign checks — a hard gate on the data pipeline (DESIGN.md §16.3).

Runs on development + validation (1999-2015) against the committed fixture, with
HC3 standard errors. That window is the widest §15 permits before the locked test
and lets the gate demand a conventional p<0.05 rather than a threshold reverse-
engineered from a narrower window (v2.4). The hard tier is asserted and blocks
Phase 1. The soft tier is computed and reported but never asserted: a wrong sign
there is material for the §17 limitations section, not a build blocker (v2.1).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.sensitivity_model import (
    HARD_GATES,
    SOFT_CHECKS,
    evaluate_expected_signs,
    fit_sensitivity,
    hard_gate_passed,
)

# Bootstrap replications are reduced here: the gate asserts on HC3 t-statistics,
# which are exact, and 10k replications per sector would make the suite slow.
TEST_N_BOOT = 200


@pytest.fixture(scope="module")
def results(pretest_panel, cfg):
    return fit_sensitivity(
        pretest_panel, cfg, period_name=cfg.phase0_gate_period, n_boot=TEST_N_BOOT
    )


@pytest.fixture(scope="module")
def checks(results):
    return evaluate_expected_signs(results)


def test_gate_never_sees_the_locked_test_window(results, cfg):
    """§15: the gate may use everything before 2016 and nothing at or after it."""
    test_start, _ = cfg.period_bounds("test")
    assert results.period_end < test_start, (
        f"Gate fit ends {results.period_end.date()}, at or past the locked test window."
    )
    assert results.n_obs > 180, "Development+validation should give ~203 usable months."


def test_gate_thresholds_are_conventional(cfg):
    """No gate may use a significance bar loosened to fit its window (v2.4).

    The XLU gate briefly ran at p<0.10 because that is what the 143-month
    development window needed. Widening the window was the fix; this test stops
    the threshold from drifting back.
    """
    for gate in HARD_GATES:
        if gate["kind"] == "joint":
            assert gate["max_p"] <= 0.05, (
                f"{gate['sector']} joint gate uses p<{gate['max_p']}, which is not a "
                "conventional level. Widen the evaluation window instead of loosening the bar."
            )
    assert cfg.phase0_gate_period == "development_plus_validation"


def _gate_id(gate):
    feature = gate.get("feature") or "+".join(gate["features"])
    return f"{gate['sector']}-{feature}"


@pytest.mark.parametrize("gate", HARD_GATES, ids=_gate_id)
def test_hard_gate(checks, results, gate):
    """Failure means a broken pipeline. Blocks Phase 1 (§16.3)."""
    if gate["kind"] == "joint":
        row = results.joint_tests[
            (results.joint_tests.sector == gate["sector"])
            & (results.joint_tests.features == "+".join(gate["features"]))
        ].iloc[0]

        assert row.signs_as_expected, (
            f"{gate['sector']}: rate coefficients do not both carry their expected signs "
            f"{gate['signs']} ({gate['rationale']}). Re-check under the "
            "(d_2y_bp, d_10y_bp) parameterization and on absolute returns before "
            "concluding this is a data bug (§6.1)."
        )
        assert row.p_value < gate["max_p"], (
            f"{gate['sector']} on {'+'.join(gate['features'])}: joint Wald p={row.p_value:.4f} "
            f"does not reject at {gate['max_p']:.2f}. Signs are correct, so this is a power "
            "question on ~143 months rather than necessarily a data bug."
        )
        return

    row = checks[
        (checks.tier == "hard")
        & (checks.sector == gate["sector"])
        & (checks.feature == gate["feature"])
    ].iloc[0]

    assert np.sign(row.beta_relative) == gate["sign"], (
        f"{gate['sector']} on {gate['feature']} has the wrong sign: "
        f"beta={row.beta_relative:+.6g}. Expected "
        f"{'positive' if gate['sign'] > 0 else 'negative'} ({gate['rationale']}). "
        "Before treating this as a threshold question, re-check under the "
        "(d_2y_bp, d_10y_bp) parameterization and on absolute returns (§6.1)."
    )
    assert abs(row.t_hc3) >= gate["min_abs_t"], (
        f"{gate['sector']} on {gate['feature']}: |t(HC3)|={abs(row.t_hc3):.2f} "
        f"is below the required {gate['min_abs_t']:.1f}. Sign is correct; this is a "
        "significance shortfall on ~143 months, not necessarily a data bug."
    )


def test_joint_gate_is_sign_constrained(results):
    """A two-sided F-test alone would pass a sector moving the wrong way.

    Guards the sign constraint against being dropped as redundant: without it,
    a strong response in the *opposite* direction would satisfy the gate.
    """
    from src.sensitivity_model import _joint_wald
    import statsmodels.api as sm

    joint_gates = [g for g in HARD_GATES if g["kind"] == "joint"]
    assert joint_gates, "Expected at least one joint hard gate."

    for gate in joint_gates:
        row = results.joint_tests[results.joint_tests.sector == gate["sector"]].iloc[0]
        flipped = dict(gate, signs=[-s for s in gate["signs"]])

        class _Stub:
            params = {f: row[f"beta_{f}"] for f in gate["features"]}
            tvalues = {f: row[f"t_{f}"] for f in gate["features"]}

            @staticmethod
            def f_test(_):
                import numpy as np_

                class _R:
                    fvalue, pvalue, df_num = np_.array(row.f_stat), np_.array(row.p_value), np_.array(2)

                return _R()

        assert not _joint_wald(_Stub(), gate["sector"], flipped)["signs_as_expected"], (
            "Reversing the expected signs still passed; the sign constraint is not binding."
        )


@pytest.mark.parametrize("check", SOFT_CHECKS, ids=lambda c: f"{c['sector']}-{c['feature']}")
def test_soft_check_is_reported_not_asserted(checks, check, record_property):
    """Record the soft-tier outcome without ever failing on it (§6.1, v2.1)."""
    row = checks[
        (checks.tier == "soft")
        & (checks.sector == check["sector"])
        & (checks.feature == check["feature"])
    ].iloc[0]

    record_property("beta_relative", float(row.beta_relative))
    record_property("t_hc3", float(row.t_hc3))
    record_property("sign_as_expected", bool(row.passed))

    # The coefficient must exist and be finite; its sign is a finding, not a gate.
    assert np.isfinite(row.beta_relative)
    assert np.isfinite(row.t_hc3)


def test_absolute_beta_identity(results, pretest_panel, cfg):
    """beta_absolute must equal beta_relative + beta_SPY exactly (§6.1, v2.1).

    Guards against someone "simplifying" this into a second per-sector
    regression, which would be slower and no longer exact.
    """
    import statsmodels.api as sm

    features = cfg.sensitivity_features
    for _, row in results.coefficients.iterrows():
        assert row.beta_absolute == pytest.approx(
            row.beta_relative + row.beta_benchmark, abs=1e-12
        )

    # And the derived value must match a direct regression on absolute returns,
    # over exactly the window the results were fit on.
    window = pretest_panel.loc[
        slice(*cfg.period_bounds(results.period_name)),
        features + [f"r_{s}" for s in cfg.sectors],
    ].dropna()
    x = sm.add_constant(window[features])

    for sector in cfg.sectors:
        direct = sm.OLS(window[f"r_{sector}"], x).fit()
        for feature in features:
            derived = results.beta(sector, feature, kind="beta_absolute")
            assert derived == pytest.approx(float(direct.params[feature]), abs=1e-10), (
                f"Derived absolute beta for {sector}/{feature} disagrees with a direct fit."
            )


def test_xle_oil_r2_is_material(results):
    """§6.1 predicts a respectable R² for XLE on oil (plausibly 0.2-0.5)."""
    partial = results.coefficients[
        (results.coefficients.sector == "XLE") & (results.coefficients.feature == "oil_ret")
    ].iloc[0].partial_r2
    assert partial > 0.15, f"XLE oil partial R²={partial:.3f} is implausibly low."


# --------------------------------------------------------------------------
# Phase 2 — what the Scenario Lab is served (v2.2)
# --------------------------------------------------------------------------


def test_the_scenario_lab_serves_gate_passing_coefficients(cfg, pretest_panel):
    """§15's fit table puts both windows at 1999-2015, so they are one regression.

    That coincidence is load-bearing and worth pinning down. The Scenario Lab's
    headline numbers are the *same estimates* the §6.1 hard gate passed, not a
    parallel fit that happens to look similar — so a future edit that moves
    `scenario_lab_period` off the gate window would ship ungated coefficients to
    the application, which is the failure this asserts against.
    """
    assert cfg.scenario_lab_period == cfg.phase0_gate_period

    gate_fit = fit_sensitivity(pretest_panel, cfg, cfg.phase0_gate_period, n_boot=TEST_N_BOOT)
    lab_fit = fit_sensitivity(pretest_panel, cfg, cfg.scenario_lab_period, n_boot=TEST_N_BOOT)

    import pandas as pd

    pd.testing.assert_frame_equal(gate_fit.coefficients, lab_fit.coefficients)
    assert hard_gate_passed(evaluate_expected_signs(lab_fit))


def test_the_scenario_lab_window_stops_before_the_locked_test_period(cfg):
    """§15: the application is served pre-test coefficients until Phase 5 says otherwise."""
    test_start, _ = cfg.period_bounds("test")
    _, lab_end = cfg.period_bounds(cfg.scenario_lab_period)
    assert lab_end < test_start
