"""Validation gate tests (DESIGN.md §4.4).

These run on synthetic panels rather than the fixture: the ≥250-observation gate
cannot be exercised by a 144-month development fixture, and the failure paths
need data that is deliberately broken.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    ValidationError,
    ValidationReport,
    _check_anchor_integrity,
    validate,
)
from src.features import Panel


def _synthetic_panel(cfg, n_months=300, seed=0):
    """A clean panel that passes every gate, as a baseline to break."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("1999-01-31", periods=n_months, freq="ME")

    data = {"anchor_date": index}
    data[f"r_{cfg.benchmark}"] = rng.normal(0.005, 0.04, n_months)
    for sector in cfg.sectors:
        data[f"r_{sector}"] = rng.normal(0.005, 0.05, n_months)
        data[f"rrel_{sector}"] = data[f"r_{sector}"] - data[f"r_{cfg.benchmark}"]

    for series in ("DGS2", "DGS10", "DBAA", "DAAA", "DCOILWTICO"):
        data[f"lvl_{series}"] = rng.uniform(1.0, 5.0, n_months)
    data["lvl_DCOILWTICO"] = rng.uniform(20.0, 100.0, n_months)

    for feature in cfg.sensitivity_features:
        data[feature] = rng.normal(0.0, 20.0, n_months)
    data["oil_ret"] = rng.normal(0.0, 0.08, n_months)
    data["oil_usd"] = data["lvl_DCOILWTICO"]

    monthly = pd.DataFrame(data, index=index)
    monthly.index.name = "month"
    return Panel(monthly=monthly, exclusions=pd.DataFrame(), sources={})


def test_clean_panel_passes(cfg):
    report = validate(_synthetic_panel(cfg), cfg)
    assert report.passed
    assert report.n_usable == 300


def test_extreme_return_is_a_hard_failure(cfg):
    panel = _synthetic_panel(cfg)
    panel.monthly.loc[panel.monthly.index[10], "r_XLE"] = 0.75

    with pytest.raises(ValidationError, match="max_abs_monthly_return"):
        validate(panel, cfg)


def test_price_index_gap_is_a_hard_failure(cfg):
    panel = _synthetic_panel(cfg)
    panel.monthly = panel.monthly.drop(index=panel.monthly.index[100])

    with pytest.raises(ValidationError, match="no_price_index_gaps"):
        validate(panel, cfg)


def test_too_few_observations_is_a_hard_failure(cfg):
    panel = _synthetic_panel(cfg, n_months=200)

    with pytest.raises(ValidationError, match="min_observations"):
        validate(panel, cfg)


def test_non_finite_macro_level_is_a_hard_failure(cfg):
    panel = _synthetic_panel(cfg)
    panel.monthly.loc[panel.monthly.index[5], "lvl_DGS2"] = np.inf

    with pytest.raises(ValidationError, match="macro_levels_finite"):
        validate(panel, cfg)


def test_incomplete_month_is_excluded_not_a_failure(cfg):
    """A NaN macro level is an INCOMPLETE month, not a gap (§4.3 vs §4.4, v2.1)."""
    panel = _synthetic_panel(cfg)
    month = panel.monthly.index[7]
    panel.monthly.loc[month, "lvl_DGS2"] = np.nan
    panel.monthly.loc[month, "d_2y_bp"] = np.nan

    report = validate(panel, cfg)
    assert report.passed, "An incomplete month must not fail validation."
    assert report.n_usable == 299, "The incomplete month should be dropped from usable count."


def test_non_positive_oil_is_flagged_not_fatal(cfg):
    """§4.4 guards the value to NaN and flags it; it never hard-fails."""
    panel = _synthetic_panel(cfg)
    month = panel.monthly.index[20]
    panel.monthly.loc[month, "oil_usd"] = -37.63

    report = validate(panel, cfg)
    assert report.passed
    flags = report.flags_frame()
    assert (flags.kind == "non_positive_oil").any()


def test_anchor_outside_its_month_is_a_hard_failure(cfg):
    """An anchor leaking into the next month imports future information (§4.3).

    Look-ahead introduced at the alignment step sits upstream of every model, so
    no estimation-side check would see it — hence a gate rather than only a test.
    """
    panel = _synthetic_panel(cfg)
    month = panel.monthly.index[42]
    panel.monthly.loc[month, "anchor_date"] = month + pd.Timedelta(days=3)

    with pytest.raises(ValidationError, match="anchor_dates_valid"):
        validate(panel, cfg)


def test_anchor_from_a_previous_month_is_also_a_hard_failure(cfg):
    """Too early is as wrong as too late: the anchor must be inside its own month."""
    panel = _synthetic_panel(cfg)
    month = panel.monthly.index[42]
    panel.monthly.loc[month, "anchor_date"] = month - pd.Timedelta(days=45)

    with pytest.raises(ValidationError, match="anchor_dates_valid"):
        validate(panel, cfg)


def test_anchor_on_an_earlier_day_of_the_same_month_is_fine(cfg):
    """Month-ends fall on weekends and holidays; that is the normal case (§4.3)."""
    panel = _synthetic_panel(cfg)
    month = panel.monthly.index[42]
    panel.monthly.loc[month, "anchor_date"] = month - pd.Timedelta(days=2)

    assert validate(panel, cfg).passed


def test_duplicate_month_label_is_a_hard_failure(cfg):
    """A duplicate would double-count an observation inside a fit window."""
    panel = _synthetic_panel(cfg)
    panel.monthly = pd.concat([panel.monthly, panel.monthly.iloc[[100]]]).sort_index()

    with pytest.raises(ValidationError, match="month_index_wellformed"):
        validate(panel, cfg)


def test_unsorted_month_index_is_a_hard_failure(cfg):
    """The third clause of the gate: labels must be sorted, not merely unique.

    Out-of-order rows would slice wrongly under `.loc[start:end]`, which is how
    every period window in §15 is taken — a fit could silently span the wrong
    months. Reordering the rows trips the anchor gate too, since anchors then run
    backwards, so both names must appear in the failure.
    """
    panel = _synthetic_panel(cfg)
    reordered = panel.monthly.index.to_list()
    reordered[100], reordered[101] = reordered[101], reordered[100]
    panel.monthly = panel.monthly.reindex(reordered)

    with pytest.raises(ValidationError) as raised:
        validate(panel, cfg)

    assert "month_index_wellformed" in str(raised.value)
    assert "anchor_dates_valid" in str(raised.value)


def test_out_of_order_anchors_are_caught_on_their_own(cfg):
    """The anchor gate's ordering clause, isolated from the index gate.

    Through `validate` this clause cannot fire alone: if every anchor sits inside
    its own month and the index is sorted, the anchors are necessarily increasing,
    so a malformed index is always the proximate cause. It is defensive
    redundancy, and this exercises it directly rather than leaving the branch
    unproven.
    """
    index = pd.DatetimeIndex(["2020-02-29", "2020-01-31"], name="month")
    monthly = pd.DataFrame({"anchor_date": [pd.Timestamp("2020-02-28"), pd.Timestamp("2020-01-31")]},
                           index=index)

    report = ValidationReport(n_months=len(monthly), n_usable=len(monthly))
    _check_anchor_integrity(monthly, report)

    check = next(c for c in report.checks if c["check"] == "anchor_dates_valid")
    assert not check["passed"]
    assert "not strictly increasing" in check["detail"]


def test_non_month_end_label_is_a_hard_failure(cfg):
    """Every panel label must be a month-end timestamp."""
    panel = _synthetic_panel(cfg)
    relabelled = panel.monthly.index.to_list()
    relabelled[60] = relabelled[60] - pd.Timedelta(days=5)
    panel.monthly.index = pd.DatetimeIndex(relabelled, name="month")

    with pytest.raises(ValidationError, match="month_index_wellformed"):
        validate(panel, cfg)


def test_min_observations_gate_uses_full_panel_not_estimation_subset(cfg, dev_panel):
    """The 144-month development fixture must not be validated against the ≥250 gate.

    Encodes the v2.1 clarification: the gate is a property of the built panel,
    and Phase 0 deliberately estimates on a subset of it.
    """
    assert len(dev_panel) < cfg.min_observations
    assert cfg.min_observations == 250
