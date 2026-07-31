"""Month-end alignment tests (DESIGN.md §4.3).

§4.3 warns this rule "will silently destroy the signal if handled wrong", so it
is tested directly rather than through model output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import _assert_not_monthly
from src.features import align_macro_to_anchors, spy_anchor_dates

# Hand-verified last SPY trading days. Each month-end here falls on a weekend or
# holiday, so a naive "use the calendar month-end" implementation would break.
KNOWN_ANCHORS = {
    "1999-01-31": "1999-01-29",  # month-end Sunday
    "2016-12-31": "2016-12-30",  # month-end Saturday
    "2020-02-29": "2020-02-28",  # month-end Saturday
    "2020-04-30": "2020-04-30",  # ordinary Thursday
    "2010-12-31": "2010-12-31",  # ordinary Friday
}


def _daily_macro(dates, values, name="X"):
    return pd.DataFrame({name: values}, index=pd.DatetimeIndex(dates))


def test_anchor_is_last_benchmark_trading_day(dev_panel):
    for month, expected in KNOWN_ANCHORS.items():
        stamp = pd.Timestamp(month)
        if stamp not in dev_panel.index:
            continue
        assert dev_panel.at[stamp, "anchor_date"] == pd.Timestamp(expected)


def test_anchor_never_exceeds_its_month(dev_panel):
    """An anchor leaking into the next month would import future information."""
    for month, anchor in dev_panel["anchor_date"].items():
        assert anchor <= month
        assert anchor.to_period("M") == month.to_period("M")


def test_spy_anchor_dates_uses_benchmark_calendar():
    """Anchors follow the benchmark, not whichever ticker traded latest."""
    dates = pd.to_datetime(["2020-01-29", "2020-01-30", "2020-01-31"])
    prices = pd.DataFrame({"SPY": [1.0, 2.0, np.nan], "XLE": [1.0, 2.0, 3.0]}, index=dates)

    anchors = spy_anchor_dates(prices, "SPY")
    assert anchors.iloc[0] == pd.Timestamp("2020-01-30")


def test_macro_lookback_cap_is_exact_in_calendar_days():
    """A value exactly 7 days old is used; 8 days old is not (§4.3 step 3)."""
    anchors = pd.Series(
        [pd.Timestamp("2020-01-31")], index=pd.DatetimeIndex(["2020-01-31"], name="month")
    )

    on_cap = _daily_macro(["2020-01-24"], [5.0])  # 7 calendar days before
    levels, exclusions = align_macro_to_anchors(on_cap, anchors, lookback_days=7)
    assert levels.iloc[0, 0] == 5.0
    assert exclusions.empty

    past_cap = _daily_macro(["2020-01-23"], [5.0])  # 8 calendar days before
    levels, exclusions = align_macro_to_anchors(past_cap, anchors, lookback_days=7)
    assert pd.isna(levels.iloc[0, 0])
    assert len(exclusions) == 1
    assert exclusions.iloc[0]["series"] == "X"


def test_macro_never_reaches_forward():
    """An observation after the anchor must never be used, however close."""
    anchors = pd.Series(
        [pd.Timestamp("2020-01-31")], index=pd.DatetimeIndex(["2020-01-31"], name="month")
    )
    future_only = _daily_macro(["2020-02-01"], [99.0])

    levels, exclusions = align_macro_to_anchors(future_only, anchors, lookback_days=7)
    assert pd.isna(levels.iloc[0, 0]), "Used an observation dated after the anchor."
    assert len(exclusions) == 1


def test_gap_yields_nan_not_stale_value():
    """An 8-day hole must produce NaN, not the last value carried forward."""
    anchors = pd.Series(
        [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")],
        index=pd.DatetimeIndex(["2020-01-31", "2020-02-29"], name="month"),
    )
    macro = _daily_macro(["2020-01-31", "2020-02-19"], [1.0, 2.0])

    levels, exclusions = align_macro_to_anchors(macro, anchors, lookback_days=7)
    assert levels.iloc[0, 0] == 1.0
    assert pd.isna(levels.iloc[1, 0]), "Stale January value leaked into February."
    assert len(exclusions) == 1


def test_required_set_limits_which_series_can_exclude():
    """Short-history robustness series must not invalidate otherwise good months."""
    anchors = pd.Series(
        [pd.Timestamp("2020-01-31")], index=pd.DatetimeIndex(["2020-01-31"], name="month")
    )
    macro = pd.DataFrame(
        {"DGS2": [1.5], "SHORT_HISTORY": [np.nan]},
        index=pd.DatetimeIndex(["2020-01-31"]),
    )

    _, exclusions = align_macro_to_anchors(macro, anchors, 7, required={"DGS2"})
    assert exclusions.empty

    _, exclusions_all = align_macro_to_anchors(macro, anchors, 7, required=None)
    assert len(exclusions_all) == 1


def test_monthly_frequency_series_are_rejected():
    """§4.3 requires this be enforced by a test.

    FRED's monthly series are period *averages* and will not align with a
    month-end price, so a series landing almost entirely on month-ends is
    refused at load time.
    """
    month_ends = pd.date_range("2000-01-31", periods=48, freq="ME")
    monthly = pd.DataFrame({"DGS2": np.arange(48.0)}, index=month_ends)

    with pytest.raises(RuntimeError, match="monthly series"):
        _assert_not_monthly(monthly)

    daily = pd.DataFrame(
        {"DGS2": np.arange(400.0)}, index=pd.date_range("2000-01-03", periods=400, freq="B")
    )
    _assert_not_monthly(daily)  # must not raise


def test_panel_month_index_is_month_end(dev_panel):
    for month in dev_panel.index:
        assert month == month + pd.offsets.MonthEnd(0)
