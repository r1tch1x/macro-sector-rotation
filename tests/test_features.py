"""Feature construction tests (DESIGN.md §5, §4.4).

Includes the future-perturbation check of §16.1 applied to the Phase 0 path:
changing data after date T must not alter any feature at or before T.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import BP_PER_PCT, build_features, build_returns, required_series


@pytest.fixture
def levels():
    """Three months of synthetic month-end macro levels, in percent."""
    index = pd.DatetimeIndex(["2020-01-31", "2020-02-29", "2020-03-31"], name="month")
    return pd.DataFrame(
        {
            "DGS2": [1.00, 1.25, 0.50],
            "DGS10": [2.00, 2.10, 1.00],
            "DBAA": [4.00, 4.50, 6.00],
            "DAAA": [3.00, 3.20, 3.50],
            "DCOILWTICO": [50.0, 55.0, 25.0],
            "DGS3MO": [1.50, 1.55, 0.10],
        },
        index=index,
    )


def test_rate_features_are_in_basis_points(levels, cfg):
    features = build_features(levels, cfg)
    # 1.00% -> 1.25% is +25bp.
    assert features["d_2y_bp"].iloc[1] == pytest.approx(25.0)
    assert BP_PER_PCT == 100.0


def test_slope_is_built_then_differenced(levels, cfg):
    """Slope = 10Y - 2Y as a level, then differenced (§5 Feature 2)."""
    features = build_features(levels, cfg)

    assert features["slope_pct"].iloc[0] == pytest.approx(1.00)
    assert features["slope_pct"].iloc[1] == pytest.approx(0.85)
    # Slope fell 15bp: the 10Y rose 10bp while the 2Y rose 25bp (flattening).
    assert features["d_slope_bp"].iloc[1] == pytest.approx(-15.0)


def test_slope_change_equals_d10y_minus_d2y(levels, cfg):
    """The two rate features must decompose the full rate move without overlap."""
    features = build_features(levels, cfg)
    d_10y = levels["DGS10"].diff() * BP_PER_PCT
    assert features["d_slope_bp"].dropna().to_numpy() == pytest.approx(
        (d_10y - features["d_2y_bp"]).dropna().to_numpy()
    )


def test_credit_spread_excludes_treasury_legs(levels, cfg):
    """The primary credit feature must be a pure corporate spread (§4.2)."""
    features = build_features(levels, cfg)

    assert features["credit_pct"].iloc[0] == pytest.approx(1.00)  # 4.00 - 3.00
    assert features["d_credit_bp"].iloc[1] == pytest.approx(30.0)  # 1.30 - 1.00

    assert cfg.credit_primary.long_leg == "DBAA"
    assert cfg.credit_primary.short_leg == "DAAA"
    assert not any(leg.startswith("DGS") for leg in cfg.credit_primary.series_ids), (
        "The credit feature must not contain a Treasury yield; the rate features "
        "already carry it (§4.2)."
    )


def test_oil_return_guards_non_positive_prices(levels, cfg):
    """WTI printed negative in April 2020; the ratio is meaningless there (§4.4)."""
    levels = levels.copy()
    levels.loc["2020-03-31", "DCOILWTICO"] = -10.0

    features = build_features(levels, cfg)
    assert pd.isna(features["oil_ret"].iloc[2]), "Computed a return from a negative price."
    assert features["oil_ret"].iloc[1] == pytest.approx(0.10)  # 50 -> 55, unaffected


def test_oil_return_after_a_guarded_month_is_also_nan(levels, cfg):
    """The month *following* a bad print has no valid base price either."""
    levels = levels.copy()
    levels.loc["2020-02-29", "DCOILWTICO"] = 0.0

    features = build_features(levels, cfg)
    assert pd.isna(features["oil_ret"].iloc[1])
    assert pd.isna(features["oil_ret"].iloc[2])


def test_no_momentum_feature_in_sensitivity_model(cfg, levels):
    """Momentum is a forecasting variable and must not appear here (§6.1)."""
    features = build_features(levels, cfg)
    assert not [c for c in features.columns if "mom" in c.lower()]
    assert not [f for f in cfg.sensitivity_features if "mom" in f.lower()]


def test_relative_return_is_sector_minus_benchmark(cfg):
    index = pd.DatetimeIndex(["2020-01-31", "2020-02-29"], name="month")
    prices = pd.DataFrame(
        {t: [100.0, 110.0] for t in cfg.all_tickers}, index=index
    )
    prices["XLE"] = [100.0, 120.0]

    returns = build_returns(prices, cfg)
    assert returns["r_SPY"].iloc[1] == pytest.approx(0.10)
    assert returns["rrel_XLE"].iloc[1] == pytest.approx(0.10)  # 0.20 - 0.10
    assert returns["rrel_XLF"].iloc[1] == pytest.approx(0.0)


def test_required_series_excludes_robustness_only_series(cfg):
    required = required_series(cfg)
    assert {"DGS2", "DGS10", "DCOILWTICO", "DBAA", "DAAA"} <= required
    assert "BAMLH0A0HYM2" not in required, (
        "The ICE BofA series has a ~3-year history and must not gate 25 years of months."
    )


def test_future_perturbation_cannot_change_past_features(levels, cfg):
    """§16.1's central test, applied to the Phase 0 feature path.

    Modifying every value after T must leave all features at or before T
    bit-identical.
    """
    cutoff = pd.Timestamp("2020-02-29")
    baseline = build_features(levels, cfg)

    perturbed_levels = levels.copy()
    perturbed_levels.loc[perturbed_levels.index > cutoff] *= 3.7
    perturbed = build_features(perturbed_levels, cfg)

    before = baseline.loc[:cutoff]
    after = perturbed.loc[:cutoff]

    for column in before.columns:
        np.testing.assert_array_equal(
            before[column].to_numpy(),
            after[column].to_numpy(),
            err_msg=f"Feature {column} at or before {cutoff.date()} changed when future data changed.",
        )


def test_future_perturbation_on_the_real_panel(dev_panel, cfg):
    """Same check against real data rather than a three-row synthetic frame."""
    cutoff = pd.Timestamp("2005-06-30")
    level_columns = [c for c in dev_panel.columns if c.startswith("lvl_")]
    levels = dev_panel[level_columns].rename(columns=lambda c: c[4:])

    baseline = build_features(levels, cfg)
    perturbed_levels = levels.copy()
    perturbed_levels.loc[perturbed_levels.index > cutoff] *= 2.0
    perturbed = build_features(perturbed_levels, cfg)

    pd.testing.assert_frame_equal(baseline.loc[:cutoff], perturbed.loc[:cutoff])
