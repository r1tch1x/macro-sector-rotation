"""Shared fixtures. Everything here is offline by default (DESIGN.md §16.3)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config  # noqa: E402

FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "monthly_panel_1999_2015.csv"


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def pretest_panel() -> pd.DataFrame:
    """Committed pre-test panel: development + validation (1999-2015).

    Covers the hard-gate evaluation window (v2.4) and deliberately cannot reach
    the locked test window — the file itself stops at 2015-12-31, so no test can
    accidentally evaluate 2016-2025.
    """
    if not FIXTURE_PATH.exists():
        pytest.fail(
            f"Missing {FIXTURE_PATH}. Regenerate it with `python scripts/make_fixture.py` "
            "(requires a data snapshot)."
        )
    return pd.read_csv(FIXTURE_PATH, index_col="month", parse_dates=["month", "anchor_date"])


@pytest.fixture(scope="session")
def dev_panel(pretest_panel, cfg) -> pd.DataFrame:
    """Development slice (1999-2010) of the committed fixture."""
    start, end = cfg.period_bounds("development")
    return pretest_panel.loc[start:end]


@pytest.fixture(scope="session")
def live_panel(cfg):
    """Full-history panel built from the local snapshot, if one is present.

    Used by tests that need months outside the development period. Skips rather
    than fails when no snapshot exists, so a fresh clone still runs the gate.
    """
    from src.data_loader import find_snapshots, load_snapshot
    from src.features import build_panel

    if not find_snapshots("prices", cfg) or not find_snapshots("macro", cfg):
        pytest.skip("No local snapshot; run `python scripts/fetch_data.py`.")

    prices, prices_path = load_snapshot("prices", cfg)
    macro, macro_path = load_snapshot("macro", cfg)
    return build_panel(prices, macro, cfg, {"prices": prices_path.name, "macro": macro_path.name})
