"""Snapshot immutability and secret-handling tests (DESIGN.md §4.1, §4.2)."""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src.config import FRED_API_KEY_ENV, fred_api_key, load_config
from src.data_loader import load_snapshot, sha256, write_snapshot


@pytest.fixture
def temp_cfg(tmp_path, cfg):
    """A config pointing at a scratch raw directory."""
    import dataclasses

    return dataclasses.replace(cfg, raw_dir=tmp_path / "raw")


def test_write_snapshot_refuses_to_overwrite(temp_cfg):
    """Immutability is enforced in code, not by convention (§4.1)."""
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2))
    stamp = pd.Timestamp("2024-05-01")

    write_snapshot(df, "prices", temp_cfg, pull_date=stamp)

    with pytest.raises(FileExistsError, match="immutable"):
        write_snapshot(df, "prices", temp_cfg, pull_date=stamp)


def test_manifest_records_a_hash_for_every_snapshot(temp_cfg):
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2))
    path = write_snapshot(df, "prices", temp_cfg, pull_date=pd.Timestamp("2024-05-01"))
    write_snapshot(df, "macro", temp_cfg, pull_date=pd.Timestamp("2024-05-02"))

    manifest = pd.read_csv(temp_cfg.raw_dir / "MANIFEST.csv")
    assert len(manifest) == 2
    assert set(manifest.kind) == {"prices", "macro"}

    row = manifest[manifest.filename == path.name].iloc[0]
    assert row.sha256 == sha256(path)
    assert row.n_rows == 2


def test_pinned_snapshot_date_is_honoured(temp_cfg):
    import dataclasses

    old = pd.DataFrame({"a": [1.0]}, index=pd.date_range("2020-01-01", periods=1))
    new = pd.DataFrame({"a": [9.0]}, index=pd.date_range("2020-01-01", periods=1))
    write_snapshot(old, "prices", temp_cfg, pull_date=pd.Timestamp("2024-05-01"))
    write_snapshot(new, "prices", temp_cfg, pull_date=pd.Timestamp("2024-06-01"))

    latest, latest_path = load_snapshot("prices", temp_cfg)
    assert latest.iloc[0, 0] == 9.0
    assert "20240601" in latest_path.name

    pinned_cfg = dataclasses.replace(temp_cfg, snapshot_date="2024-05-01")
    pinned, pinned_path = load_snapshot("prices", pinned_cfg)
    assert pinned.iloc[0, 0] == 1.0
    assert "20240501" in pinned_path.name


def test_missing_pinned_snapshot_fails_loudly(temp_cfg):
    import dataclasses

    df = pd.DataFrame({"a": [1.0]}, index=pd.date_range("2020-01-01", periods=1))
    write_snapshot(df, "prices", temp_cfg, pull_date=pd.Timestamp("2024-05-01"))

    pinned_cfg = dataclasses.replace(temp_cfg, snapshot_date="2023-01-01")
    with pytest.raises(FileNotFoundError, match="pins snapshot_date"):
        load_snapshot("prices", pinned_cfg)


def test_config_contains_no_secret():
    """§4.2: the key lives in the environment and nowhere else."""
    cfg_text = (load_config().repo_root / "config.yaml").read_text()
    assert FRED_API_KEY_ENV not in cfg_text or "environment variable" in cfg_text

    key = os.environ.get(FRED_API_KEY_ENV)
    if key:
        assert key not in cfg_text, "The live FRED key appears in config.yaml."


def test_fred_api_key_fails_with_instructions_when_unset(monkeypatch):
    monkeypatch.delenv(FRED_API_KEY_ENV, raising=False)

    with pytest.raises(RuntimeError, match=FRED_API_KEY_ENV):
        fred_api_key()


@pytest.mark.network
def test_live_fetch_returns_daily_series(cfg):
    """Confirms the live loaders still work. Deselected by default."""
    from src.data_loader import fetch_macro

    macro = fetch_macro(cfg)
    assert "DGS2" in macro.columns
    assert len(macro) > 5000
