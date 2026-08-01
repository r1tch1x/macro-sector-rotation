"""Snapshot immutability and secret-handling tests (DESIGN.md §4.1, §4.2)."""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src.config import FRED_API_KEY_ENV, fred_api_key, load_config
from src.data_loader import (
    SnapshotIntegrityError,
    load_snapshot,
    sha256,
    verify_manifest,
    verify_snapshot,
    write_snapshot,
)


@pytest.fixture
def temp_cfg(tmp_path, cfg):
    """A config pointing at a scratch raw directory, with the pin cleared.

    `config.yaml` pins `snapshot_date` to the production pull (v2.8), which is
    correct for every run script and wrong for these tests: they write their own
    scratch snapshots under invented dates and are exercising the *mechanics* of
    resolution, integrity and immutability, not the project's choice of pull. The
    tests that care about pinning set their own date explicitly.
    """
    import dataclasses

    return dataclasses.replace(cfg, raw_dir=tmp_path / "raw", snapshot_date=None)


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


def test_altered_snapshot_is_refused_at_load(temp_cfg):
    """Write-side immutability is not enough; the read side must verify (§4.1).

    `write_snapshot` stops *this* code from overwriting a snapshot. It cannot
    stop an editor, a stray `to_parquet`, or a half-restored backup. The
    manifest hash is what makes the guarantee hold across time, so it is checked
    before the file is read rather than only when someone thinks to audit.
    """
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2))
    path = write_snapshot(df, "prices", temp_cfg, pull_date=pd.Timestamp("2024-05-01"))

    load_snapshot("prices", temp_cfg)  # intact: must not raise

    tampered = pd.DataFrame({"a": [1.0, 99.0]}, index=pd.date_range("2020-01-01", periods=2))
    tampered.to_parquet(path)

    with pytest.raises(SnapshotIntegrityError, match="does not match its manifest"):
        load_snapshot("prices", temp_cfg)


def test_unrecorded_snapshot_is_refused(temp_cfg):
    """A snapshot outside the manifest is unattributable, so it is not usable."""
    df = pd.DataFrame({"a": [1.0]}, index=pd.date_range("2020-01-01", periods=1))
    write_snapshot(df, "prices", temp_cfg, pull_date=pd.Timestamp("2024-05-01"))

    # A file that appeared without going through `write_snapshot`.
    stray = temp_cfg.raw_dir / "prices_20240701.parquet"
    df.to_parquet(stray)

    with pytest.raises(SnapshotIntegrityError, match="not recorded"):
        load_snapshot("prices", temp_cfg)


def test_verify_snapshot_returns_the_digest_when_intact(temp_cfg):
    df = pd.DataFrame({"a": [1.0]}, index=pd.date_range("2020-01-01", periods=1))
    path = write_snapshot(df, "prices", temp_cfg, pull_date=pd.Timestamp("2024-05-01"))

    assert verify_snapshot(path, temp_cfg) == sha256(path)


def test_verify_manifest_reports_absent_files_without_raising(temp_cfg):
    """`data/raw/` is gitignored, so a fresh clone has the history without the bytes.

    That is normal and must be reported, not raised on — only reading an altered
    file is fatal.
    """
    df = pd.DataFrame({"a": [1.0]}, index=pd.date_range("2020-01-01", periods=1))
    path = write_snapshot(df, "prices", temp_cfg, pull_date=pd.Timestamp("2024-05-01"))

    status = verify_manifest(temp_cfg)
    assert status.iloc[0].present and status.iloc[0].matches

    path.unlink()
    absent = verify_manifest(temp_cfg)
    assert not absent.iloc[0].present
    assert not absent.iloc[0].matches


def test_the_committed_manifest_matches_the_snapshots_on_disk(cfg):
    """The real `data/raw/` must be internally consistent, when it is present."""
    status = verify_manifest(cfg)
    if status.empty or not status.present.any():
        pytest.skip("No local snapshot; run `python scripts/fetch_data.py`.")

    mismatched = status[status.present & ~status.matches]
    assert mismatched.empty, f"Snapshot(s) altered since the pull: {list(mismatched.filename)}"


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
