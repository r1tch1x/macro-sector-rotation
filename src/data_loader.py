"""Raw data retrieval and immutable snapshotting (DESIGN.md §4.1, §4.2).

Two rules govern this module:

1. Snapshots are immutable. `write_snapshot` refuses to overwrite, so
   immutability is enforced by code rather than by convention.
2. Everything downstream reads snapshots, never the live API. Only
   `scripts/fetch_data.py` should call `fetch_prices` / `fetch_macro`.

`data/raw/` is gitignored, so the snapshots themselves are not portable.
`data/raw/MANIFEST.csv` is tracked and records a SHA256 for every snapshot ever
written, which is what makes a historical run auditable (v2.1).
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import Config, fred_api_key

MANIFEST_NAME = "MANIFEST.csv"
MANIFEST_COLUMNS = [
    "filename",
    "kind",
    "sha256",
    "n_rows",
    "n_cols",
    "date_min",
    "date_max",
    "pulled_at_utc",
]
_SNAPSHOT_RE = re.compile(r"^(?P<kind>[a-z_]+)_(?P<date>\d{8})\.parquet$")


# --------------------------------------------------------------------------
# Fetching (network)
# --------------------------------------------------------------------------


def fetch_prices(cfg: Config) -> pd.DataFrame:
    """Download daily adjusted ETF closes.

    `auto_adjust=True` is passed explicitly rather than relying on the yfinance
    default, because that default has changed across versions and returns would
    silently exclude dividends if it flipped (§4.1).

    Returns a date-indexed frame with one column per ticker.
    """
    import yfinance as yf

    raw = yf.download(
        tickers=cfg.all_tickers,
        start=cfg.start,
        auto_adjust=True,
        progress=False,
        actions=False,
        group_by="column",
    )
    if raw.empty:
        raise RuntimeError("yfinance returned no rows; check connectivity and tickers.")

    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    close = close.reindex(columns=cfg.all_tickers)

    missing = [t for t in cfg.all_tickers if close[t].notna().sum() == 0]
    if missing:
        raise RuntimeError(f"No price history returned for: {missing}")

    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close.index.name = "date"
    return close.sort_index()


def fetch_macro(cfg: Config) -> pd.DataFrame:
    """Download daily FRED series.

    Daily frequency only. FRED's pre-built monthly series are period *averages*
    and will not align with a month-end ETF price (§4.3), so `fredapi` is called
    without any frequency/aggregation argument and the result is asserted to be
    higher-than-monthly frequency.
    """
    from fredapi import Fred

    fred = Fred(api_key=fred_api_key())

    series = {}
    for series_id in cfg.fred_series:
        observations = fred.get_series(series_id, observation_start=cfg.start)
        if observations.empty:
            raise RuntimeError(f"FRED returned no observations for {series_id}.")
        series[series_id] = observations

    macro = pd.DataFrame(series)
    macro.index = pd.DatetimeIndex(macro.index).tz_localize(None).normalize()
    macro.index.name = "date"
    macro = macro.sort_index()

    _assert_not_monthly(macro)
    return macro


def _assert_not_monthly(macro: pd.DataFrame) -> None:
    """Fail if a series looks like FRED's monthly-average frequency (§4.3).

    A daily series has many observations that are not month-end. A monthly
    series has essentially none. This is the enforcement §4.3 asks for.
    """
    for column in macro.columns:
        observed = macro[column].dropna().index
        if len(observed) < 24:
            continue
        is_month_end = observed == (observed + pd.offsets.MonthEnd(0))
        if is_month_end.mean() > 0.9:
            raise RuntimeError(
                f"{column} looks like a monthly series ("
                f"{is_month_end.mean():.0%} of observations land on month-end). "
                "Monthly FRED series are period averages and must never be used; "
                "fetch the daily series instead (DESIGN.md §4.3)."
            )


# --------------------------------------------------------------------------
# Snapshots (disk)
# --------------------------------------------------------------------------


def snapshot_path(cfg: Config, kind: str, pull_date: pd.Timestamp | None = None) -> Path:
    """Path for a snapshot of `kind` pulled on `pull_date` (default: today)."""
    stamp = (pull_date or pd.Timestamp.now()).strftime("%Y%m%d")
    return cfg.raw_dir / f"{kind}_{stamp}.parquet"


def write_snapshot(
    df: pd.DataFrame,
    kind: str,
    cfg: Config,
    pull_date: pd.Timestamp | None = None,
) -> Path:
    """Write an immutable dated snapshot and record it in the manifest.

    Raises if the target already exists. Re-pulling on a day that already has a
    snapshot is a mistake, not a refresh: overwriting would let a silent data
    revision change historical output (§4.1).
    """
    path = snapshot_path(cfg, kind, pull_date)
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. Snapshots are immutable (DESIGN.md §4.1). "
            "Delete it deliberately if you really mean to re-pull."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    _append_manifest(path, kind, df, cfg)
    return path


def load_snapshot(kind: str, cfg: Config) -> tuple[pd.DataFrame, Path]:
    """Load the pinned snapshot, or the newest if `snapshot_date` is null.

    Returns `(df, path)` so callers can record provenance in their outputs —
    every artifact should be traceable to the exact pull it came from.
    """
    available = find_snapshots(kind, cfg)
    if not available:
        raise FileNotFoundError(
            f"No {kind} snapshot in {cfg.raw_dir}. Run `python scripts/fetch_data.py` first."
        )

    if cfg.snapshot_date is None:
        path = available[-1]
    else:
        wanted = snapshot_path(cfg, kind, pd.Timestamp(cfg.snapshot_date))
        if wanted not in available:
            raise FileNotFoundError(
                f"config.yaml pins snapshot_date={cfg.snapshot_date!r} but {wanted.name} "
                f"is not present. Available: {[p.name for p in available]}"
            )
        path = wanted

    df = pd.read_parquet(path)
    return df, path


def find_snapshots(kind: str, cfg: Config) -> list[Path]:
    """All snapshots of `kind` on disk, oldest first."""
    if not cfg.raw_dir.exists():
        return []
    matches = []
    for path in cfg.raw_dir.iterdir():
        parsed = _SNAPSHOT_RE.match(path.name)
        if parsed and parsed.group("kind") == kind:
            matches.append(path)
    return sorted(matches, key=lambda p: _SNAPSHOT_RE.match(p.name).group("date"))


def sha256(path: Path) -> str:
    """SHA256 of a file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _append_manifest(path: Path, kind: str, df: pd.DataFrame, cfg: Config) -> None:
    """Append one row to the tracked snapshot manifest."""
    manifest_path = cfg.raw_dir / MANIFEST_NAME
    row = {
        "filename": path.name,
        "kind": kind,
        "sha256": sha256(path),
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "date_min": str(df.index.min().date()),
        "date_max": str(df.index.max().date()),
        "pulled_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    existing = (
        pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame(columns=MANIFEST_COLUMNS)
    )
    updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    updated.to_csv(manifest_path, index=False)
