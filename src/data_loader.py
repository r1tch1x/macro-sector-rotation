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


class SnapshotIntegrityError(RuntimeError):
    """A snapshot on disk disagrees with `MANIFEST.csv`.

    `data/raw/` is gitignored, so the manifest is the only tracked evidence of
    what a historical run actually read (§4.1, v2.1). A file whose hash has
    drifted is therefore not a recoverable condition: any result derived from it
    is unattributable, and the run must stop rather than quietly proceed.
    """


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


FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "F-F_Research_Data_Factors_CSV.zip": ["mkt_rf", "smb", "hml", "rf"],
    "F-F_Momentum_Factor_CSV.zip": ["mom"],
}


def fetch_factors(cfg: Config) -> pd.DataFrame:
    """Download the Fama-French research factors plus momentum (§10.3).

    §10.3 names the Ken French data library and offers a constructed proxy only
    "if unavailable offline". It is available, so the real factors are used and
    the fallback is not needed — though a panel-derived sector-momentum proxy is
    still reported beside them by `risk_decomposition`, because the strategy's own
    momentum feature is *relative sector* momentum while French's MOM is
    cross-sectional single-stock momentum. They are different controls and both
    are worth seeing.

    Returned **monthly**, in decimals, indexed by calendar month-end. Note the
    one approximation this carries (v2.8): French's months are calendar months
    and this project's are anchored on the last SPY trading day (§4.3). For
    monthly equity returns the two coincide — CRSP monthly returns run
    last-trading-day to last-trading-day — so the alignment is treated as exact
    and recorded as an approximation rather than asserted.
    """
    import io
    import re
    import urllib.request
    import zipfile

    frames = []
    for filename, columns in FRENCH_FILES.items():
        with urllib.request.urlopen(FRENCH_BASE_URL + filename, timeout=60) as response:
            payload = response.read()

        archive = zipfile.ZipFile(io.BytesIO(payload))
        text = archive.read(archive.namelist()[0]).decode("latin-1")

        # The files carry a prose header, then monthly rows keyed YYYYMM, then an
        # annual section keyed YYYY. Matching the six-digit key takes the monthly
        # block and nothing else, without depending on the header's line count.
        rows = []
        for line in text.splitlines():
            match = re.match(r"^\s*((?:19|20)\d{4})\s*,(.*)$", line)
            if not match:
                continue
            values = [float(v) for v in match.group(2).split(",")]
            rows.append([match.group(1), *values])

        if not rows:
            raise RuntimeError(f"No monthly rows parsed from {filename}; the layout has changed.")

        frame = pd.DataFrame(rows, columns=["month", *columns])
        frame.index = pd.to_datetime(frame.pop("month"), format="%Y%m") + pd.offsets.MonthEnd(0)
        frames.append(frame)

    factors = pd.concat(frames, axis=1).sort_index()

    # French publishes percent; this project works in decimals (CLAUDE.md).
    factors = factors / 100.0
    factors = factors.loc[pd.Timestamp(cfg.start) - pd.offsets.MonthEnd(1) :]
    factors.index.name = "date"

    missing = factors.isna().sum()
    if missing.any():
        raise RuntimeError(f"Gaps in the French factor series: {missing[missing > 0].to_dict()}")
    return factors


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


def load_snapshot(kind: str, cfg: Config, verify: bool = True) -> tuple[pd.DataFrame, Path]:
    """Load the pinned snapshot, or the newest if `snapshot_date` is null.

    Returns `(df, path)` so callers can record provenance in their outputs —
    every artifact should be traceable to the exact pull it came from.

    The file's SHA256 is checked against `MANIFEST.csv` before it is read.
    Immutability was previously enforced only on the *write* side, which stops
    this code from overwriting a snapshot but not a stray `to_parquet`, an
    editor, or a partially restored backup from changing one underneath a later
    run. `verify=False` exists for tests that deliberately construct an
    unrecorded snapshot; production paths leave it on.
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

    if verify:
        verify_snapshot(path, cfg)

    df = pd.read_parquet(path)
    return df, path


def read_manifest(cfg: Config) -> pd.DataFrame:
    """The tracked snapshot manifest, or an empty frame if none exists yet."""
    manifest_path = cfg.raw_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.read_csv(manifest_path)


def verify_snapshot(path: Path, cfg: Config) -> str:
    """Check one snapshot's SHA256 against the manifest; return the digest.

    Raises `SnapshotIntegrityError` if the file is unrecorded or has changed.
    An unrecorded file is treated as a failure rather than a warning: a snapshot
    outside the manifest cannot be attributed to any pull, so a result derived
    from it is not reproducible even in principle (§4.1).
    """
    manifest = read_manifest(cfg)
    recorded = manifest[manifest.filename == path.name]

    if recorded.empty:
        raise SnapshotIntegrityError(
            f"{path.name} is not recorded in {MANIFEST_NAME}. Snapshots are only "
            "auditable through the manifest, which is the tracked half of the "
            "immutability rule (DESIGN.md §4.1). Re-pull via "
            "`python scripts/fetch_data.py`, which records what it writes."
        )

    digest = sha256(path)
    expected = str(recorded.iloc[-1].sha256)
    if digest != expected:
        raise SnapshotIntegrityError(
            f"{path.name} does not match its manifest entry.\n"
            f"  manifest: {expected}\n"
            f"  on disk:  {digest}\n"
            "Snapshots are immutable (DESIGN.md §4.1). Any result computed from "
            "this file is unattributable — restore the original or re-pull to a "
            "new dated filename rather than continuing."
        )
    return digest


def verify_manifest(cfg: Config) -> pd.DataFrame:
    """Verify every snapshot on disk against the manifest.

    Returns one row per manifest entry with `present` and `matches` flags rather
    than raising, so a caller can report the whole picture at once. A manifest
    row whose file is absent is normal — `data/raw/` is gitignored, so a fresh
    clone has the history without the bytes.
    """
    manifest = read_manifest(cfg)
    rows = []
    for _, entry in manifest.iterrows():
        path = cfg.raw_dir / str(entry.filename)
        present = path.exists()
        digest = sha256(path) if present else None
        rows.append(
            {
                "filename": entry.filename,
                "kind": entry.kind,
                "present": present,
                "matches": bool(present and digest == str(entry.sha256)),
                "sha256_manifest": entry.sha256,
                "sha256_on_disk": digest,
            }
        )
    return pd.DataFrame(rows, columns=[
        "filename", "kind", "present", "matches", "sha256_manifest", "sha256_on_disk"
    ])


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
