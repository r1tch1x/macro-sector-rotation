"""Pull raw data and write immutable snapshots (DESIGN.md §4.1).

This is the only module permitted to touch the network. Everything else reads
snapshots from `data/raw/`.

    python scripts/fetch_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data_loader import (
    fetch_factors,
    fetch_macro,
    fetch_prices,
    load_snapshot,
    snapshot_path,
    write_snapshot,
)


def _pull(kind: str, fetcher, cfg, label: str):
    """Fetch and snapshot `kind`, unless today's snapshot already exists.

    Skipping keeps the script re-runnable without weakening immutability:
    `write_snapshot` still refuses to overwrite. To genuinely re-pull, delete
    today's file deliberately.
    """
    target = snapshot_path(cfg, kind)
    if target.exists():
        existing, _ = load_snapshot(kind, cfg)
        print(f"{target.name} already exists — skipping {label} fetch ({len(existing)} rows).")
        return existing

    print(f"Fetching {label} from {cfg.start} ...")
    df = fetcher(cfg)
    path = write_snapshot(df, kind, cfg)
    print(
        f"  wrote {path.name}: {len(df)} rows, "
        f"{df.index.min().date()} to {df.index.max().date()}"
    )
    return df


def main() -> int:
    cfg = load_config()

    _pull("prices", fetch_prices, cfg, f"{len(cfg.all_tickers)} tickers")
    macro = _pull("macro", fetch_macro, cfg, f"{len(cfg.fred_series)} FRED series")

    print("\nNon-null observations per series:")
    for column in macro.columns:
        observed = macro[column].dropna()
        span = f"{observed.index.min().date()} to {observed.index.max().date()}"
        print(f"  {column:16s} {len(observed):>6d}   {span}")

    # §10.3's Fama-French factors. A separate snapshot kind so it inherits the
    # same immutability, manifest and SHA256-on-read guarantees as everything
    # else (§4.1) rather than being a loose CSV nobody can attribute to a pull.
    _pull("factors", fetch_factors, cfg, "Fama-French factors + momentum (Ken French library)")

    print(f"\nManifest updated: {cfg.raw_dir / 'MANIFEST.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
