"""Build the committed development-period test fixture (DESIGN.md §16.3).

The §6.1 sign checks are a hard gate, so they must run offline and in CI. The
fixture holds the **development period only** (1999-2010), which means the test
suite structurally cannot read the locked test window.

Regenerate deliberately, never hand-edit:

    python scripts/make_fixture.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data_loader import load_snapshot
from src.features import build_panel

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "monthly_panel_1999_2015.csv"

# Development + validation. The hard gates are evaluated on this window (v2.4),
# so the fixture must cover it — and it still stops before 2016, so the test
# suite structurally cannot read the locked test window.
FIXTURE_PERIOD = "development_plus_validation"


def main() -> int:
    cfg = load_config()
    prices, prices_path = load_snapshot("prices", cfg)
    macro, macro_path = load_snapshot("macro", cfg)

    panel = build_panel(prices, macro, cfg, {"prices": prices_path.name, "macro": macro_path.name})
    start, end = cfg.period_bounds(FIXTURE_PERIOD)
    pretest = panel.monthly.loc[start:end]

    test_start, _ = cfg.period_bounds("test")
    if pretest.index.max() >= test_start:
        raise AssertionError("Fixture would reach into the locked test window.")

    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    pretest.to_csv(FIXTURE_PATH)

    print(f"Wrote {FIXTURE_PATH.relative_to(Path.cwd())}")
    print(f"  {len(pretest)} months, {pretest.index.min().date()} to {pretest.index.max().date()}")
    print(f"  sources: {prices_path.name}, {macro_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
