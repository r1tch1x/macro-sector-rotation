"""The one supported way to get a research panel (DESIGN.md §4.1, §4.3, §4.4).

Phase 0 built its panel inline, and `scripts/make_fixture.py` built the same
panel a second time with the verification and validation steps in a different
order. Two call sites that each assemble the sequence by hand is one call site
too many: the guarantee this project makes about its data is only as strong as
the *weakest* path that produces a panel.

So the sequence is defined once, here, and every entry point calls it:

    1. locate the snapshot pinned by `config.yaml: snapshot_date` (§4.1)
    2. verify its SHA256 against the tracked `MANIFEST.csv` (§4.1)
    3. build the monthly panel on month-end anchors (§4.3)
    4. run every §4.4 validation gate, raising on failure

There is no `skip_validation` argument, deliberately. A caller that wants an
unvalidated panel is a caller about to publish a number derived from data the
gates would have rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import Config
from .data_loader import load_snapshot, verify_manifest
from .data_validation import ValidationReport, validate
from .features import Panel, build_panel


@dataclass
class BuiltPanel:
    """A validated panel plus everything needed to attribute it to a pull."""

    panel: Panel
    report: ValidationReport
    sources: dict[str, str]
    paths: dict[str, Path]

    @property
    def monthly(self) -> pd.DataFrame:
        return self.panel.monthly

    def provenance(self) -> dict:
        """Snapshot identity and panel shape, for an artifact's provenance block."""
        return {
            "snapshots": self.sources,
            "months": int(len(self.monthly)),
            "first_month": str(self.monthly.index.min().date()),
            "last_month": str(self.monthly.index.max().date()),
            "usable_months": int(self.report.n_usable),
            "incomplete_month_series_pairs": int(len(self.panel.exclusions)),
            "validation_passed": bool(self.report.passed),
        }


def build_validated_panel(cfg: Config) -> BuiltPanel:
    """Load the pinned snapshots, build the panel, and run the §4.4 gates.

    Raises `SnapshotIntegrityError` if a snapshot disagrees with the manifest and
    `ValidationError` if any gate fails. Both are fatal by design — a panel that
    fails either check must not reach a model.
    """
    prices, prices_path = load_snapshot("prices", cfg)
    macro, macro_path = load_snapshot("macro", cfg)

    sources = {"prices": prices_path.name, "macro": macro_path.name}
    paths = {"prices": prices_path, "macro": macro_path}

    panel = build_panel(prices, macro, cfg, sources)
    report = validate(panel, cfg)
    return BuiltPanel(panel=panel, report=report, sources=sources, paths=paths)


def manifest_status(cfg: Config) -> pd.DataFrame:
    """Integrity of every snapshot the manifest knows about (§4.1).

    Reported by the run scripts so a stale or altered snapshot is visible in the
    run's own output, not only at the moment something tries to read it.
    """
    return verify_manifest(cfg)
