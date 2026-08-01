"""Configuration loading and secret handling.

The FRED API key lives in the environment and nowhere else (DESIGN.md §4.2).
`config.yaml` is committed and must never contain a credential.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"

FRED_API_KEY_ENV = "FRED_API_KEY"


@dataclass(frozen=True)
class SpreadSpec:
    """A credit spread: `long_leg` minus `short_leg` (null short leg = already a spread)."""

    name: str
    long_leg: str
    short_leg: str | None
    description: str

    @property
    def series_ids(self) -> list[str]:
        return [s for s in (self.long_leg, self.short_leg) if s]


@dataclass(frozen=True)
class Config:
    """Parsed `config.yaml`, with paths resolved against the repo root."""

    sectors: list[str]
    benchmark: str
    five_sector_view: list[str]

    start: str
    fred_series: dict[str, str]
    snapshot_date: str | None

    macro_lookback_days: int
    max_abs_monthly_return: float
    min_observations: int

    periods: dict[str, tuple[pd.Timestamp, pd.Timestamp]]

    credit_primary: SpreadSpec
    credit_robustness: list[SpreadSpec]

    sensitivity_features: list[str]
    phase0_descriptive_period: str
    phase0_gate_period: str
    scenario_lab_period: str

    bootstrap: dict[str, float | int]
    costs: dict

    raw_dir: Path
    processed_dir: Path
    outputs_dir: Path

    repo_root: Path = field(default=REPO_ROOT)

    @property
    def all_tickers(self) -> list[str]:
        """Sectors plus the benchmark, in a stable order."""
        return [*self.sectors, self.benchmark]

    def period_bounds(self, name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Resolve a named period to (start, end) timestamps.

        Supports the composite name `development_plus_validation`, which is the
        Scenario Lab fit window (§15, v2.2): it spans the start of development
        through the end of validation and deliberately stops before the locked
        test window.

        Also supports `full_sample`, which is §15's last table row — the optional
        Phase 6 descriptive refit over 1999-present. It ends at the end of the
        test window rather than at the panel's last month, because the panel runs
        into partial-year 2026 and §15 confines that data to the Current Market
        page. **Nothing fitted on this window is out-of-sample**, it produces no
        strategy return, and every artifact derived from it carries
        `fit_period = full_sample` so a reader cannot mistake it for one that is.
        """
        if name == "development_plus_validation":
            return self.periods["development"][0], self.periods["validation"][1]
        if name == "full_sample":
            return self.periods["development"][0], self.periods["test"][1]
        if name not in self.periods:
            raise KeyError(
                f"Unknown period {name!r}. Known: "
                f"{sorted(self.periods)} plus 'development_plus_validation' and 'full_sample'."
            )
        return self.periods[name]


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read `config.yaml` into a `Config`."""
    path = Path(path)
    with path.open() as handle:
        raw = yaml.safe_load(handle)

    if _looks_like_secret(raw):
        raise RuntimeError(
            f"{path} appears to contain an API key. Secrets belong in the "
            f"{FRED_API_KEY_ENV} environment variable only (DESIGN.md §4.2)."
        )

    periods = {
        name: (pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1]))
        for name, bounds in raw["periods"].items()
    }

    paths = raw["paths"]
    return Config(
        sectors=list(raw["universe"]["sectors"]),
        benchmark=raw["universe"]["benchmark"],
        five_sector_view=list(raw["universe"]["five_sector_view"]),
        start=raw["data"]["start"],
        fred_series=dict(raw["data"]["fred_series"]),
        snapshot_date=raw["data"]["snapshot_date"],
        macro_lookback_days=int(raw["alignment"]["macro_lookback_days"]),
        max_abs_monthly_return=float(raw["validation"]["max_abs_monthly_return"]),
        min_observations=int(raw["validation"]["min_observations"]),
        periods=periods,
        credit_primary=SpreadSpec(**raw["credit_spread"]["primary"]),
        credit_robustness=[SpreadSpec(**s) for s in raw["credit_spread"]["robustness"]],
        sensitivity_features=list(raw["sensitivity_model"]["features"]),
        phase0_descriptive_period=raw["sensitivity_model"]["phase0_descriptive_period"],
        phase0_gate_period=raw["sensitivity_model"]["phase0_gate_period"],
        scenario_lab_period=raw["sensitivity_model"]["scenario_lab_period"],
        bootstrap=dict(raw["bootstrap"]),
        costs=dict(raw["costs"]),
        raw_dir=REPO_ROOT / paths["raw"],
        processed_dir=REPO_ROOT / paths["processed"],
        outputs_dir=REPO_ROOT / paths["outputs"],
    )


def fred_api_key() -> str:
    """Return the FRED API key from the environment, or fail with instructions."""
    key = os.environ.get(FRED_API_KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(
            f"{FRED_API_KEY_ENV} is not set. Get a free key at "
            "https://fred.stlouisfed.org/docs/api/api_key.html and export it:\n"
            f"    export {FRED_API_KEY_ENV}=your_key_here\n"
            "It must never be written to config.yaml or committed (DESIGN.md §4.2)."
        )
    return key


def _looks_like_secret(raw: dict) -> bool:
    """Flag anything in config.yaml resembling a credential.

    Cheap guard against the most likely way a key gets committed: someone
    pastes it into config.yaml because that is where configuration lives.
    """
    suspicious = ("api_key", "apikey", "secret", "token", "password")
    for key, value in _walk(raw):
        if any(marker in key.lower() for marker in suspicious) and value:
            return True
    return False


def _walk(node, prefix: str = ""):
    """Yield (dotted_key, value) for every leaf in a nested dict/list."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _walk(value, f"{prefix}[{index}]")
    else:
        yield prefix, node
