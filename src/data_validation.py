"""Validation gates that run before any modeling (DESIGN.md §4.4).

Hard failures raise `ValidationError`. The distinction that matters (v2.1):

- A missing calendar month in the **price** index is a hard failure. Prices come
  from continuously traded instruments, so a hole means a broken pull.
- A **macro-incomplete** month keeps its row with `NaN` features, is logged, and
  is dropped at estimation time. It is not a gap.

The ≥`min_observations` gate is evaluated on the full built panel, never on an
estimation subset — Phase 0 estimates on ~143 development-period months by
design, and that is not a validation failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .features import Panel, required_series


class ValidationError(RuntimeError):
    """A §4.4 gate failed. Modeling must not proceed."""


@dataclass
class ValidationReport:
    n_months: int
    n_usable: int
    checks: list[dict] = field(default_factory=list)
    flags: list[dict] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c["passed"] for c in self.checks)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks)

    def flags_frame(self) -> pd.DataFrame:
        columns = ["month", "series", "kind", "detail"]
        return pd.DataFrame(self.flags, columns=columns)

    def _record(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append({"check": name, "passed": bool(passed), "detail": detail})


def validate(panel: Panel, cfg: Config, raise_on_fail: bool = True) -> ValidationReport:
    """Run every §4.4 gate over the full panel."""
    monthly = panel.monthly
    report = ValidationReport(n_months=len(monthly), n_usable=0)

    _check_return_magnitude(monthly, cfg, report)
    _check_no_price_gaps(monthly, report)
    _check_macro_finite(monthly, cfg, report)
    _check_oil_positive(monthly, report)
    _check_month_index(monthly, report)
    _check_anchor_integrity(monthly, report)

    feature_cols = cfg.sensitivity_features
    usable = monthly[feature_cols].notna().all(axis=1)
    report.n_usable = int(usable.sum())
    report._record(
        "min_observations",
        report.n_usable >= cfg.min_observations,
        f"{report.n_usable} usable months with complete features "
        f"(minimum {cfg.min_observations}); {len(monthly)} months built",
    )

    if raise_on_fail and not report.passed:
        failures = [c for c in report.checks if not c["passed"]]
        raise ValidationError(
            "Validation failed (DESIGN.md §4.4):\n"
            + "\n".join(f"  - {c['check']}: {c['detail']}" for c in failures)
        )
    return report


def _check_return_magnitude(monthly: pd.DataFrame, cfg: Config, report: ValidationReport) -> None:
    """Any |monthly return| > threshold is a data error, not a market move."""
    limit = cfg.max_abs_monthly_return
    columns = [f"r_{t}" for t in cfg.all_tickers]

    offenders = []
    for column in columns:
        breaches = monthly[column].abs() > limit
        for month in monthly.index[breaches.fillna(False)]:
            value = monthly.at[month, column]
            offenders.append(f"{column} {month.date()} = {value:+.1%}")
            report.flags.append(
                {
                    "month": month,
                    "series": column,
                    "kind": "extreme_return",
                    "detail": f"{value:+.4f} exceeds ±{limit:.0%}",
                }
            )

    worst = monthly[columns].abs().max().max()
    report._record(
        "max_abs_monthly_return",
        not offenders,
        f"largest |monthly return| = {worst:.1%} (limit {limit:.0%})"
        + (f"; offenders: {offenders[:5]}" if offenders else ""),
    )


def _check_no_price_gaps(monthly: pd.DataFrame, report: ValidationReport) -> None:
    """The monthly price index must have no missing calendar month."""
    expected = pd.date_range(monthly.index.min(), monthly.index.max(), freq="ME")
    missing = expected.difference(monthly.index)
    report._record(
        "no_price_index_gaps",
        len(missing) == 0,
        f"{len(monthly)} months from {monthly.index.min().date()} to "
        f"{monthly.index.max().date()}"
        + (f"; missing {[m.date() for m in missing[:5]]}" if len(missing) else ""),
    )


def _check_macro_finite(monthly: pd.DataFrame, cfg: Config, report: ValidationReport) -> None:
    """Required macro levels must be finite wherever present.

    A `NaN` from the §4.3 lookback is an INCOMPLETE month, handled separately
    and logged. An infinity is a corrupt value and always a failure.
    """
    columns = [f"lvl_{s}" for s in sorted(required_series(cfg))]
    present = [c for c in columns if c in monthly.columns]

    non_finite = []
    for column in present:
        values = pd.to_numeric(monthly[column], errors="coerce")
        # NaN means INCOMPLETE (handled by §4.3); only ±inf is corrupt.
        bad = values.notna() & ~np.isfinite(values.to_numpy(dtype=float))
        for month in monthly.index[bad]:
            non_finite.append(f"{column} {month.date()}")
            report.flags.append(
                {"month": month, "series": column, "kind": "non_finite", "detail": "level not finite"}
            )

    incomplete = int(monthly[present].isna().any(axis=1).sum())
    report._record(
        "macro_levels_finite",
        not non_finite,
        f"{len(present)} required series checked; {incomplete} month(s) INCOMPLETE "
        f"per §4.3 (excluded, not a failure)"
        + (f"; non-finite: {non_finite[:5]}" if non_finite else ""),
    )


def _check_month_index(monthly: pd.DataFrame, report: ValidationReport) -> None:
    """The panel index must be unique, sorted, month-end timestamps.

    Everything downstream slices this index by period (§15) and joins on it. A
    duplicate or out-of-order label would silently reorder or double-count
    observations inside a fit window, which is the kind of defect that produces
    a plausible-looking wrong answer rather than an error.
    """
    index = monthly.index
    duplicates = index[index.duplicated()]
    unsorted = not index.is_monotonic_increasing
    off_month_end = index[index != (index + pd.offsets.MonthEnd(0))]

    problems = []
    if len(duplicates):
        problems.append(f"{len(duplicates)} duplicate label(s), e.g. {duplicates[0].date()}")
    if unsorted:
        problems.append("index is not monotonically increasing")
    if len(off_month_end):
        problems.append(
            f"{len(off_month_end)} label(s) not month-end, e.g. {off_month_end[0].date()}"
        )
        for month in off_month_end:
            report.flags.append(
                {"month": month, "series": "index", "kind": "not_month_end",
                 "detail": "panel labels must be month-end timestamps"}
            )

    report._record(
        "month_index_wellformed",
        not problems,
        "unique, sorted, month-end labels" if not problems else "; ".join(problems),
    )


def _check_anchor_integrity(monthly: pd.DataFrame, report: ValidationReport) -> None:
    """Every anchor must fall inside its own month and move strictly forward (§4.3).

    An anchor that leaked into month M+1 would sample macro levels and an ETF
    price from *after* the month being labelled — look-ahead introduced at the
    alignment step, upstream of every model, where no estimation-side test would
    catch it. `tests/test_data_alignment.py` asserts this on the fixture; this
    gate asserts it on whatever panel is actually built.
    """
    if "anchor_date" not in monthly.columns:
        report._record("anchor_dates_valid", False, "panel has no anchor_date column")
        return

    anchors = pd.DatetimeIndex(monthly["anchor_date"])
    same_month = anchors.to_period("M") == monthly.index.to_period("M")
    not_after = anchors <= monthly.index

    offenders = []
    for position in np.flatnonzero(~(same_month & not_after)):
        month = monthly.index[position]
        offenders.append(f"{month.date()} -> {anchors[position].date()}")
        report.flags.append(
            {"month": month, "series": "anchor_date", "kind": "anchor_out_of_month",
             "detail": f"anchor {anchors[position].date()} is not inside {month.date()}'s month"}
        )

    ordered = bool(pd.Series(anchors).is_monotonic_increasing)
    if not ordered:
        offenders.append("anchors are not strictly increasing")

    report._record(
        "anchor_dates_valid",
        not offenders,
        f"{len(monthly)} anchors inside their own month and ordered"
        if not offenders
        else f"offenders: {offenders[:5]}",
    )


def _check_oil_positive(monthly: pd.DataFrame, report: ValidationReport) -> None:
    """Non-positive month-end oil makes the return meaningless (§4.4).

    WTI printed negative on 2020-04-20. Month-end sampling should avoid it, but
    assert rather than assume: if it ever appears, `oil_ret` is already NaN by
    construction in `features.build_features` and the month is flagged here.
    """
    oil = monthly["oil_usd"]
    breaches = oil.notna() & (oil <= 0)
    for month in monthly.index[breaches]:
        report.flags.append(
            {
                "month": month,
                "series": "oil_usd",
                "kind": "non_positive_oil",
                "detail": f"month-end WTI = {monthly.at[month, 'oil_usd']:.2f}; oil_ret set to NaN",
            }
        )

    report._record(
        "oil_month_end_positive",
        True,  # never fatal: guarded to NaN and flagged, per §4.4
        f"minimum month-end WTI = {oil.min():.2f}; "
        f"{int(breaches.sum())} non-positive month(s) guarded to NaN",
    )
