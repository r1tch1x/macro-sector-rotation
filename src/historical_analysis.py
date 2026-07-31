"""Phase 2 descriptive history: correlations and rolling sensitivities (§21).

Two deliverables, both descriptive and neither predictive:

**Correlations** establish what the feature block actually is before any
coefficient is interpreted. The one that matters most is `d_credit_bp` against
`d_10y_bp`: §4.2 rejected `BAA10Y` because it contains a Treasury yield, and
that rejection was justified by a measured correlation. A number quoted in the
design document should be reproducible from the pipeline that ships with it, so
it is computed here rather than remembered.

**Rolling sensitivities** exist because a single whole-period coefficient can
carry the wrong sign for an entire era. §17.3 is the project's own evidence:
XLK's Δ2Y coefficient is +2.11% per 50bp over 1999–2010 and −1.22% over
2016–2025. A rolling estimate shows that directly instead of averaging it away.

**Window discipline** (§15). Both run on the pre-test window, 1999–2015. The
locked test period is evaluated once, in Phase 5, and §15's own fit table
assigns the full-sample descriptive refit to Phase 6 — so extending either of
these through 2025 now would spend a look that cannot be un-spent, on a chart.
The GICS breaks of §17.1 fall in 2016 and 2018, which is *after* everything
Phase 2 may estimate on: the break-flagging logic is therefore built and tested
now against synthetic windows that do span them, and the flags go live the
moment a later phase passes a window that reaches 2016.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import Config
from .metrics import bootstrap_ci, correlation_flat, ols_coefficients_multi
from .sensitivity_model import reject_momentum_features

# §17.1 — sector redefinitions that change what the ticker measures. Both fall
# inside the locked test window, so a rolling window that spans one is fitting a
# coefficient across two different underlying baskets. Required to be annotated
# on every rolling-coefficient chart (§17.1); exported so the annotation is
# driven by data rather than retyped into a plotting call.
GICS_BREAKS = [
    {
        "ticker": "XLF",
        "date": pd.Timestamp("2016-09-30"),
        "change": "Real estate carved out of XLF into the new XLRE",
        "consequence": "Pre-2016 XLF contains REITs, which are far more rate-sensitive",
    },
    {
        "ticker": "XLK",
        "date": pd.Timestamp("2018-09-30"),
        "change": "Alphabet, Meta and the media names left XLK for the new XLC",
        "consequence": "Post-2018 XLK is materially more concentrated in software and semis",
    },
]

# §7.3's locked estimation window, reused here. Not a tuned choice and not
# tunable: the rolling sensitivity chart is a diagnostic about the model the
# project actually estimates, so it uses that model's own window length.
ROLLING_WINDOW_MONTHS = 60


def gics_breaks_frame() -> pd.DataFrame:
    """`GICS_BREAKS` as a table, for `outputs/` and for chart annotation."""
    return pd.DataFrame(GICS_BREAKS)


# --------------------------------------------------------------------------
# Correlations
# --------------------------------------------------------------------------


def correlation_analysis(
    monthly: pd.DataFrame,
    cfg: Config,
    period_name: str | None = None,
    n_boot: int | None = None,
) -> pd.DataFrame:
    """Pairwise correlations across features, sectors, and the benchmark.

    Returns one long-format row per ordered pair, tagged by `block`:

    - `feature_feature` — collinearity among the §5 features, plus the derived
      `d_10y_bp = d_2y_bp + d_slope_bp`. §5 uses the (Δ2Y, ΔSlope) basis because
      `10Y = 2Y + Slope` exactly, so Δ10Y is not a feature; it appears here only
      as the diagnostic §4.2 quotes.
    - `feature_sector` — each feature against each sector's relative return and
      the benchmark's absolute return. The contemporaneous relationship the
      §6.1 regression later estimates *conditionally*, shown here unconditionally.
    - `sector_sector` — how much the nine relative returns move together, which
      bounds how much cross-sectional separation any ranking model can achieve.

    Every correlation carries a stationary-bootstrap interval (§11.2). All of
    them come from **one** bootstrap over jointly resampled rows, so the panel is
    internally consistent rather than a collection of independently resampled
    numbers.
    """
    period_name = period_name or cfg.scenario_lab_period
    start, end = cfg.period_bounds(period_name)

    features = list(cfg.sensitivity_features)
    reject_momentum_features(features)

    frame = monthly.loc[start:end].copy()
    # Δ10Y is a derived diagnostic, never a feature — see the docstring.
    frame["d_10y_bp"] = frame["d_2y_bp"] + frame["d_slope_bp"]

    feature_columns = [*features, "d_10y_bp"]
    sector_columns = [f"rrel_{s}" for s in cfg.sectors]
    benchmark_column = f"r_{cfg.benchmark}"

    columns = feature_columns + sector_columns + [benchmark_column]
    window = frame[columns].dropna()
    if len(window) < 3:
        raise ValueError(
            f"Period {period_name!r} has {len(window)} complete rows; "
            "a correlation panel needs at least 3."
        )

    ci = bootstrap_ci(
        window,
        correlation_flat,
        n_boot=n_boot if n_boot is not None else int(cfg.bootstrap["n_boot"]),
        block_len=int(cfg.bootstrap["block_len"]),
        alpha=float(cfg.bootstrap["alpha"]),
        seed=int(cfg.bootstrap["seed"]),
    )

    size = len(columns)
    point = np.asarray(ci.point).reshape(size, size)
    lower = np.asarray(ci.lower).reshape(size, size)
    upper = np.asarray(ci.upper).reshape(size, size)
    position = {name: i for i, name in enumerate(columns)}

    def block_rows(block: str, left: list[str], right: list[str], symmetric: bool) -> list[dict]:
        rows = []
        for a in left:
            for b in right:
                # A symmetric block would otherwise report each pair twice and
                # each variable against itself.
                if symmetric and left.index(a) >= right.index(b):
                    continue
                i, j = position[a], position[b]
                rows.append(
                    {
                        "block": block,
                        "left": a,
                        "right": b,
                        "correlation": float(point[i, j]),
                        "ci_lower": float(lower[i, j]),
                        "ci_upper": float(upper[i, j]),
                    }
                )
        return rows

    rows = block_rows("feature_feature", feature_columns, feature_columns, symmetric=True)
    rows += block_rows("feature_sector", feature_columns, sector_columns + [benchmark_column], symmetric=False)
    rows += block_rows("sector_sector", sector_columns, sector_columns, symmetric=True)

    return pd.DataFrame(rows).assign(
        fit_period=period_name,
        n_obs=len(window),
        period_start=window.index.min(),
        period_end=window.index.max(),
    )


# --------------------------------------------------------------------------
# Rolling contemporaneous coefficients
# --------------------------------------------------------------------------


@dataclass
class RollingSensitivity:
    """Rolling §6.1 coefficients plus the windows they were estimated on."""

    coefficients: pd.DataFrame
    windows: pd.DataFrame
    features: list[str]
    window_months: int
    period_name: str

    def series(self, sector: str, feature: str) -> pd.DataFrame:
        """One sector/feature coefficient path, indexed by window end month."""
        rows = self.coefficients
        selected = rows[(rows.sector == sector) & (rows.feature == feature)]
        return selected.set_index("window_end").sort_index()


def rolling_sensitivity(
    monthly: pd.DataFrame,
    cfg: Config,
    period_name: str | None = None,
    window_months: int = ROLLING_WINDOW_MONTHS,
    n_boot: int | None = None,
) -> RollingSensitivity:
    """Refit §6.1 on every trailing `window_months` window inside a period.

    Each window is a self-contained fit: it reads its own months and nothing
    else, so a window ending in month `t` is exactly what an analyst standing at
    `t` could have estimated. Windows are labelled by their **end** month, which
    is what the chart's x-axis means.

    HC3 standard errors come from `statsmodels` per sector, matching §6.1's
    primary error choice. The interval columns are stationary-bootstrap (§11.2)
    and come from a single joint resample per window across all nine sectors, so
    a window's coefficients are drawn from one set of resampled months rather
    than nine unrelated ones.

    A window whose months are not fully observed is skipped and recorded in
    `windows` with `fitted=False`, never fitted on a shortened sample — a
    60-month coefficient estimated on 41 months is a different statistic wearing
    the same label.
    """
    period_name = period_name or cfg.scenario_lab_period
    start, end = cfg.period_bounds(period_name)

    features = list(cfg.sensitivity_features)
    reject_momentum_features(features)

    sectors = list(cfg.sectors)
    targets = [f"rrel_{s}" for s in sectors]
    window_frame = monthly.loc[start:end, targets + features]

    if window_months < len(features) + 2:
        raise ValueError(
            f"window_months={window_months} is too short to fit {len(features)} "
            "features plus an intercept with any residual degrees of freedom."
        )

    n_boot = n_boot if n_boot is not None else int(cfg.bootstrap["n_boot"])
    stat_fn = ols_coefficients_multi(len(sectors))

    months = window_frame.index
    coefficient_rows: list[dict] = []
    window_rows: list[dict] = []

    for position in range(window_months - 1, len(months)):
        slice_ = window_frame.iloc[position - window_months + 1 : position + 1]
        window_start, window_end = slice_.index[0], slice_.index[-1]

        complete = slice_.dropna()
        record = {
            "window_start": window_start,
            "window_end": window_end,
            "n_months": len(slice_),
            "n_complete": len(complete),
            "fitted": len(complete) == window_months,
        }
        window_rows.append(record)
        if not record["fitted"]:
            continue

        x = sm.add_constant(complete[features], has_constant="add")
        ci = bootstrap_ci(
            complete[targets + features],
            stat_fn,
            n_boot=n_boot,
            block_len=int(cfg.bootstrap["block_len"]),
            alpha=float(cfg.bootstrap["alpha"]),
            seed=int(cfg.bootstrap["seed"]),
        )
        # Target-major, each target contributing [intercept, *features].
        lower = np.asarray(ci.lower).reshape(len(sectors), len(features) + 1)
        upper = np.asarray(ci.upper).reshape(len(sectors), len(features) + 1)

        for s_index, sector in enumerate(sectors):
            fit = sm.OLS(complete[f"rrel_{sector}"], x).fit(cov_type="HC3")
            spanned = spanned_gics_break(sector, window_start, window_end)

            for f_index, feature in enumerate(features, start=1):
                coefficient_rows.append(
                    {
                        "window_start": window_start,
                        "window_end": window_end,
                        "sector": sector,
                        "feature": feature,
                        "beta_relative": float(fit.params[feature]),
                        "se_hc3": float(fit.bse[feature]),
                        "t_hc3": float(fit.tvalues[feature]),
                        "ci_lower": float(lower[s_index, f_index]),
                        "ci_upper": float(upper[s_index, f_index]),
                        "r2": float(fit.rsquared),
                        "n_obs": int(fit.nobs),
                        "spans_gics_break": spanned is not None,
                        "gics_break_date": spanned,
                    }
                )

    return RollingSensitivity(
        coefficients=pd.DataFrame(coefficient_rows),
        windows=pd.DataFrame(window_rows),
        features=features,
        window_months=window_months,
        period_name=period_name,
    )


def spanned_gics_break(ticker: str, window_start: pd.Timestamp, window_end: pd.Timestamp):
    """The §17.1 break date this window straddles for `ticker`, or `None`.

    A window that contains a break is fitting one coefficient across two
    different underlying baskets. §17.1 notes 60-month windows absorb a break
    only slowly — a September 2016 break contaminates every window through 2021
    — so the flag is per window rather than a single vertical line, and travels
    with the coefficient instead of being reconstructed at plot time.
    """
    for break_ in GICS_BREAKS:
        if break_["ticker"] == ticker and window_start <= break_["date"] <= window_end:
            return break_["date"]
    return None
