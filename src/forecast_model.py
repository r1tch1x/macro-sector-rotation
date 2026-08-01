"""The Forecast Model — lagged t -> t+1, momentum included (DESIGN.md §6.2).

    r_relative,i,t+1 = a_i + b_i1*d2Y_t + b_i2*dSlope_t + b_i3*dCredit_t
                       + b_i4*OilRet_t + b_i5*Mom_i,t + e_i,t+1

This is the other half of §6's two-model architecture and it answers a different
question from `sensitivity_model.py`: not "how does a sector move when rates
move" but "does knowing this month's macro move help rank *next* month's
relative performance". §6.2 says outright what to expect — R^2 near zero,
unstable coefficients — and §23 lists that as a fully credible outcome. **This
model drives the backtest and only the backtest.**

Three things here are easy to get wrong, and each has a test:

1. **The training window strictly precedes the predicted month** (§16.1 item 3).
   Standing at month `t`, the most recent training pair available is month
   `t-1`'s features against month `t`'s return — because month `t+1`'s return is
   the thing being predicted and month `t`'s pair needs it. An implementation
   that trains on `(X_t, y_t+1)` looks almost identical and is look-ahead.
2. **Standardization uses the training window's own mu/sigma** (§7.1). The
   prediction point `X_t` is standardized with the *training* moments and is
   never itself part of them.
3. **Ridge selects lambda inside each training window** (§7.2), by generalized
   cross-validation over `np.logspace(-2, 3, 20)`. `sklearn`'s penalty is not
   normalized by sample size, so a fixed lambda would mean different shrinkage
   at 36 months than at 120 and every cross-window comparison would be
   confounded with penalty strength.

**The pooled variant cannot rank on macro** (§6.4, §17.6, v2.7). Four of the
five features are sector-invariant, a pooled model estimates one shared
coefficient each, and a constant added to all nine predictions cannot reorder
them. §6.4's cross-sectional demeaning makes that visible by sending the macro
columns to exactly zero rather than hiding it in a common shift. Implemented as
specified and reported as a finding; `tests/test_forecast_model.py` asserts the
zero rather than leaving it to be noticed.

**Window discipline** (§15). `walk_forward` predicts target months up to the
pre-test boundary and refuses to go further unless a caller explicitly opts in.
Phase 3 does not opt in; Phase 5 does, once, and logs it in `RUN_LOG.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from .config import Config
from .features import MOMENTUM_LOCKED_LOOKBACK, MOMENTUM_LOOKBACKS, momentum_column

# §6.2's macro features. Deliberately a module constant rather than a
# `config.yaml` key: §6.2 is a locked specification (§7.4, CLAUDE.md), and a
# feature set that can be edited in configuration is a feature set that can move
# without a design change. The four are the same four the Sensitivity Model uses
# — `tests/test_forecast_model.py` asserts that identity — and the fifth,
# momentum, is what makes this model the lagged one.
MACRO_FEATURES = ("d_2y_bp", "d_slope_bp", "d_credit_bp", "oil_ret")
MOMENTUM_FEATURE = "momentum"
FORECAST_FEATURES = (*MACRO_FEATURES, MOMENTUM_FEATURE)

# §7.2, verbatim. Not a tunable: the point of in-window `RidgeCV` is that no
# validation data is consumed selecting it and no fixed alpha has to be defended
# across window lengths.
RIDGE_ALPHAS = np.logspace(-2, 3, 20)

# §7.4's grid axes. 4 x 3 = 12 configurations; momentum lookback and portfolio
# breadth are fixed a priori and are not axes here (they are axes only in §12's
# 192-configuration specification-uncertainty space, which is Phase 4).
WINDOW_OPTIONS = (36, 60, 120, "expanding")
MODEL_OPTIONS = ("ols", "ridge", "pooled_ridge")

# §14's baselines share this module's walk-forward machinery — they have to, or
# they would not be comparable to the models they are baselines for — but they
# are **not** candidate specifications. `configuration_grid()` never emits one
# and `ForecastSpec.in_selection_grid` is False for them, so a baseline cannot
# become a thirteenth candidate by accident.
BASELINE_MODELS = ("historical_average",)

# §7.3's locked default, used as the §7.4 tie-break rather than as a default fit.
LOCKED_WINDOW_MONTHS = 60

# The expanding window needs a minimum training length and §7.3 describes only
# the fixed case (v2.7). Set to the shortest fixed window in this same grid, so
# the number was not chosen by looking at what it produced (§2.4). It does not
# bind on the validation period: by 2011-01 even the 120-month configuration has
# a full training sample, so all twelve predict the same 60 months.
EXPANDING_MIN_MONTHS = 36


@dataclass(frozen=True)
class ForecastSpec:
    """One cell of the §7.4 selection grid."""

    window: int | str
    model: str
    momentum_lookback: int = MOMENTUM_LOCKED_LOOKBACK
    features: tuple[str, ...] = FORECAST_FEATURES

    def __post_init__(self) -> None:
        if self.window not in WINDOW_OPTIONS:
            raise ValueError(f"window must be one of {WINDOW_OPTIONS}, got {self.window!r}.")
        if self.model not in MODEL_OPTIONS + BASELINE_MODELS:
            raise ValueError(
                f"model must be one of {MODEL_OPTIONS + BASELINE_MODELS}, got {self.model!r}."
            )
        unknown = [f for f in self.features if f not in FORECAST_FEATURES]
        if unknown:
            raise ValueError(f"Unknown forecast feature(s) {unknown}; §6.2 has {FORECAST_FEATURES}.")
        if not self.features and self.model != "historical_average":
            raise ValueError(
                f"Model {self.model!r} needs at least one feature. An empty feature set is "
                "§14's historical-average baseline, which must say so by name."
            )

    @property
    def expanding(self) -> bool:
        return self.window == "expanding"

    @property
    def min_train(self) -> int:
        """Training pairs required before this configuration will predict."""
        return EXPANDING_MIN_MONTHS if self.expanding else int(self.window)

    @property
    def name(self) -> str:
        """A stable identifier that makes an ablated or non-locked spec visible.

        A configuration that has had a feature removed must never be mistaken for
        the §7.4 grid cell it was derived from, because §11.5 reports the two side
        by side and the difference between them *is* the ablation result.
        """
        base = f"{self.model}_{self.window}"
        if self.momentum_lookback != MOMENTUM_LOCKED_LOOKBACK:
            base += f"_L{self.momentum_lookback}"
        dropped = [f for f in FORECAST_FEATURES if f not in self.features]
        if dropped and self.model != "historical_average":
            base += "_minus_" + "+".join(dropped)
        return base

    @property
    def pooled(self) -> bool:
        return self.model == "pooled_ridge"

    @property
    def in_selection_grid(self) -> bool:
        """Whether this is one of §7.4's twelve, as opposed to a baseline or ablation."""
        return (
            self.model in MODEL_OPTIONS
            and self.features == FORECAST_FEATURES
            and self.momentum_lookback == MOMENTUM_LOCKED_LOOKBACK
        )

    def without(self, feature: str) -> "ForecastSpec":
        """The same specification with one §6.2 feature removed (§11.5)."""
        if feature not in self.features:
            raise KeyError(f"{feature!r} is not in this specification's feature set.")
        return replace(self, features=tuple(f for f in self.features if f != feature))


def configuration_grid() -> list[ForecastSpec]:
    """§7.4's twelve configurations, in a stable order.

    Momentum lookback (3 months) and portfolio breadth (top-2 / bottom-2) are
    fixed a priori on economic grounds and are **not** axes here. Tuning a
    lookback on 60 validation observations is noise-fitting, which is the whole
    reason §7.4 cut the grid from v1's 480 to 12.

    §14's baselines and §11.5's ablations use the same machinery but are **not**
    emitted here and can never be selected on — `tests/test_forecast_model.py`
    asserts both, so a baseline cannot become a thirteenth candidate by accident.
    """
    return [ForecastSpec(window=w, model=m) for w in WINDOW_OPTIONS for m in MODEL_OPTIONS]


def specification_grid() -> list[ForecastSpec]:
    """§12's 48 distinct *fits*: window x model x momentum lookback.

    §12's space is 192 = 4 windows x 3 models x 4 lookbacks x 4 breadths, but
    breadth is applied to a fitted model's predictions rather than changing the
    fit, so only 48 walk-forwards are needed and each is scored at four
    breadths. Same 192 numbers, a quarter of the work.
    """
    return [
        ForecastSpec(window=w, model=m, momentum_lookback=lookback)
        for w in WINDOW_OPTIONS
        for m in MODEL_OPTIONS
        for lookback in MOMENTUM_LOOKBACKS
    ]


@dataclass
class WalkForward:
    """Out-of-sample predictions and the fits that produced them."""

    predictions: pd.DataFrame
    coefficients: pd.DataFrame
    attribution: pd.DataFrame
    spec: ForecastSpec
    sectors: list[str]
    first_target: pd.Timestamp
    last_target: pd.Timestamp
    n_months: int

    def predicted_frame(self) -> pd.DataFrame:
        """Predictions as a month x sector matrix, which is what ranking wants."""
        return self.predictions.pivot(index="month", columns="sector", values="predicted")[
            self.sectors
        ]

    def realized_frame(self) -> pd.DataFrame:
        """Realized relative returns aligned to `predicted_frame`."""
        return self.predictions.pivot(index="month", columns="sector", values="realized")[
            self.sectors
        ]


# --------------------------------------------------------------------------
# Design matrices
# --------------------------------------------------------------------------


def build_design(
    monthly: pd.DataFrame, cfg: Config, lookback: int = MOMENTUM_LOCKED_LOOKBACK
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the panel into `(macro, momentum, targets)`, all indexed by month.

    `macro` has one column per §6.2 macro feature and is **shared across
    sectors** — that sector-invariance is what §17.6 is about. `momentum` and
    `targets` have one column per sector.

    No shifting happens here. The t -> t+1 lag lives in `walk_forward`, where it
    is visible next to the training-window construction it has to agree with; a
    pre-shifted frame is how an off-by-one becomes invisible.
    """
    missing = [f for f in MACRO_FEATURES if f not in monthly.columns]
    if missing:
        raise KeyError(f"Panel is missing §6.2 macro features {missing}.")

    momentum_columns = [momentum_column(s, lookback) for s in cfg.sectors]
    missing = [c for c in momentum_columns if c not in monthly.columns]
    if missing:
        raise KeyError(
            f"Panel is missing momentum columns {missing}. §5 Feature 5 is built in "
            "src/features.py for lookbacks {1, 3, 6, 12}."
        )

    macro = monthly[list(MACRO_FEATURES)].copy()

    momentum = monthly[momentum_columns].copy()
    momentum.columns = list(cfg.sectors)

    targets = monthly[[f"rrel_{s}" for s in cfg.sectors]].copy()
    targets.columns = list(cfg.sectors)

    return macro, momentum, targets


def _assert_contiguous_months(index: pd.DatetimeIndex) -> None:
    """The t -> t+1 lag is positional, so the index must have no calendar holes.

    §4.4 hard-fails on a gap in the price index and §4.4 (v2.5) requires unique,
    sorted month-end labels, so this holds for any panel built through
    `src/pipeline.py`. Re-asserted here because `shift(-1)` on a holed index
    would silently pair month `t` with a target two months later.
    """
    expected = pd.date_range(index.min(), index.max(), freq="ME")
    if len(index) != len(expected) or not (index == expected).all():
        raise ValueError(
            "The monthly index is not a contiguous run of month-end labels, so a "
            "t -> t+1 pairing would silently skip months (§4.4)."
        )


# --------------------------------------------------------------------------
# Walk-forward estimation (§7.1, §7.2, §7.3)
# --------------------------------------------------------------------------


def walk_forward(
    monthly: pd.DataFrame,
    cfg: Config,
    spec: ForecastSpec,
    end: pd.Timestamp | str | None = None,
    allow_test_window: bool = False,
    start: pd.Timestamp | str | None = None,
) -> WalkForward:
    """Refit from scratch every month and predict the next one (§7.3).

    At each month-end `t`:

    1. Assemble the training pairs `(X_s, y_s+1)` for `s` in the trailing window,
       the newest of which is `(X_t-1, y_t)`. Month `t`'s own pair needs `y_t+1`
       and so cannot exist yet — that gap is the whole of §16.1 item 3.
    2. Standardize with the training window's mu/sigma only (§7.1).
    3. Fit — one model per sector, or one pooled model (§6.4).
    4. Predict month `t+1`'s relative return for all nine sectors.
    5. Advance one month and refit from scratch.

    `start` bounds the **target** month from below and exists purely to avoid
    fitting months a caller will not score — §12.1's permutation null re-runs the
    whole grid hundreds of times and only ever reads validation months. It cannot
    change any prediction it does emit, because a training window is defined by
    the month it ends at and not by where the loop began; `tests/
    test_forecast_model.py` asserts the two agree month for month.

    `end` bounds the **target** month. It defaults to the pre-test boundary and
    a later value raises unless `allow_test_window=True`, mirroring
    `stress_scenarios.realized_rotation`: §15 spends the locked window once, in
    Phase 5, and a walk-forward that quietly rolled on through 2016 would spend
    it here instead.
    """
    _, pretest_end = cfg.period_bounds("development_plus_validation")
    end = pd.Timestamp(end) if end is not None else pretest_end
    if end > pretest_end and not allow_test_window:
        raise ValueError(
            f"walk_forward was asked for target months through {end.date()}, past the "
            f"pre-test boundary {pretest_end.date()}. §15 evaluates the locked test "
            "window once, in Phase 5. Pass allow_test_window=True and log the run in "
            "RUN_LOG.md if that is what this is."
        )

    macro, momentum, targets = build_design(monthly, cfg, spec.momentum_lookback)
    _assert_contiguous_months(pd.DatetimeIndex(monthly.index))

    sectors = list(cfg.sectors)
    months = pd.DatetimeIndex(monthly.index)

    # One design matrix per sector, built once. The macro block is shared and the
    # momentum column is not — which is exactly §17.6's premise — but assembling
    # them into a per-sector array up front keeps the fitting code indifferent to
    # which features a specification actually uses. §11.5's ablations and §14's
    # historical-average baseline are then feature-set choices rather than
    # separate code paths.
    designs = {sector: _sector_design(macro, momentum, sector, spec.features) for sector in sectors}
    target_values = targets[sectors].to_numpy(dtype=float)

    # A month is usable as a *conditioning* month when every feature this
    # specification uses is observed for every sector, and as a *target* month
    # when every sector's relative return is observed. Macro-incomplete months
    # (§4.3 step 4) are dropped here rather than filled (§4.4, v2.1). The check
    # is against `spec.features`, not all five: an ablation that drops momentum
    # can legitimately use the early months momentum has not warmed up for.
    conditionable = pd.Series(
        np.all([np.isfinite(designs[s]).all(axis=1) for s in sectors], axis=0)
        if spec.features
        else np.ones(len(months), dtype=bool),
        index=months,
    )
    targetable = targets.notna().all(axis=1)

    prediction_rows: list[dict] = []
    coefficient_rows: list[dict] = []
    attribution_rows: list[dict] = []

    start = pd.Timestamp(start) if start is not None else None

    for position in range(len(months) - 1):
        asof, target_month = months[position], months[position + 1]
        if target_month > end:
            break
        if start is not None and target_month < start:
            continue
        if not conditionable.iat[position] or not targetable.iat[position + 1]:
            continue

        train = _training_positions(position, spec, conditionable, targetable)
        if train is None:
            continue

        fit = _fit(designs, target_values, sectors, train, position, spec)

        for sector in sectors:
            prediction_rows.append(
                {
                    "month": target_month,
                    "asof_month": asof,
                    "sector": sector,
                    "predicted": fit.predicted[sector],
                    "realized": float(targets.at[target_month, sector]),
                    "n_train": len(train),
                    # Both are **target** months: the fit is on returns from
                    # `train_first_target` through `train_last_target`, each
                    # conditioned on the month before it. Naming one endpoint by
                    # its conditioning month and the other by its target month —
                    # which an earlier version did — makes the window look a
                    # month longer than it is to anyone reading the artifact.
                    "train_first_target": months[train[0] + 1],
                    "train_last_target": months[train[-1] + 1],
                    "ridge_alpha": fit.alphas.get(sector, np.nan),
                }
            )
            coefficient_rows.append(
                {
                    "asof_month": asof,
                    "target_month": target_month,
                    "sector": sector,
                    "feature": "intercept",
                    "beta_standardized": fit.intercepts[sector],
                    "beta_raw": np.nan,
                    "feature_mean": np.nan,
                    "feature_sd": np.nan,
                }
            )
            for feature in spec.features:
                beta = fit.betas[sector][feature]
                sigma = fit.sigma[sector][feature]
                coefficient_rows.append(
                    {
                        "asof_month": asof,
                        "target_month": target_month,
                        "sector": sector,
                        "feature": feature,
                        "beta_standardized": beta,
                        # §7.2's note in reverse: a standardized beta divided by
                        # the window's sigma is the response per raw unit (per bp,
                        # per unit of oil return), which is the only comparable
                        # thing across windows of different length.
                        "beta_raw": beta / sigma if sigma > 0 else np.nan,
                        "feature_mean": fit.mu[sector][feature],
                        "feature_sd": sigma,
                    }
                )
                attribution_rows.append(
                    {
                        "month": target_month,
                        "asof_month": asof,
                        "sector": sector,
                        "feature": feature,
                        "z": fit.z[sector][feature],
                        "beta_standardized": beta,
                        "contribution": beta * fit.z[sector][feature],
                    }
                )
            attribution_rows.append(
                {
                    "month": target_month,
                    "asof_month": asof,
                    "sector": sector,
                    "feature": "intercept",
                    "z": 1.0,
                    "beta_standardized": fit.intercepts[sector],
                    "contribution": fit.intercepts[sector],
                }
            )

    predictions = pd.DataFrame(prediction_rows)
    if predictions.empty:
        raise ValueError(
            f"Configuration {spec.name} produced no predictions through {end.date()}. "
            f"It needs {spec.min_train} complete training pairs before its first."
        )

    tag = {
        "configuration": spec.name,
        "model": spec.model,
        "window": str(spec.window),
        "momentum_lookback": spec.momentum_lookback,
        "features": "+".join(spec.features) if spec.features else "none",
    }
    return WalkForward(
        predictions=predictions.assign(**tag),
        coefficients=pd.DataFrame(coefficient_rows).assign(**tag),
        attribution=pd.DataFrame(attribution_rows).assign(**tag),
        spec=spec,
        sectors=sectors,
        first_target=predictions.month.min(),
        last_target=predictions.month.max(),
        n_months=int(predictions.month.nunique()),
    )


@dataclass(frozen=True)
class LiveForecast:
    """One forward prediction, standing at the last month the panel observes.

    `walk_forward` cannot produce this. Its loop runs to `len(months) - 1` and
    requires `targetable[position + 1]`, because every row it emits carries the
    realized return it is scored against. The month after the last observed one
    has no return yet — that is precisely what makes it a forecast — so it needs
    its own entry point rather than a relaxed flag on the scoring path.

    Nothing here can enter a performance number. There is no realized value to
    score against, `predictions` carries no `realized` column, and the §11.3
    metrics are all computed from `walk_forward` output. §15's rule that "2026
    partial-year data appears only on the Current Market page, never in reported
    performance" is enforced by that absence rather than by convention.
    """

    asof_month: pd.Timestamp
    target_month: pd.Timestamp
    predictions: pd.DataFrame
    coefficients: pd.DataFrame
    attribution: pd.DataFrame
    spec: ForecastSpec
    sectors: list[str]
    n_train: int
    train_first_target: pd.Timestamp
    train_last_target: pd.Timestamp


def forecast_next_month(
    monthly: pd.DataFrame,
    cfg: Config,
    spec: ForecastSpec,
    allow_test_window: bool = False,
) -> LiveForecast:
    """Predict the month *after* the panel's last observation (§18.2, Page 1).

    This is the deployed use of §6.2: stand at the latest month-end `t`, fit on
    the trailing window whose newest training pair is `(X_t-1, y_t)`, and push
    `X_t` through it to get `t+1`. Identical arithmetic to one iteration of
    `walk_forward`'s loop — the same `_training_positions`, the same `_fit`, the
    same §7.1 standardization — with the single difference that the target month
    is unobserved.

    The training window reaches back through the locked test window, so
    `allow_test_window` is required for the same reason `walk_forward` requires
    it: §15 asks for disclosure of every read of 2016-2025, and a live forecast
    trained on a 36-month trailing window is one. It is a *training* read, not an
    evaluation — no month is scored and no metric is produced — and Phase 6 logs
    it in `RUN_LOG.md` on that basis.
    """
    _, pretest_end = cfg.period_bounds("development_plus_validation")
    months = pd.DatetimeIndex(monthly.index)
    asof = months[-1]

    if asof > pretest_end and not allow_test_window:
        raise ValueError(
            f"forecast_next_month would train on months through {asof.date()}, past the "
            f"pre-test boundary {pretest_end.date()}. Pass allow_test_window=True and log "
            "the run in RUN_LOG.md if that is what this is (§15)."
        )

    macro, momentum, targets = build_design(monthly, cfg, spec.momentum_lookback)
    _assert_contiguous_months(months)

    sectors = list(cfg.sectors)
    designs = {sector: _sector_design(macro, momentum, sector, spec.features) for sector in sectors}
    target_values = targets[sectors].to_numpy(dtype=float)

    conditionable = pd.Series(
        np.all([np.isfinite(designs[s]).all(axis=1) for s in sectors], axis=0)
        if spec.features
        else np.ones(len(months), dtype=bool),
        index=months,
    )
    targetable = targets.notna().all(axis=1)

    position = len(months) - 1
    if not conditionable.iat[position]:
        raise ValueError(
            f"The last panel month {asof.date()} is not conditionable: one or more of "
            f"{list(spec.features)} is missing for at least one sector. A forecast cannot "
            "be made from an incomplete month (§4.3, §4.4)."
        )

    train = _training_positions(position, spec, conditionable, targetable)
    if train is None:
        raise ValueError(
            f"Configuration {spec.name} has no complete training window at {asof.date()}; "
            f"it needs {spec.min_train} complete pairs."
        )

    fit = _fit(designs, target_values, sectors, train, position, spec)

    # `months` is contiguous and month-end, so the target is one calendar month on.
    target_month = (asof + pd.offsets.MonthBegin(1)) + pd.offsets.MonthEnd(0)

    tag = {
        "configuration": spec.name,
        "model": spec.model,
        "window": str(spec.window),
        "momentum_lookback": spec.momentum_lookback,
        "features": "+".join(spec.features) if spec.features else "none",
    }
    train_first_target, train_last_target = months[train[0] + 1], months[train[-1] + 1]

    predictions = pd.DataFrame(
        [
            {
                "month": target_month,
                "asof_month": asof,
                "sector": sector,
                "predicted": fit.predicted[sector],
                "n_train": len(train),
                "train_first_target": train_first_target,
                "train_last_target": train_last_target,
                "ridge_alpha": fit.alphas.get(sector, np.nan),
            }
            for sector in sectors
        ]
    )

    coefficient_rows: list[dict] = []
    attribution_rows: list[dict] = []
    for sector in sectors:
        coefficient_rows.append(
            {
                "asof_month": asof,
                "target_month": target_month,
                "sector": sector,
                "feature": "intercept",
                "beta_standardized": fit.intercepts[sector],
                "beta_raw": np.nan,
                "feature_mean": np.nan,
                "feature_sd": np.nan,
            }
        )
        attribution_rows.append(
            {
                "month": target_month,
                "asof_month": asof,
                "sector": sector,
                "feature": "intercept",
                "z": 1.0,
                "beta_standardized": fit.intercepts[sector],
                "contribution": fit.intercepts[sector],
            }
        )
        for feature in spec.features:
            beta, sigma = fit.betas[sector][feature], fit.sigma[sector][feature]
            coefficient_rows.append(
                {
                    "asof_month": asof,
                    "target_month": target_month,
                    "sector": sector,
                    "feature": feature,
                    "beta_standardized": beta,
                    "beta_raw": beta / sigma if sigma > 0 else np.nan,
                    "feature_mean": fit.mu[sector][feature],
                    "feature_sd": sigma,
                }
            )
            attribution_rows.append(
                {
                    "month": target_month,
                    "asof_month": asof,
                    "sector": sector,
                    "feature": feature,
                    "z": fit.z[sector][feature],
                    "beta_standardized": beta,
                    "contribution": beta * fit.z[sector][feature],
                }
            )

    return LiveForecast(
        asof_month=asof,
        target_month=target_month,
        predictions=predictions.assign(**tag),
        coefficients=pd.DataFrame(coefficient_rows).assign(**tag),
        attribution=pd.DataFrame(attribution_rows).assign(**tag),
        spec=spec,
        sectors=sectors,
        n_train=len(train),
        train_first_target=train_first_target,
        train_last_target=train_last_target,
    )


def _training_positions(
    position: int, spec: ForecastSpec, conditionable: pd.Series, targetable: pd.Series
) -> list[int] | None:
    """Positions `s` of the training pairs available when standing at `position`.

    A pair at `s` conditions on month `s`'s features and is scored on month
    `s+1`'s return, so `s` must satisfy `s <= position - 1`: the pair at
    `position` itself needs a return from the month being predicted.

    Fixed windows demand their full count of complete pairs and otherwise return
    `None`, matching `historical_analysis.rolling_sensitivity` — a 60-month
    coefficient fitted on 41 months is a different statistic wearing the same
    label. Expanding windows take everything available above
    `EXPANDING_MIN_MONTHS`.
    """
    newest = position - 1
    if newest < 0:
        return None

    oldest = 0 if spec.expanding else max(0, newest - int(spec.window) + 1)
    candidates = [
        s for s in range(oldest, newest + 1) if conditionable.iat[s] and targetable.iat[s + 1]
    ]

    if spec.expanding:
        return candidates if len(candidates) >= EXPANDING_MIN_MONTHS else None
    return candidates if len(candidates) == int(spec.window) else None


@dataclass
class _Fit:
    """One month's fit, keyed by sector. Internal to `walk_forward`."""

    predicted: dict[str, float]
    intercepts: dict[str, float]
    betas: dict[str, dict[str, float]]
    mu: dict[str, dict[str, float]]
    sigma: dict[str, dict[str, float]]
    z: dict[str, dict[str, float]]
    alphas: dict[str, float]


def _standardize(train: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """§7.1: `(x - mu_train) / sigma_train`, applied to the training rows and the point.

    A zero-variance column standardizes to zero rather than to `inf`. It carries
    no information either way, and the alternative is a `NaN` that propagates
    into every coefficient in the fit.
    """
    mu = train.mean(axis=0)
    sigma = train.std(axis=0, ddof=1)
    safe = np.where(sigma > 0, sigma, 1.0)
    return (train - mu) / safe, (point - mu) / safe, mu, sigma


def _sector_design(
    macro: pd.DataFrame, momentum: pd.DataFrame, sector: str, features: tuple[str, ...]
) -> np.ndarray:
    """One sector's `(n_months, len(features))` design matrix, in `features` order.

    The macro columns are the same array for every sector — that sector-invariance
    is §17.6's premise — and only the momentum column differs. Assembling them
    once per sector keeps the fitting code indifferent to which features a given
    specification uses, so §11.5's ablations need no separate path.
    """
    if not features:
        return np.empty((len(macro), 0))
    columns = [
        momentum[sector].to_numpy(dtype=float) if f == MOMENTUM_FEATURE
        else macro[f].to_numpy(dtype=float)
        for f in features
    ]
    return np.column_stack(columns)


def _fit(designs, target_values, sectors, train, position, spec) -> _Fit:
    """Dispatch one month's fit to the estimator `spec.model` names."""
    if spec.model == "historical_average":
        return _fit_historical_average(target_values, sectors, train, spec)
    if spec.pooled:
        return _fit_pooled(designs, target_values, sectors, train, position, spec)
    return _fit_per_sector(designs, target_values, sectors, train, position, spec)


def _fit_historical_average(target_values, sectors, train, spec) -> _Fit:
    """§14's baseline: predict each sector's training-window mean relative return.

    No features, no slopes — the prediction *is* the intercept. It is the honest
    floor for a ranking model: a sector that has outperformed on average over the
    training window is predicted to keep doing so, and any model that cannot beat
    that is contributing nothing. Runs through the same walk-forward loop as the
    models it is a baseline for, so it faces the same windows and the same months.
    """
    rows = [s + 1 for s in train]
    means = target_values[rows].mean(axis=0)

    empty: dict[str, float] = {}
    return _Fit(
        predicted={s: float(means[i]) for i, s in enumerate(sectors)},
        intercepts={s: float(means[i]) for i, s in enumerate(sectors)},
        betas={s: dict(empty) for s in sectors},
        mu={s: dict(empty) for s in sectors},
        sigma={s: dict(empty) for s in sectors},
        z={s: dict(empty) for s in sectors},
        alphas={s: np.nan for s in sectors},
    )


def _fit_per_sector(designs, target_values, sectors, train, position, spec) -> _Fit:
    """§6.2 fitted separately per sector — v1's approach, one coefficient set each.

    Nine regressions of `spec.features` on one target. This is the arm of §6.4's
    comparison that *can* differentiate sectors on macro, because each sector
    gets its own coefficient vector: the same Δ2Y move implies a different
    response for XLU than for XLK.
    """
    rows = [s + 1 for s in train]
    predicted, intercepts, betas, mus, sigmas, zs, alphas = {}, {}, {}, {}, {}, {}, {}

    for index, sector in enumerate(sectors):
        design = designs[sector]
        x_train, x_point = design[train], design[position]
        y_train = target_values[rows, index]

        z_train, z_point, mu, sigma = _standardize(x_train, x_point)

        if spec.model == "ridge":
            model = RidgeCV(alphas=RIDGE_ALPHAS).fit(z_train, y_train)
            intercept, coefficients = float(model.intercept_), np.asarray(model.coef_, dtype=float)
            alphas[sector] = float(model.alpha_)
        else:
            stacked = np.column_stack([np.ones(len(z_train)), z_train])
            solution, *_ = np.linalg.lstsq(stacked, y_train, rcond=None)
            intercept, coefficients = float(solution[0]), solution[1:]
            alphas[sector] = np.nan

        predicted[sector] = float(intercept + coefficients @ z_point)
        intercepts[sector] = intercept
        betas[sector] = dict(zip(spec.features, map(float, coefficients)))
        mus[sector] = dict(zip(spec.features, map(float, mu)))
        sigmas[sector] = dict(zip(spec.features, map(float, sigma)))
        zs[sector] = dict(zip(spec.features, map(float, z_point)))

    return _Fit(predicted, intercepts, betas, mus, sigmas, zs, alphas)


def _fit_pooled(designs, target_values, sectors, train, position, spec) -> _Fit:
    """§6.4's pooled panel: shared coefficients with sector fixed effects.

    Stack every sector-month in the training window, standardize with the pooled
    window's mu/sigma (§7.1), cross-sectionally demean features and target within
    each month (§6.4), then absorb the sector fixed effects by within-sector
    demeaning so the ridge penalty shrinks slopes and not sector identity.

    **The four macro columns are exactly zero after the cross-sectional
    demeaning**, because they take one value per month shared by all nine
    sectors. That is not a defect of this implementation — a shared coefficient
    on a sector-invariant feature adds the same number to all nine predictions
    and cannot reorder them, demeaned or not. The demeaning makes it legible.
    See §17.6; `tests/test_forecast_model.py` asserts the zero.

    Predictions are therefore cross-sectional **deviations** rather than levels:
    the month's cross-sectional mean target is removed in fitting and nothing
    forecasts it back. Rankings are unaffected — a per-month constant cannot
    reorder a month — but squared error is not comparable against the per-sector
    models (v2.7).
    """
    n_sectors, n_train = len(sectors), len(train)
    n_features = len(spec.features)

    # Stack as (month, sector) rows, month-major — sector varies fastest, so
    # `reshape(n_train, n_sectors, -1)` recovers the monthly cross-sections that
    # §6.4's demeaning operates on.
    stacked = np.empty((n_train * n_sectors, n_features))
    point = np.empty((n_sectors, n_features))
    for index, sector in enumerate(sectors):
        stacked[index::n_sectors] = designs[sector][train]
        point[index] = designs[sector][position]

    y = target_values[[s + 1 for s in train]].ravel()

    # (1) §7.1 standardization, on the raw pooled window. Must precede the
    # demeaning: afterwards the macro columns have zero variance.
    z_stacked, z_point, mu, sigma = _standardize(stacked, point)

    # (2) §6.4 cross-sectional demeaning, within each month.
    z_stacked = _demean_within_month(z_stacked, n_train, n_sectors)
    y = _demean_within_month(y.reshape(-1, 1), n_train, n_sectors).ravel()
    z_point = z_point - z_point.mean(axis=0)

    # (3) Sector fixed effects, absorbed by the within transformation so they are
    # estimated exactly rather than shrunk toward zero by the ridge penalty.
    sector_index = np.tile(np.arange(n_sectors), n_train)
    x_sector_mean = np.stack([z_stacked[sector_index == i].mean(axis=0) for i in range(n_sectors)])
    y_sector_mean = np.array([y[sector_index == i].mean() for i in range(n_sectors)])

    z_within = z_stacked - x_sector_mean[sector_index]
    y_within = y - y_sector_mean[sector_index]

    model = RidgeCV(alphas=RIDGE_ALPHAS, fit_intercept=False).fit(z_within, y_within)
    coefficients = np.asarray(model.coef_, dtype=float)

    fixed_effects = y_sector_mean - x_sector_mean @ coefficients
    scores = fixed_effects + z_point @ coefficients

    shared = dict(zip(spec.features, map(float, coefficients)))
    return _Fit(
        predicted={s: float(scores[i]) for i, s in enumerate(sectors)},
        intercepts={s: float(fixed_effects[i]) for i, s in enumerate(sectors)},
        betas={s: dict(shared) for s in sectors},
        mu={s: dict(zip(spec.features, map(float, mu))) for s in sectors},
        sigma={s: dict(zip(spec.features, map(float, sigma))) for s in sectors},
        z={s: dict(zip(spec.features, map(float, z_point[i]))) for i, s in enumerate(sectors)},
        alphas={s: float(model.alpha_) for s in sectors},
    )


def _demean_within_month(values: np.ndarray, n_months: int, n_sectors: int) -> np.ndarray:
    """Subtract each month's cross-sectional mean from a month-major stacked array."""
    blocks = values.reshape(n_months, n_sectors, -1)
    return (blocks - blocks.mean(axis=1, keepdims=True)).reshape(values.shape)


def attribution_reconciles(walk: WalkForward, tolerance: float = 1e-9) -> bool:
    """Whether §18.3's identity `y_hat = alpha + sum_j beta_j * Z_j` holds everywhere.

    The contribution chart is the interpretability centrepiece of §18.3, so it
    has to be the *same* arithmetic that produced the number it explains. If
    these ever disagree, the chart is a decoration.
    """
    totals = walk.attribution.groupby(["month", "sector"]).contribution.sum()
    predicted = walk.predictions.set_index(["month", "sector"]).predicted
    return bool(np.allclose(totals, predicted.reindex(totals.index), atol=tolerance))
