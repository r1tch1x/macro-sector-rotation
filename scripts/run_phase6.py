"""Phase 6 — precompute the artifacts the application serves (DESIGN.md §18.1, §21).

§18.1's rule is that the model runs independently of the interface: everything is
precomputed here and Streamlit only loads. This script produces the two things
the six pages need that Phases 0-5 did not leave behind, and nothing else.

    phase6/current_market.csv            §18.2 Page 1: latest macro, with
                                         expanding-window percentile context
    phase6/current_momentum.csv          §18.2 Page 1: sector momentum at asof
    phase6/current_predictions.csv       §18.2 Page 1: the live forward ranking
    phase6/current_attribution.csv       §18.3, Forecast Model, the live month
    phase6/sensitivity_full_sample.csv   §21 Phase 6 descriptive refit
    phase6/sensitivity_full_sample_fit.csv
    phase6/rolling_sensitivity_full.csv  §17.1's GICS annotations, now firing
    phase6/rolling_sensitivity_full_windows.csv
    phase6/phase6_provenance.json

**Two disclosures, both required.**

*This script reads the locked test window.* The live forecast's 36-month training
window reaches back to 2023, and the full-sample refits span 1999-2025 by
definition. §15 requires a `RUN_LOG.md` entry for every such read, and there is
one. What it is **not** is a second evaluation: no month is scored, no return
series is produced, no metric enters any performance claim. The live forecast's
target month has no realized return to score against — `LiveForecast` carries no
`realized` column — and the full-sample fits are Sensitivity Model regressions,
which produce no strategy return at all.

*The full-sample fits are descriptive.* §15's table and §21 both say so, and
every row of both artifacts carries `fit_period = full_sample` and
`purpose = descriptive_phase6`. They exist to make §17.1 visible: every Phase 2
rolling window ends before September 2016, so no `spans_gics_break` flag can fire
there, and the chart that warns about the breaks cannot show them. Here it can.
**The Scenario Lab does not read these files** — it reads Phase 2's
`scenario_lab_coefficients.csv`, fit on 1999-2015, and `src/scenario_lab.py`
refuses any artifact not tagged `purpose = scenario_lab`.

Nothing here re-runs Phase 5. `outputs/test_window/` is not written to.

Run:

    python scripts/run_phase6.py        # ~3 min
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config, load_config
from src.event_study import MIN_HISTORY_MONTHS, expanding_percentile_rank
from src.features import momentum_column
from src.forecast_model import MACRO_FEATURES, ForecastSpec, forecast_next_month
from src.historical_analysis import ROLLING_WINDOW_MONTHS, gics_breaks_frame, rolling_sensitivity
from src.pipeline import build_validated_panel, manifest_status
from src.portfolio import LOCKED_BREADTH, weights_from_ranks
from src.ranking import rank_predictions
from src.scenario_lab import load_scenario_coefficients
from src.sensitivity_model import fit_sensitivity

# The §7.4 winner, carried from Phase 3 and evaluated once in Phase 5. Restated
# here rather than re-selected: Phase 6 serves results, it does not choose.
LOCKED_SPEC = ForecastSpec(window=36, model="ridge")

# How many months of macro history Page 1 shows behind the latest observation.
# A display choice with no estimation consequence.
CURRENT_MARKET_MONTHS = 24


def build_current_market(monthly: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Latest macro levels and changes, with expanding-percentile context (§18.2).

    The percentile answers the question a reader actually has looking at "Δ2Y =
    +18bp" — is that a lot? It is computed with §13.1's expanding window on the
    full panel history, so a month is ranked against what was observable up to
    and including it and never against the future. That matters less here than in
    the event study, since the latest month has all of history behind it either
    way, but using two different percentile definitions in one project is how the
    careless one ends up in the careful one's place.
    """
    features = list(cfg.sensitivity_features)
    levels = ["lvl_DGS2", "lvl_DGS10", "lvl_DBAA", "lvl_DAAA", "lvl_DCOILWTICO", "lvl_DGS3MO"]
    derived = ["slope_pct", "credit_pct", "oil_usd", "rf_3m_pct"]

    percentiles = pd.DataFrame(
        {f"pctile_{f}": expanding_percentile_rank(monthly[f], MIN_HISTORY_MONTHS) for f in features},
        index=monthly.index,
    )

    columns = [c for c in levels + derived + features if c in monthly.columns]
    frame = monthly[columns].join(percentiles).tail(CURRENT_MARKET_MONTHS).copy()
    frame.index.name = "month"
    return frame.reset_index()


def build_current_momentum(monthly: pd.DataFrame, cfg: Config, asof: pd.Timestamp) -> pd.DataFrame:
    """Every §5 momentum lookback for every sector at the latest month.

    All four lookbacks, not just the locked 3-month one. The locked value is what
    the model reads; the others are context, and a reader comparing 1m against
    12m learns something about whether the signal is a fresh reversal or a
    standing trend. Tagged so the model's own input is unambiguous.
    """
    rows = []
    for sector in cfg.sectors:
        for lookback in (1, 3, 6, 12):
            column = momentum_column(sector, lookback)
            if column not in monthly.columns:
                continue
            rows.append(
                {
                    "sector": sector,
                    "lookback_months": lookback,
                    "momentum_relative": float(monthly.at[asof, column]),
                    "is_model_input": lookback == LOCKED_SPEC.momentum_lookback,
                    "asof_month": asof,
                }
            )
    return pd.DataFrame(rows)


def build_current_predictions(live, cfg: Config) -> pd.DataFrame:
    """The live forward ranking and the §8 weights it implies.

    §8's locked portfolio: +25% each on ranks 1-2, −25% each on ranks 8-9, zero
    in between. Weights are computed by the same `weights_from_ranks` the
    backtest uses, so the page cannot show a position the engine would not take.

    No realized column, by construction. This month has not happened.
    """
    predicted = live.predictions.pivot(index="month", columns="sector", values="predicted")[
        live.sectors
    ]
    ranks = rank_predictions(predicted)
    weights = weights_from_ranks(ranks, LOCKED_BREADTH)

    frame = live.predictions.copy()
    frame["predicted_rank"] = frame.apply(
        lambda r: float(ranks.at[r.month, r.sector]), axis=1
    )
    frame["weight"] = frame.apply(lambda r: float(weights.at[r.month, r.sector]), axis=1)
    frame["position"] = np.select(
        [frame.weight > 0, frame.weight < 0], ["long", "short"], default="flat"
    )
    return frame.sort_values("predicted_rank")


def main() -> int:
    cfg = load_config()
    out = cfg.outputs_dir / "phase6"
    out.mkdir(parents=True, exist_ok=True)

    built = build_validated_panel(cfg)
    monthly = built.monthly
    print(f"Snapshots: {built.sources['prices']}, {built.sources['macro']} (SHA256 verified)")
    print(
        f"Panel: {len(monthly)} months "
        f"{monthly.index.min().date()} to {monthly.index.max().date()}"
    )

    integrity = manifest_status(cfg)
    print("\n--- Snapshot manifest (§4.1) ---")
    print(integrity[["filename", "kind", "present", "matches"]].to_string(index=False))

    # ---- Page 1: the current market view -----------------------------------
    asof = monthly.index[-1]
    print(f"\n--- Current market view (§18.2 Page 1), asof {asof.date()} ---")

    current_market = build_current_market(monthly, cfg)
    current_momentum = build_current_momentum(monthly, cfg, asof)

    live = forecast_next_month(monthly, cfg, LOCKED_SPEC, allow_test_window=True)
    predictions = build_current_predictions(live, cfg)

    print(
        f"Locked configuration {LOCKED_SPEC.name}: trained on {live.n_train} pairs, "
        f"targets {live.train_first_target.date()} to {live.train_last_target.date()}; "
        f"predicting {live.target_month.date()}."
    )
    print(
        predictions[["sector", "predicted", "predicted_rank", "position"]]
        .to_string(index=False, float_format=lambda v: f"{v:+.5f}")
    )
    print(
        "\nThis is a forecast, not a result. The target month has no realized return "
        "and nothing here enters a performance number (§15)."
    )

    # ---- §21's optional Phase 6 descriptive refit ---------------------------
    print("\n--- Full-sample descriptive refit (§21 Phase 6, §15's last table row) ---")
    full = fit_sensitivity(monthly, cfg, period_name="full_sample")
    print(
        f"n={full.n_obs} months, {full.period_start.date()} to {full.period_end.date()}. "
        "DESCRIPTIVE ONLY — not out-of-sample, produces no strategy return."
    )

    scenario_stored = load_scenario_coefficients(cfg.outputs_dir)
    comparison = _compare_to_scenario_lab(full, scenario_stored, cfg)
    print(
        f"\nSign disagreements against the 1999-2015 Scenario Lab fit: "
        f"{int((~comparison.same_sign).sum())} of {len(comparison)} sector × feature cells."
    )
    flipped = comparison[~comparison.same_sign]
    if not flipped.empty:
        print(
            flipped[["sector", "feature", "beta_scenario_lab", "beta_full_sample"]]
            .to_string(index=False, float_format=lambda v: f"{v:+.6f}")
        )

    # ---- §17.1's annotations, on windows that can actually straddle a break --
    print(f"\n--- Rolling sensitivity through {full.period_end.date()} (§17.1, §17.3) ---")
    rolling = rolling_sensitivity(monthly, cfg, period_name="full_sample")
    breaks = gics_breaks_frame()
    spanned = int(rolling.coefficients.spans_gics_break.sum()) if len(rolling.coefficients) else 0
    print(
        f"{ROLLING_WINDOW_MONTHS}-month windows: {int(rolling.windows.fitted.sum())} fitted. "
        f"Coefficient rows whose window straddles a GICS break: {spanned} "
        "(zero in Phase 2 by calendar; non-zero here, which is the point)."
    )
    print(
        f"Breaks (§17.1): "
        f"{', '.join(f'{b.ticker} {b.date.date()}' for b in breaks.itertuples())}"
    )

    # ---- Write ---------------------------------------------------------------
    tag = {"fit_period": "full_sample", "purpose": "descriptive_phase6", "phase": 6}

    current_market.to_csv(out / "current_market.csv", index=False)
    current_momentum.to_csv(out / "current_momentum.csv", index=False)
    predictions.to_csv(out / "current_predictions.csv", index=False)
    live.attribution.to_csv(out / "current_attribution.csv", index=False)

    full.coefficients.assign(**tag).to_csv(out / "sensitivity_full_sample.csv", index=False)
    full.fits.assign(**tag).to_csv(out / "sensitivity_full_sample_fit.csv", index=False)
    comparison.assign(**tag).to_csv(out / "sensitivity_full_sample_comparison.csv", index=False)
    rolling.coefficients.assign(**tag).to_csv(out / "rolling_sensitivity_full.csv", index=False)
    rolling.windows.assign(**tag).to_csv(out / "rolling_sensitivity_full_windows.csv", index=False)

    provenance = {
        "phase": 6,
        "design_version": "v2.10",
        "panel": built.provenance(),
        "snapshot_date_pinned": cfg.snapshot_date,
        "current_market": {
            "asof_month": str(asof.date()),
            "target_month": str(live.target_month.date()),
            "configuration": LOCKED_SPEC.name,
            "n_train_pairs": int(live.n_train),
            "train_first_target": str(live.train_first_target.date()),
            "train_last_target": str(live.train_last_target.date()),
            "realized_available": False,
            "note": (
                "A forward prediction for an unobserved month. No realized return exists, "
                "nothing is scored, and §15 confines this data to the Current Market page."
            ),
        },
        "full_sample_refit": {
            "fit_period": "full_sample",
            "period_start": str(full.period_start.date()),
            "period_end": str(full.period_end.date()),
            "n_obs": int(full.n_obs),
            "status": "DESCRIPTIVE — §21 Phase 6, §15's last table row",
            "sign_disagreements_vs_scenario_lab": int((~comparison.same_sign).sum()),
            "note": (
                "Never presented as out-of-sample. The Scenario Lab continues to serve "
                "Phase 2's 1999-2015 coefficients; src/scenario_lab.py refuses any artifact "
                "not tagged purpose = scenario_lab."
            ),
        },
        "rolling_full_sample": {
            "window_months": int(ROLLING_WINDOW_MONTHS),
            "windows_fitted": int(rolling.windows.fitted.sum()),
            "coefficient_rows_spanning_gics_break": spanned,
            "note": (
                "§17.1's annotation fires here for the first time. Every Phase 2 window ends "
                "before 2016-09, so its spans_gics_break column is False by calendar."
            ),
        },
        "touches_locked_test_window": {
            "any": True,
            "evaluation": False,
            "note": (
                "Training reads only: the live forecast's trailing window and the full-sample "
                "descriptive refits span 2016-2025. No month is scored, no return series is "
                "produced, no metric enters a performance claim. Phase 5's single evaluation "
                "stands unchanged and outputs/test_window/ is not written to. Disclosed in "
                "RUN_LOG.md per §15."
            ),
        },
    }
    (out / "phase6_provenance.json").write_text(json.dumps(provenance, indent=2, default=str))

    print(f"\nWrote {len(list(out.glob('*')))} artifacts to {out}.")
    return 0


def _compare_to_scenario_lab(full, stored, cfg) -> pd.DataFrame:
    """Full-sample betas beside the 1999-2015 ones the Scenario Lab serves.

    §17.3's claim — that a single-number sensitivity is an average over regimes
    that disagree, and can carry the wrong sign for a given era — is asserted in
    the design from XLK's Δ2Y coefficient. This table is the whole feature set's
    version of it, and it is the reason the application shows the fit window next
    to every coefficient rather than treating one as *the* sensitivity.
    """
    stored_betas = stored.coefficients.set_index(["sector", "feature"])["beta_relative"]
    rows = []
    for sector in cfg.sectors:
        for feature in cfg.sensitivity_features:
            scenario_beta = float(stored_betas.loc[(sector, feature)])
            full_beta = full.beta(sector, feature)
            rows.append(
                {
                    "sector": sector,
                    "feature": feature,
                    "beta_scenario_lab": scenario_beta,
                    "beta_full_sample": full_beta,
                    "same_sign": bool(np.sign(scenario_beta) == np.sign(full_beta)),
                    "scenario_lab_period": stored.fit_period,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit(main())
