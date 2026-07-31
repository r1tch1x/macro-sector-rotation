"""Phase 2 — historical analysis and the Scenario Lab coefficients (DESIGN.md §21).

Produces, all on the pre-test window 1999-2015 (§15):

    scenario_lab_coefficients.csv   the §6.1 fit the Scenario Lab serves (v2.2)
    scenario_lab_fit_summary.csv    per-sector alpha, R^2, residual vol
    correlations.csv                §21 correlation analysis, with intervals
    rolling_sensitivity.csv         §17.3 rolling 60-month coefficients
    rolling_sensitivity_windows.csv which windows were fitted, and which skipped
    gics_breaks.csv                 §17.1 annotation dates for rolling charts
    event_studies.csv               §13.1, expanding-window percentiles
    event_labels.csv                which months were flagged, and why
    stress_scenario_moves.csv       §13.2 factor moves, all five episodes
    stress_scenario_rotation.csv    predicted vs realized, per sector
    stress_scenario_comparison.csv  rank agreement, per episode
    phase2_provenance.json

Run:

    python scripts/run_phase2.py

Nothing here estimates on 2016-2025. The realized side of the four post-2015
stress episodes is deliberately withheld until Phase 5 — see
`src/stress_scenarios.py` for why.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.event_study import MIN_HISTORY_MONTHS, event_labels, event_study
from src.historical_analysis import (
    ROLLING_WINDOW_MONTHS,
    correlation_analysis,
    gics_breaks_frame,
    rolling_sensitivity,
)
from src.pipeline import build_validated_panel, manifest_status
from src.sensitivity_model import fit_sensitivity
from src.stress_scenarios import (
    predicted_rotation,
    realized_rotation,
    scenario_comparison,
    scenario_factor_moves,
)


def main() -> int:
    cfg = load_config()
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    built = build_validated_panel(cfg)
    monthly = built.monthly
    print(f"Snapshots: {built.sources['prices']}, {built.sources['macro']} (SHA256 verified)")
    print(f"Panel: {len(monthly)} months {monthly.index.min().date()} to {monthly.index.max().date()}")

    integrity = manifest_status(cfg)
    print("\n--- Snapshot manifest (§4.1) ---")
    print(integrity[["filename", "kind", "present", "matches"]].to_string(index=False))

    period = cfg.scenario_lab_period
    start, end = cfg.period_bounds(period)
    print(f"\nAll Phase 2 estimation runs on {period} ({start.date()} to {end.date()}).")

    # ---- The coefficients the Scenario Lab serves (§15 v2.2) ----------------
    print("\n--- Scenario Lab sensitivity fit (§6.1, §15 v2.2) ---")
    scenario_fit = fit_sensitivity(monthly, cfg, period_name=period)
    print(
        f"n={scenario_fit.n_obs} months, "
        f"{scenario_fit.period_start.date()} to {scenario_fit.period_end.date()}"
    )
    _print_headline_betas(scenario_fit, cfg)

    # ---- Correlations -------------------------------------------------------
    print("\n--- Correlation analysis ---")
    correlations = correlation_analysis(monthly, cfg, period_name=period)
    _print_correlations(correlations)

    # ---- Rolling coefficients ----------------------------------------------
    print(f"\n--- Rolling sensitivity, {ROLLING_WINDOW_MONTHS}-month windows (§17.3) ---")
    rolling = rolling_sensitivity(monthly, cfg, period_name=period)
    _print_rolling(rolling, cfg)

    breaks = gics_breaks_frame()
    spanned = int(rolling.coefficients.spans_gics_break.sum()) if len(rolling.coefficients) else 0
    print(
        f"\nGICS breaks (§17.1): {', '.join(f'{b.ticker} {b.date.date()}' for b in breaks.itertuples())}. "
        f"Windows spanning one in this period: {spanned} "
        "(zero by construction — both breaks postdate 2015)."
    )

    # ---- Event studies ------------------------------------------------------
    print(f"\n--- Event studies (§13.1, expanding percentiles, min history {MIN_HISTORY_MONTHS}m) ---")
    labels = event_labels(monthly, cfg, period_name=period)
    events = event_study(monthly, cfg, period_name=period)
    _print_events(events)

    # ---- Named stress scenarios --------------------------------------------
    print("\n--- Named stress scenarios (§13.2) ---")
    moves = scenario_factor_moves(monthly, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    realized = realized_rotation(monthly, cfg)
    comparison = scenario_comparison(predicted, realized)
    rotation = predicted.merge(realized, on=["scenario", "label", "sector"], how="left")
    _print_scenarios(moves, comparison, rotation, cfg)

    _write_outputs(
        cfg, built, scenario_fit, correlations, rolling, breaks,
        labels, events, moves, rotation, comparison,
    )
    print(f"\nWrote Phase 2 artifacts to {cfg.outputs_dir}")
    return 0


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def _print_headline_betas(fit, cfg) -> None:
    """The §20 headline numbers, in the per-50bp / per-10% units §20 quotes."""
    pivot = fit.coefficients.pivot(index="sector", columns="feature", values="beta_relative")
    scaled = pd.DataFrame(
        {
            "d2Y +50bp": pivot["d_2y_bp"] * 50,
            "dSlope +25bp": pivot["d_slope_bp"] * 25,
            "dCredit +50bp": pivot["d_credit_bp"] * 50,
            "Oil +10%": pivot["oil_ret"] * 0.10,
        }
    ).reindex(cfg.sectors)
    print("Relative return response, in percent:")
    print((scaled * 100).to_string(float_format=lambda v: f"{v:+6.2f}"))


def _print_correlations(correlations: pd.DataFrame) -> None:
    features = correlations[correlations.block == "feature_feature"]
    print("Feature block (§5):")
    for _, row in features.iterrows():
        print(
            f"  {row.left:>12s} x {row.right:<12s} {row.correlation:+.3f} "
            f"[{row.ci_lower:+.3f}, {row.ci_upper:+.3f}]"
        )

    credit = features[
        (features.left == "d_credit_bp") & (features.right == "d_10y_bp")
        | (features.left == "d_10y_bp") & (features.right == "d_credit_bp")
    ]
    if len(credit):
        row = credit.iloc[0]
        print(
            f"\n  §4.2 check — the credit feature must be free of Treasury content: "
            f"corr(d_credit_bp, d_10y_bp) = {row.correlation:+.3f} "
            f"[{row.ci_lower:+.3f}, {row.ci_upper:+.3f}]"
        )

    sectors = correlations[correlations.block == "sector_sector"]
    print(
        f"\nSector relative-return correlations: median {sectors['correlation'].median():+.3f}, "
        f"range [{sectors['correlation'].min():+.3f}, {sectors['correlation'].max():+.3f}]"
    )


def _print_rolling(rolling, cfg) -> None:
    windows = rolling.windows
    fitted = int(windows.fitted.sum())
    print(
        f"{fitted} of {len(windows)} windows fitted "
        f"({windows.window_end.min().date()} to {windows.window_end.max().date()})"
    )
    if not fitted:
        return

    print("\nCoefficient range across windows (relative, raw units per bp / per unit oil):")
    summary = (
        rolling.coefficients.groupby(["sector", "feature"])
        .beta_relative.agg(["min", "median", "max"])
        .reset_index()
    )
    for feature in rolling.features:
        block = summary[summary.feature == feature].set_index("sector").reindex(cfg.sectors)
        spread = block["max"] - block["min"]
        widest = spread.idxmax()
        sign_flips = block[(block["min"] < 0) & (block["max"] > 0)].index.tolist()
        print(
            f"  {feature:<12s} widest swing {widest} "
            f"[{block.loc[widest, 'min']:+.6g}, {block.loc[widest, 'max']:+.6g}]; "
            f"sign changes over time in {len(sign_flips)}/{len(cfg.sectors)} sectors"
        )


def _print_events(events: pd.DataFrame) -> None:
    for category, group in events.groupby("category", sort=False):
        n_events = int(group.n_events.iloc[0])
        print(f"\n  {group.description.iloc[0]} — n={n_events}")
        if not n_events:
            print("    no months qualified")
            continue
        ordered = group.sort_values("mean_next_rrel", ascending=False)
        for _, row in ordered.head(3).iterrows():
            print(
                f"    best  {row.sector}: mean {row.mean_next_rrel:+.4f} "
                f"[{row.mean_next_rrel_ci_lower:+.4f}, {row.mean_next_rrel_ci_upper:+.4f}] "
                f"share+ {row.share_positive:.2f}"
            )
        row = ordered.iloc[-1]
        print(
            f"    worst {row.sector}: mean {row.mean_next_rrel:+.4f} "
            f"[{row.mean_next_rrel_ci_lower:+.4f}, {row.mean_next_rrel_ci_upper:+.4f}] "
            f"share+ {row.share_positive:.2f}"
        )


def _print_scenarios(moves, comparison, rotation, cfg) -> None:
    print("Factor moves over each episode (bp, and oil as a return):")
    columns = ["scenario", "n_months", *cfg.sensitivity_features]
    print(moves[columns].to_string(index=False, float_format=lambda v: f"{v:+.4g}"))

    print("\nPredicted vs realized rotation:")
    for _, row in comparison.iterrows():
        if row.realized_status == "computed":
            scope = "OUT-of-sample" if row.check_is_out_of_sample else "IN-sample (episode inside the fit window)"
            print(
                f"  {row.label}: Spearman rho={row.spearman_rho:+.3f} (p={row.spearman_p:.3f}), "
                f"sign agreement {row.sign_agreement:.0%} of {row.n_sectors} sectors — {scope}"
            )
        else:
            print(
                f"  {row.label}: realized side withheld — {row.realized_status} "
                "(§15: the locked test window is evaluated once, in Phase 5)"
            )

    for scenario in comparison.scenario:
        block = rotation[rotation.scenario == scenario].sort_values(
            "predicted_relative_shock", ascending=False
        )
        head, tail = block.iloc[0], block.iloc[-1]
        print(
            f"  {block.label.iloc[0]:<20s} predicted best {head.sector} "
            f"({head.predicted_relative_shock:+.4f}), worst {tail.sector} "
            f"({tail.predicted_relative_shock:+.4f})"
        )


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------


def _write_outputs(
    cfg, built, scenario_fit, correlations, rolling, breaks,
    labels, events, moves, rotation, comparison,
) -> None:
    out = cfg.outputs_dir

    # `purpose` distinguishes these rows from Phase 0's, which share the same
    # fit window: Phase 0's gate fit and this fit are the same regression, and
    # the two files must not be mistaken for one another (v2.4's fit_period rule).
    tag = {
        "fit_period": scenario_fit.period_name,
        "purpose": "scenario_lab",
        "n_obs_window": scenario_fit.n_obs,
    }
    scenario_fit.coefficients.assign(**tag).to_csv(out / "scenario_lab_coefficients.csv", index=False)
    scenario_fit.fits.assign(**tag).to_csv(out / "scenario_lab_fit_summary.csv", index=False)

    correlations.to_csv(out / "correlations.csv", index=False)
    rolling.coefficients.to_csv(out / "rolling_sensitivity.csv", index=False)
    rolling.windows.to_csv(out / "rolling_sensitivity_windows.csv", index=False)
    breaks.to_csv(out / "gics_breaks.csv", index=False)
    labels.to_csv(out / "event_labels.csv", index=False)
    events.to_csv(out / "event_studies.csv", index=False)
    moves.to_csv(out / "stress_scenario_moves.csv", index=False)
    rotation.to_csv(out / "stress_scenario_rotation.csv", index=False)
    comparison.to_csv(out / "stress_scenario_comparison.csv", index=False)

    provenance = {
        "phase": 2,
        "snapshots": built.sources,
        "estimation_period": {
            "name": scenario_fit.period_name,
            "start": str(scenario_fit.period_start.date()),
            "end": str(scenario_fit.period_end.date()),
            "n_obs": scenario_fit.n_obs,
        },
        "features": scenario_fit.features,
        "rolling_window_months": rolling.window_months,
        "rolling_windows_fitted": int(rolling.windows.fitted.sum()),
        "event_study": {
            "percentile_window": "expanding",
            "min_history_months": int(events.min_history_months.iloc[0]),
            "n_labelled_months": int(len(labels)),
            "categories": int(events.category.nunique()),
        },
        "stress_scenarios": {
            "n_scenarios": int(len(moves)),
            "realized_computed": comparison.loc[
                comparison.realized_status == "computed", "scenario"
            ].tolist(),
            "realized_pending_phase5": comparison.loc[
                comparison.realized_status == "pending_phase5", "scenario"
            ].tolist(),
        },
        "bootstrap": cfg.bootstrap,
        "touches_locked_test_window": {
            "sector_returns": False,
            "macro_factor_moves": True,
            "note": (
                "Stress-scenario factor moves read macro levels inside 2016-2025. "
                "No sector return from that window enters any artifact. Disclosed in RUN_LOG.md."
            ),
        },
    }
    (out / "phase2_provenance.json").write_text(json.dumps(provenance, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
