"""Phase 3 — the Forecast Model and the §7.4 selection (DESIGN.md §21).

Runs §7.4's twelve configurations walk-forward through 2015-12, scores each on
the validation period, applies the selection criterion, and writes the selected
configuration's predictions, coefficients, rankings and attribution.

    model_selection.csv           twelve configurations, dev and validation
    model_selection_spreads.csv   each configuration's monthly gross spread
    predictions.csv               selected configuration, walk-forward
    coefficient_history.csv       selected configuration, per month per sector
    forecast_rankings.csv         §8 ranks, predicted vs realized, positions
    forecast_attribution.csv      §18.3 contributions
    phase3_provenance.json

Run:

    python scripts/run_phase3.py

**Nothing here touches 2016-2025.** `walk_forward` stops at the pre-test
boundary and raises if asked to go further, so Phase 3 adds no `RUN_LOG.md`
entry. The selection criterion was fixed in DESIGN.md §7.4 (v2.7) before this
script was first run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.forecast_model import (
    EXPANDING_MIN_MONTHS,
    FORECAST_FEATURES,
    MACRO_FEATURES,
    RIDGE_ALPHAS,
    ForecastSpec,
    attribution_reconciles,
    configuration_grid,
    walk_forward,
)
from src.pipeline import build_validated_panel, manifest_status
from src.ranking import (
    LOCKED_BREADTH,
    SELECTION_CRITERION,
    SELECTION_PERIOD,
    evaluate_ranking,
    monthly_ranking_panel,
    rankings_frame,
    select_configuration,
    selection_is_distinguishable,
)

# Periods scored for every configuration. Selection uses the validation period
# only (§15); development is reported because a configuration that behaves
# completely differently across the two is worth seeing, not because anything is
# chosen on it.
SCORED_PERIODS = ("development", "validation")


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

    _, pretest_end = cfg.period_bounds("development_plus_validation")
    print(
        f"\nWalk-forward runs to {pretest_end.date()} and no further. "
        "§15 spends the locked test window once, in Phase 5."
    )

    # ---- The twelve configurations (§7.4) -----------------------------------
    print(f"\n--- §7.4 grid: {len(configuration_grid())} configurations ---")
    walks = {}
    evaluations: list[dict] = []
    spread_rows: list[pd.DataFrame] = []

    for spec in configuration_grid():
        walk = walk_forward(monthly, cfg, spec)
        walks[spec.name] = walk

        for period in SCORED_PERIODS:
            evaluation = evaluate_ranking(walk, cfg, period, breadth=LOCKED_BREADTH)
            evaluations.append(evaluation.row())
            if period == SELECTION_PERIOD:
                spread_rows.append(
                    evaluation.monthly.assign(configuration=spec.name, period=period)
                )

        print(
            f"  {spec.name:<22s} {walk.n_months:3d} months "
            f"{walk.first_target.date()} -> {walk.last_target.date()}"
        )

    table = pd.DataFrame(evaluations)
    validation = table[table.period == SELECTION_PERIOD].reset_index(drop=True)

    _print_grid(table, validation)

    # ---- Selection (§7.4, criterion fixed in v2.7 before this ran) ----------
    winner = select_configuration(validation)
    overlap = selection_is_distinguishable(validation, winner)
    selected = walks[winner.configuration]

    _print_selection(winner, overlap, table)

    # ---- The selected configuration's artifacts ------------------------------
    rankings = rankings_frame(selected, LOCKED_BREADTH)
    if not attribution_reconciles(selected):
        raise SystemExit(
            "§18.3's identity failed: the attribution does not sum to the prediction "
            "it explains. Refusing to write an artifact that cannot be believed."
        )

    _print_selected(selected, rankings, cfg)
    _print_concentration(selected, cfg)

    _write_outputs(cfg, built, selected, rankings, table, validation, overlap,
                   pd.concat(spread_rows, ignore_index=False), winner)
    print(f"\nWrote Phase 3 artifacts to {cfg.outputs_dir}")
    return 0


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def _print_grid(table: pd.DataFrame, validation: pd.DataFrame) -> None:
    print(f"\n--- Validation scores (§7.4 criterion: {SELECTION_CRITERION}) ---")

    development = table[table.period == "development"].set_index("configuration")

    print(
        f"{'configuration':<22s} {'Sharpe':>7s} {'95% CI':>18s} "
        f"{'ann.spread':>10s} {'IC':>7s} {'hit':>6s} {'turnover':>9s} "
        f"{'net Sh.':>8s} {'devSh.':>7s}"
    )
    for _, row in validation.sort_values("ann_sharpe", ascending=False).iterrows():
        print(
            f"{row.configuration:<22s} {row.ann_sharpe:>+7.3f} "
            f"[{row.ann_sharpe_ci_lower:>+6.2f}, {row.ann_sharpe_ci_upper:>+6.2f}] "
            f"{row.ann_spread:>+10.4f} {row.mean_ic:>+7.3f} {row.hit_rate:>6.2f} "
            f"{row.mean_turnover:>9.3f} {row.ann_sharpe_net_diagnostic:>+8.3f} "
            f"{development.at[row.configuration, 'ann_sharpe']:>+7.3f}"
        )

    # Development is training-adjacent and is reported, never selected on (§15).
    # What it is good for is the question a single validation number cannot
    # answer: does this configuration behave the same way twice?
    joined = validation.set_index("configuration").ann_sharpe
    correlation = joined.corr(development.ann_sharpe.reindex(joined.index), method="spearman")
    print(
        f"\nRank correlation between development and validation Sharpe across the twelve: "
        f"{correlation:+.3f}. A configuration that ranked well in one period and badly in "
        "the other is being ranked by noise, which is what §12 is about."
    )


def _print_selection(winner: pd.Series, overlap: pd.DataFrame, table: pd.DataFrame) -> None:
    print(f"\n--- §7.4 selection ---")
    print(
        f"Selected: {winner.configuration} — {SELECTION_CRITERION} "
        f"{winner[SELECTION_CRITERION]:+.3f} "
        f"[{winner[f'{SELECTION_CRITERION}_ci_lower']:+.3f}, "
        f"{winner[f'{SELECTION_CRITERION}_ci_upper']:+.3f}] "
        f"on {int(winner.n_months)} validation months"
    )

    inside = int(overlap.inside_winner_ci.sum())
    overlapping = int(overlap.ci_overlaps_winner.sum())
    print(
        f"{inside} of {len(overlap)} configurations sit inside the winner's own 95% "
        f"interval, and {overlapping} of {len(overlap)} have an interval that overlaps "
        "the winner's at all. §11.1 puts the standard error on an annualized Sharpe at "
        "~0.45 over 60 months, so the honest reading is that the selection picked a "
        "configuration, not that it identified the best one (§12)."
    )
    print(
        "The winner is the maximum of twelve noisy estimates, so its interval is biased "
        "upward and is not a significance statement about it."
    )

    # A cost-driven reversal would be a Phase 4 surprise, so surface it now.
    validation = table[table.period == SELECTION_PERIOD]
    net_best = validation.loc[validation.ann_sharpe_net_diagnostic.idxmax(), "configuration"]
    if net_best != winner.configuration:
        print(
            f"NOTE: the cost-adjusted diagnostic favours {net_best} instead. The criterion "
            "is gross (§7.4, v2.7) and is not overridden; this is recorded so Phase 4's "
            "cost model does not arrive as a surprise."
        )
    else:
        print("The cost-adjusted diagnostic agrees with the gross criterion.")


def _print_selected(walk, rankings: pd.DataFrame, cfg) -> None:
    print(f"\n--- Selected configuration: {walk.spec.name} ---")
    print(
        f"{walk.n_months} out-of-sample months, "
        f"{walk.first_target.date()} to {walk.last_target.date()}, "
        f"training window {walk.spec.window}"
    )

    print("\nMean standardized coefficient across all windows (§6.2), by sector:")
    pivot = (
        walk.coefficients[walk.coefficients.feature != "intercept"]
        .groupby(["sector", "feature"])
        .beta_standardized.mean()
        .unstack()
        .reindex(index=cfg.sectors, columns=FORECAST_FEATURES)
    )
    print(pivot.to_string(float_format=lambda v: f"{v:+.5f}"))

    if walk.spec.pooled:
        print(
            "\nThe four macro columns are zero by construction (§17.6): a shared "
            "coefficient on a sector-invariant feature cannot reorder nine sectors."
        )

    _print_penalty(walk)

    print(
        f"\nDispersion of predictions {walk.predictions.predicted.std():.5f} against "
        f"{walk.predictions.realized.std():.5f} for the returns they predict — the model "
        "forecasts a small fraction of the variation it is aimed at, which is §6.2's "
        "stated expectation rather than a surprise."
    )

    share = (
        walk.attribution[walk.attribution.feature != "intercept"]
        .assign(magnitude=lambda f: f.contribution.abs())
        .groupby("feature")
        .magnitude.mean()
        .reindex(FORECAST_FEATURES)
    )
    total = share.sum()
    print("\nMean |contribution| per feature (§18.3), share of the total:")
    for feature, value in share.items():
        print(f"  {feature:<14s} {value:.6f}  {value / total if total else np.nan:6.1%}")

    positions = rankings[rankings.position != "flat"].groupby(["sector", "position"]).size()
    print("\nHow often each sector was selected:")
    for sector in cfg.sectors:
        longs = int(positions.get((sector, "long"), 0))
        shorts = int(positions.get((sector, "short"), 0))
        print(f"  {sector}: long {longs:3d}, short {shorts:3d} of {walk.n_months} months")


def _print_penalty(walk) -> None:
    """Where in §7.2's grid the in-window `RidgeCV` actually lands.

    A penalty pinned to the top of the grid is a boundary solution: generalized
    cross-validation wants *more* shrinkage than `np.logspace(-2, 3, 20)` offers,
    which is the estimator saying the features carry very little. It is worth
    counting rather than assuming, because the alternative reading — that the
    grid is simply too narrow — is a design question about a locked parameter and
    cannot be settled by widening it here (§7.4, CLAUDE.md).
    """
    chosen = walk.predictions.ridge_alpha.dropna()
    if chosen.empty:
        return

    ceiling = float(RIDGE_ALPHAS.max())
    floor = float(RIDGE_ALPHAS.min())
    print(
        f"\nRidge penalty (§7.2, in-window RidgeCV over {len(RIDGE_ALPHAS)} values "
        f"from {floor:g} to {ceiling:g}): median {chosen.median():.4g}, "
        f"{(chosen == ceiling).mean():.1%} of fits at the grid ceiling, "
        f"{(chosen == floor).mean():.1%} at the floor."
    )


def _print_concentration(walk, cfg) -> None:
    """§11.4's logic, applied to the selection rather than to the headline.

    §11.4 requires the test-period result to be reported with and without the
    months that dominate it. The same question decides how much the §7.4
    selection is worth: if a configuration won its 60 validation months on the
    strength of three of them, the selection is a statement about those three.
    """
    start, end = cfg.period_bounds(SELECTION_PERIOD)
    spread = monthly_ranking_panel(walk, LOCKED_BREADTH).loc[start:end, "spread"]

    ranked = spread.reindex(spread.abs().sort_values(ascending=False).index)
    top = ranked.head(5)
    without = spread.drop(top.index)

    print(f"\n--- Concentration of the winner's validation result (§11.4's question) ---")
    print("Five largest-magnitude months:")
    for month, value in top.items():
        print(f"  {month.date()}  {value:+.4f}")

    full_sharpe = spread.mean() / spread.std(ddof=1) * np.sqrt(12)
    trimmed_sharpe = without.mean() / without.std(ddof=1) * np.sqrt(12)
    print(
        f"Annualized Sharpe {full_sharpe:+.3f} on all {len(spread)} months, "
        f"{trimmed_sharpe:+.3f} on the {len(without)} that remain without those five."
    )
    print(
        f"Median monthly spread {spread.median():+.5f} against a mean of {spread.mean():+.5f}; "
        f"{int((spread > 0).sum())} of {len(spread)} months positive."
    )


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------


def _write_outputs(
    cfg, built, selected, rankings, table, validation, overlap, spreads, winner
) -> None:
    out = cfg.outputs_dir

    tag = {
        "configuration": selected.spec.name,
        "model": selected.spec.model,
        "window": str(selected.spec.window),
        "momentum_lookback": selected.spec.momentum_lookback,
        "selected_by": f"§7.4 {SELECTION_CRITERION} on {SELECTION_PERIOD}",
    }

    selected.predictions.assign(**tag).to_csv(out / "predictions.csv", index=False)
    selected.coefficients.assign(**tag).to_csv(out / "coefficient_history.csv", index=False)
    selected.attribution.assign(**tag).to_csv(out / "forecast_attribution.csv", index=False)
    rankings.assign(**tag).to_csv(out / "forecast_rankings.csv", index=False)

    table.merge(
        overlap[["configuration", "inside_winner_ci", "ci_overlaps_winner", "is_winner"]],
        on="configuration",
        how="left",
    ).to_csv(out / "model_selection.csv", index=False)
    spreads.to_csv(out / "model_selection_spreads.csv")

    provenance = {
        "phase": 3,
        "snapshots": built.sources,
        "panel": built.provenance(),
        "specification": {
            "features": list(FORECAST_FEATURES),
            "macro_features": list(MACRO_FEATURES),
            "momentum_lookback_months": selected.spec.momentum_lookback,
            "breadth": {"n_long": LOCKED_BREADTH[0], "n_short": LOCKED_BREADTH[1]},
            "ridge_alphas": {"low": float(RIDGE_ALPHAS.min()),
                             "high": float(RIDGE_ALPHAS.max()),
                             "n": int(len(RIDGE_ALPHAS))},
            "expanding_min_months": EXPANDING_MIN_MONTHS,
        },
        "selection": {
            "criterion": SELECTION_CRITERION,
            "period": SELECTION_PERIOD,
            "criterion_fixed_in": "DESIGN.md §7.4 (v2.7), before this script was first run",
            "n_configurations": int(len(validation)),
            "winner": winner.configuration,
            "winner_point": float(winner[SELECTION_CRITERION]),
            "winner_ci": [
                float(winner[f"{SELECTION_CRITERION}_ci_lower"]),
                float(winner[f"{SELECTION_CRITERION}_ci_upper"]),
            ],
            "n_inside_winner_ci": int(overlap.inside_winner_ci.sum()),
            "n_ci_overlapping_winner": int(overlap.ci_overlaps_winner.sum()),
            "cost_adjusted_diagnostic_agrees": bool(
                validation.loc[validation.ann_sharpe_net_diagnostic.idxmax(), "configuration"]
                == winner.configuration
            ),
        },
        "walk_forward": {
            "first_target_month": str(selected.first_target.date()),
            "last_target_month": str(selected.last_target.date()),
            "n_months": selected.n_months,
        },
        "bootstrap": cfg.bootstrap,
        "touches_locked_test_window": {
            "any": False,
            "note": (
                "walk_forward stops at the pre-test boundary and raises if asked past it. "
                "No RUN_LOG.md entry is required for Phase 3."
            ),
        },
    }
    (out / "phase3_provenance.json").write_text(json.dumps(provenance, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
