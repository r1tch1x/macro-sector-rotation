"""Phase 5 — THE locked test run (DESIGN.md §15, §21).

This script evaluates the locked `ridge_36` configuration on **2016-2025**, the
window §15 reserves for a single look. It is the same machinery Phase 4 built and
exercised on 1999-2015; what changes is three arguments —
`start=test_start, end=test_end, allow_test_window=True`.

**Read this before running it.** Every run of this script is a look at the locked
test window and must be recorded in `RUN_LOG.md` with the date and the commit
hash, repeat looks included (§15). A disclosed second look is fine; a silent one
is not. Nothing in here may be tuned after seeing its output: the configuration
was selected in Phase 3 by the pre-registered §7.4 procedure, every cost and
portfolio parameter is locked by §7.3/§7.4/§8/§9, and §2.4 forbids moving a
threshold to what the data needs to clear it.

Artifacts land in `outputs/test_window/`, **not** on top of Phase 4's pre-test
files. The two are different numbers on different windows and the project's
standing rule is that they must never be quoted as the same figure (§17.8); a
separate directory is the cheapest way to make overwriting one with the other
impossible.

    performance_summary.csv              §11.3, the locked configuration
    baselines.csv                        §14, all six, on shared months
    portfolio_returns.csv                monthly gross, costs, net, turnover
    cost_summary.csv                     §9.4 decomposed, plus the §9.1 sweep
    risk_decomposition.csv               §10.2/§10.3 nested regressions
    rolling_beta.csv                     §10.4
    factor_exposures.csv                 §10.3 factor block, aligned
    hedged_variant.csv                   §10.5
    concentration.csv                    §11.4, with and without 2020
    ablations.csv                        §11.5, with intervals
    specification_distribution.csv       §12, all 192, on the test window
    random_ranking_distribution.csv      §14's null, 1,000 seeds
    locked_configuration_caveats.csv     v2.8 item 8
    predictions.csv                      §6.2 walk-forward predictions
    forecast_rankings.csv                §8 ranks and the monthly spread
    stress_scenario_rotation.csv         §13.2, the four pending_phase5 episodes
    stress_scenario_comparison.csv       §13.2 rank agreement, all five
    phase5_provenance.json

§12.1's permutation null is **not** re-run. It is a statement about the
validation-period *selection procedure* and says nothing about the test window;
its Phase 4 result is carried forward into the caveats unchanged.

Run:

    python scripts/run_phase5.py        # ~5 min
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtest import (
    absolute_return_frame,
    align_to_common_months,
    backtest_predictions,
    build_baselines,
    random_ranking_distribution,
    risk_free_series,
    summarize,
)
from src.config import load_config
from src.costs import CostModel, excess_return
from src.forecast_model import ForecastSpec, walk_forward
from src.pipeline import build_validated_panel, manifest_status
from src.portfolio import LOCKED_BREADTH
from src.ranking import locked_configuration_caveats, monthly_ranking_panel
from src.risk_decomposition import (
    ROLLING_BETA_MONTHS,
    hedged_variant,
    interpretation,
    load_factors,
    nested_decompositions,
    single_factor_summary,
    rolling_beta_frame,
    sector_momentum_factor,
)
from src.sensitivity_model import fit_sensitivity
from src.specification import (
    feature_ablations,
    selection_null_summary,
    specification_distribution,
    specification_summary,
)
from src.stress_scenarios import (
    predicted_rotation,
    realized_rotation,
    scenario_comparison,
    scenario_factor_moves,
)

# The §7.4 selection, made in Phase 3 by the pre-registered procedure and NOT
# revisited here. §15 permits one evaluation; reselecting after seeing it would
# make that evaluation worthless.
LOCKED_SPEC = ForecastSpec(36, "ridge")

# §11.4: the year that dominates every statistic on this window.
CRISIS_YEAR_TEST = 2020

MONTHS_PER_YEAR = 12


def main() -> int:
    cfg = load_config()
    out = cfg.outputs_dir / "test_window"
    out.mkdir(parents=True, exist_ok=True)

    built = build_validated_panel(cfg)
    monthly = built.monthly
    print(f"Snapshots: {', '.join(sorted(built.sources.values()))} (SHA256 verified)")
    print(f"Panel: {len(monthly)} months {monthly.index.min().date()} to {monthly.index.max().date()}")
    print(manifest_status(cfg)[["filename", "kind", "present", "matches"]].to_string(index=False))

    test_start, test_end = cfg.period_bounds("test")
    print(
        f"\n{'!' * 78}\n"
        f"LOCKED TEST WINDOW {test_start.date()} to {test_end.date()} — §15 spends it ONCE.\n"
        f"This run must be recorded in RUN_LOG.md with date and commit hash.\n"
        f"2026 partial-year months are excluded from every number below (§15).\n"
        f"{'!' * 78}"
    )

    cost_model = CostModel.from_config(cfg)
    absolute = absolute_return_frame(monthly, cfg)
    risk_free = risk_free_series(monthly, cfg)
    market = monthly[f"r_{cfg.benchmark}"]

    opt_in = {"start": test_start, "end": test_end, "allow_test_window": True}

    # ---- The locked configuration, end to end (§8, §9) ----------------------
    walk = walk_forward(monthly, cfg, LOCKED_SPEC, **opt_in)
    strategy = backtest_predictions(
        walk.predicted_frame(), absolute, cost_model, risk_free, LOCKED_SPEC.name, LOCKED_BREADTH
    )

    baselines = build_baselines(
        monthly, cfg, LOCKED_SPEC, absolute, cost_model, risk_free, strategy.months, **opt_in
    )
    aligned, common = align_to_common_months(
        {LOCKED_SPEC.name: strategy, **baselines}, absolute, cost_model, risk_free
    )
    strategy = aligned[LOCKED_SPEC.name]

    # v2.8 item 8: the caveats print BEFORE the first Sharpe ratio, not after the
    # last one. The §12.1 row is Phase 4's, unchanged — it is a statement about
    # the validation-period selection and re-running it here would answer a
    # different question.
    null, null_summary = _load_selection_null(cfg)
    caveats = _caveats(cfg, null_summary)

    print(f"\n{'=' * 78}")
    print(f"CAVEATS CARRIED WITH {LOCKED_SPEC.name.upper()} — read before any number below")
    print(f"{'=' * 78}")
    for _, row in caveats.iterrows():
        print(f"  [{row.caveat}]\n    {row.statement}\n")

    print(f"--- LOCKED TEST BACKTEST: {LOCKED_SPEC.name}, {len(common)} months "
          f"{common.min().date()} to {common.max().date()} ---")

    summaries = pd.DataFrame(
        [summarize(result, cfg, risk_free) for result in aligned.values()]
    )
    _print_baselines(summaries)

    # ---- Costs (§9.4) --------------------------------------------------------
    costs = _cost_table(strategy, walk, cfg, absolute, risk_free)
    _print_costs(costs)

    # ---- Risk decomposition (§10) — the exhibit Phase 4 pre-registered -------
    factors = load_factors(cfg, common)
    sector_momentum = sector_momentum_factor(aligned["momentum_only"].gross)
    regressions = nested_decompositions(
        strategy.net, market.reindex(common), factors, sector_momentum, cfg
    )
    reading = interpretation(regressions[0])
    hedged = hedged_variant(strategy.net, market.reindex(common))
    rolling = rolling_beta_frame(strategy.net, market.reindex(common))
    _print_risk(regressions, reading, hedged)

    # ---- §11.4's concentration question, asked of 2020 ----------------------
    concentration = _concentration(strategy, risk_free)
    _print_concentration(concentration)

    # ---- Specification uncertainty (§12) ------------------------------------
    print("\n--- §12 specification uncertainty: 192 configurations, test window ---")
    distribution = specification_distribution(
        monthly, cfg, absolute, cost_model, risk_free, market, LOCKED_SPEC, LOCKED_BREADTH,
        **opt_in,
    )
    spec_summary = specification_summary(distribution)
    _print_specification(spec_summary, distribution)

    # ---- §12.1's permutation null, carried forward unchanged ----------------
    _print_selection_null(null_summary)

    # ---- Ablations (§11.5) ---------------------------------------------------
    print("\n--- §11.5 feature ablations, test window ---")
    ablations = feature_ablations(
        monthly, cfg, LOCKED_SPEC, absolute, cost_model, risk_free, market, LOCKED_BREADTH,
        **opt_in,
    )
    _print_ablations(ablations)

    # ---- §14's random-ranking null -------------------------------------------
    randoms = random_ranking_distribution(common, cfg, absolute, cost_model, risk_free)
    print(
        f"\n§14 random-ranking null, {len(randoms)} seeds: mean net "
        f"{randoms.ann_net_return.mean():+.4f}/yr, mean gross "
        f"{randoms.mean_gross_monthly.mean() * MONTHS_PER_YEAR:+.4f}/yr, "
        f"mean cost drag {randoms.total_cost_annual.mean():.4f}/yr."
    )

    # ---- §13.2's four withheld episodes (v2.6 item 3) ------------------------
    print("\n--- §13.2 stress scenarios: the realized side, released ---")
    scenario_fit = fit_sensitivity(monthly, cfg, period_name=cfg.scenario_lab_period)
    moves = scenario_factor_moves(monthly, cfg)
    predicted = predicted_rotation(moves, scenario_fit, cfg)
    realized = realized_rotation(monthly, cfg, allow_test_window=True)
    comparison = scenario_comparison(predicted, realized)
    rotation = predicted.merge(realized, on=["scenario", "label", "sector"], how="left")
    _print_scenarios(comparison)

    ranking_panel = monthly_ranking_panel(walk, LOCKED_BREADTH)

    _write_outputs(
        cfg, out, built, aligned, summaries, costs, regressions, reading, hedged,
        rolling, factors, distribution, spec_summary, null_summary, ablations,
        randoms, caveats, concentration, common, walk, ranking_panel, rotation,
        comparison, test_start, test_end,
    )
    print(f"\nWrote Phase 5 artifacts to {out}")
    print(
        "\nRECORD THIS RUN IN RUN_LOG.md — date, commit hash, configuration, headline "
        "metrics with CIs (§15). Phase 4's pre-test artifacts in outputs/ are untouched."
    )
    return 0


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def _print_baselines(summaries: pd.DataFrame) -> None:
    print(f"{'strategy':<28s} {'ann.ret':>8s} {'Sharpe':>7s} {'95% CI':>18s} "
          f"{'hit':>6s} {'maxDD':>7s} {'basis':>22s}")
    for _, row in summaries.sort_values("ann_sharpe", ascending=False).iterrows():
        print(
            f"{row.strategy:<28s} {row.ann_return:>+8.4f} {row.ann_sharpe:>+7.3f} "
            f"[{row.ann_sharpe_ci_lower:>+6.2f}, {row.ann_sharpe_ci_upper:>+6.2f}] "
            f"{row.hit_rate:>6.2f} {row.max_drawdown:>+7.3f} {row.return_basis:>22s}"
        )
    print(
        "\nSharpe ratios for `total_funded` rows are net of the risk-free rate; "
        "dollar-neutral rows are already excess returns and are not (§9.3, v2.8)."
    )


def _cost_table(strategy, walk, cfg, absolute, risk_free) -> pd.DataFrame:
    """§9.4's decomposition plus §9.1's `c` sweep."""
    rows = []
    for trading_bp in cfg.costs["trading_bp_sweep"]:
        model = CostModel.from_config(cfg, trading_bp=trading_bp)
        recosted = backtest_predictions(
            walk.predicted_frame().reindex(strategy.months), absolute, model, risk_free,
            LOCKED_SPEC.name, LOCKED_BREADTH,
        )
        rows.append(
            {
                "trading_bp": trading_bp,
                "is_locked": trading_bp == cfg.costs["trading_bp"],
                "ann_gross": float(recosted.gross.mean() * MONTHS_PER_YEAR),
                "ann_net": float(recosted.net.mean() * MONTHS_PER_YEAR),
                **model.annualized_drag(recosted.monthly),
            }
        )
    return pd.DataFrame(rows)


def _print_costs(costs: pd.DataFrame) -> None:
    locked = costs[costs.is_locked].iloc[0]
    print(
        f"\n--- §9 costs at the locked c = {locked.trading_bp:g}bp, "
        f"b = {locked.borrow_bp_per_year:g}bp/yr ---"
    )
    print(
        f"  turnover {locked.turnover_monthly_mean:.3f}/month; trading "
        f"{locked.trading_cost_annual:.4f}/yr, borrow {locked.borrow_cost_annual:.4f}/yr, "
        f"total drag {locked.total_cost_annual:.4f}/yr"
    )
    print(f"  gross {locked.ann_gross:+.4f}/yr -> net {locked.ann_net:+.4f}/yr")
    print(
        f"  collateral interest EXCLUDED from the series (§9.3): "
        f"{locked.collateral_interest_annual_excluded:.4f}/yr — the Sharpe above "
        "does not subtract the risk-free rate again."
    )
    print("\n  §9.1 sweep:  " + "  ".join(
        f"c={row.trading_bp:g}bp -> {row.ann_net:+.4f}/yr" for _, row in costs.iterrows()
    ))


def _sharpe(series: pd.Series) -> float:
    deviation = series.std(ddof=1)
    return float(series.mean() / deviation * np.sqrt(MONTHS_PER_YEAR)) if deviation > 0 else np.nan


def _print_risk(regressions, reading, hedged) -> None:
    print("\n--- §10 beta/alpha decomposition ---")
    print(f"{'model':<28s} {'alpha/yr':>9s} {'95% CI':>20s} {'t(NW)':>7s} {'R2':>6s}")
    for fit in regressions:
        print(
            f"{fit.name:<28s} {fit.alpha_annual:>+9.4f} "
            f"[{fit.alpha_ci[0]:>+8.4f}, {fit.alpha_ci[1]:>+7.4f}] "
            f"{fit.alpha_t_newey_west:>+7.2f} {fit.r_squared:>6.3f}"
        )

    print(f"\n  {reading['alpha_statement']} "
          f"(|t| {'>' if reading['alpha_distinguishable_from_zero'] else '<'} 2)")
    print(f"  {reading['beta_statement']}")
    print(
        f"\n  §10.5 hedged variant over {hedged.months_hedged} months "
        f"(trailing {ROLLING_BETA_MONTHS}-month beta, mean {hedged.beta_used.mean():+.3f}): "
        f"Sharpe {_sharpe(hedged.unhedged):+.3f} unhedged -> {_sharpe(hedged.hedged):+.3f} hedged."
    )
    print(
        "  §10.5: if the hedged Sharpe collapses toward zero while the unhedged one "
        "looked healthy, the unhedged result was market exposure."
    )


def _concentration(strategy, risk_free) -> pd.DataFrame:
    """§11.4, as a written artifact rather than only a printed line."""
    returns = excess_return(strategy.net, strategy.return_basis, risk_free)
    ranked = returns.reindex(returns.abs().sort_values(ascending=False).index)
    top = ranked.head(5)
    without_year = returns[returns.index.year != CRISIS_YEAR_TEST]

    return pd.DataFrame(
        [
            {
                "basis": "all months",
                "n_months": len(returns),
                "ann_sharpe": _sharpe(returns),
                "mean_monthly": float(returns.mean()),
                "median_monthly": float(returns.median()),
                "detail": "",
            },
            {
                "basis": "excluding five largest-magnitude months",
                "n_months": len(returns) - len(top),
                "ann_sharpe": _sharpe(returns.drop(top.index)),
                "mean_monthly": float(returns.drop(top.index).mean()),
                "median_monthly": float(returns.drop(top.index).median()),
                "detail": ", ".join(f"{m.date()} {v:+.4f}" for m, v in top.items()),
            },
            {
                "basis": f"excluding calendar {CRISIS_YEAR_TEST}",
                "n_months": len(without_year),
                "ann_sharpe": _sharpe(without_year),
                "mean_monthly": float(without_year.mean()),
                "median_monthly": float(without_year.median()),
                "detail": f"{len(returns) - len(without_year)} months removed",
            },
        ]
    )


def _print_concentration(concentration: pd.DataFrame) -> None:
    print(f"\n--- §11.4 concentration (the {CRISIS_YEAR_TEST} question) ---")
    for _, row in concentration.iterrows():
        print(
            f"  {row.basis:<44s} n={row.n_months:>3d}  Sharpe {row.ann_sharpe:+.3f}  "
            f"mean {row.mean_monthly:+.5f}  median {row.median_monthly:+.5f}"
        )
    print(f"  five largest-magnitude months: {concentration.iloc[1].detail}")


def _print_specification(summary: dict, distribution: pd.DataFrame) -> None:
    print(
        f"  {summary['all_n']} configurations on {distribution.n_months.iloc[0]} shared months. "
        "No per-configuration intervals, deliberately (v2.8 item 6)."
    )
    print(
        f"  Sharpe: median {summary['all_sharpe_median']:+.3f}, "
        f"IQR {summary['all_sharpe_iqr']:.3f} "
        f"[{summary['all_sharpe_q1']:+.3f}, {summary['all_sharpe_q3']:+.3f}], "
        f"{summary['all_share_sharpe_positive']:.1%} positive"
    )
    print(
        f"  Alpha:  {summary['all_share_alpha_positive']:.1%} positive, "
        f"{summary['all_share_alpha_significant']:.1%} with |t| > 2"
    )
    print(
        f"  Dollar-neutral subset ({summary['dollar_neutral_n']}): median Sharpe "
        f"{summary['dollar_neutral_sharpe_median']:+.3f}, "
        f"{summary['dollar_neutral_share_alpha_positive']:.1%} positive alpha"
    )
    print(
        f"  Locked ({summary['locked_configuration']}): Sharpe {summary['locked_sharpe']:+.3f}, "
        f"at the {summary['locked_percentile_within_grid']:.0%} percentile of the grid"
    )


def _load_selection_null(cfg) -> tuple[pd.DataFrame, dict]:
    """§12.1's Phase 4 artifact, carried forward without re-running.

    §12.1 is a statement about the *validation-period selection procedure*: what
    Sharpe best-of-twelve produces from noise on the months the selection was
    made on. Re-permuting the test window would answer a different question and
    would spend the locked window on it.
    """
    path = cfg.outputs_dir / "selection_null.csv"
    if not path.exists():
        print(f"\n--- §12.1 permutation null: NOT RUN ---\n  {path.name} is absent.")
        return pd.DataFrame(), {}

    null = pd.read_csv(path)
    selection = pd.read_csv(cfg.outputs_dir / "model_selection.csv")
    observed = float(selection[selection.period == "validation"].ann_sharpe.max())
    return null, selection_null_summary(null, observed)


def _print_selection_null(summary: dict) -> None:
    if not summary:
        return
    print("\n--- §12.1 permutation null (Phase 4, validation period; NOT re-run) ---")
    print(
        f"  {summary['n_draws']} draws: median {summary['null_median']:+.3f}, "
        f"p90 {summary['null_p90']:+.3f}, p95 {summary['null_p95']:+.3f}, "
        f"max {summary['null_max']:+.3f}"
    )
    print(
        f"  Observed selected Sharpe {summary['observed_max_sharpe']:+.3f} sits at the "
        f"{summary['observed_percentile']:.0%} percentile (empirical p = "
        f"{summary['empirical_p_value']:.3f}); {summary['null_share_positive']:.0%} of "
        "null draws are positive. A statement about the procedure, not this window."
    )


def _print_ablations(ablations: pd.DataFrame) -> None:
    print(f"{'removed':<14s} {'base Sh.':>9s} {'ablated':>9s} {'dSharpe':>8s} "
          f"{'95% CI':>20s} {'excl. 0':>8s}")
    for _, row in ablations.iterrows():
        print(
            f"{row.removed_feature:<14s} {row.base_ann_sharpe:>+9.3f} "
            f"{row.ablated_ann_sharpe:>+9.3f} {row.delta_sharpe:>+8.3f} "
            f"[{row.delta_sharpe_ci_lower:>+8.3f}, {row.delta_sharpe_ci_upper:>+7.3f}] "
            f"{str(bool(row.delta_sharpe_excludes_zero)):>8s}"
        )
    print("  Five uncorrected comparisons (§17.8); no single row is a discovery.")


def _print_scenarios(comparison: pd.DataFrame) -> None:
    print(f"{'episode':<24s} {'status':>14s} {'in fit win.':>12s} {'rho':>7s} "
          f"{'p':>7s} {'sign agr.':>10s}")
    for _, row in comparison.iterrows():
        rho = f"{row.spearman_rho:+.3f}" if np.isfinite(row.spearman_rho) else "n/a"
        p_value = f"{row.spearman_p:.3f}" if np.isfinite(row.spearman_p) else "n/a"
        agreement = f"{row.sign_agreement:.2f}" if np.isfinite(row.sign_agreement) else "n/a"
        print(
            f"{row.label:<24s} {row.realized_status:>14s} "
            f"{str(bool(row.episode_in_fit_window)):>12s} {rho:>7s} {p_value:>7s} "
            f"{agreement:>10s}"
        )
    print(
        "  Nine sectors give a rank correlation a standard error near 0.35, so a single "
        "episode is weak evidence; the pattern across episodes is what carries weight (§13.2)."
    )


def _caveats(cfg, null_summary: dict | None = None) -> pd.DataFrame:
    selection = pd.read_csv(cfg.outputs_dir / "model_selection.csv")
    spreads = pd.read_csv(
        cfg.outputs_dir / "model_selection_spreads.csv", parse_dates=["month"]
    )
    winner = selection[selection.period == "validation"].nlargest(1, "ann_sharpe").iloc[0]
    winner_spread = spreads[spreads.configuration == winner.configuration].set_index("month")[
        "spread"
    ]
    return locked_configuration_caveats(selection, winner_spread, null_summary=null_summary)


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------


def _write_outputs(
    cfg, out, built, aligned, summaries, costs, regressions, reading, hedged,
    rolling, factors, distribution, spec_summary, null_summary, ablations,
    randoms, caveats, concentration, common, walk, ranking_panel, rotation,
    comparison, test_start, test_end,
) -> None:
    tag = {"fit_period": "test", "phase": 5}

    summaries.assign(**tag).to_csv(out / "performance_summary.csv", index=False)
    summaries[summaries.strategy != LOCKED_SPEC.name].assign(**tag).to_csv(
        out / "baselines.csv", index=False
    )

    returns = pd.concat(
        {name: result.monthly for name, result in aligned.items()}, names=["strategy", "month"]
    )
    returns.assign(**tag).to_csv(out / "portfolio_returns.csv")

    costs.assign(**tag).to_csv(out / "cost_summary.csv", index=False)
    pd.DataFrame([fit.row() for fit in regressions]).assign(
        **tag, **single_factor_summary(reading)
    ).to_csv(
        out / "risk_decomposition.csv", index=False
    )
    rolling.assign(**tag).to_csv(out / "rolling_beta.csv")
    hedged.frame().assign(**tag).to_csv(out / "hedged_variant.csv")
    factors.assign(**tag).to_csv(out / "factor_exposures.csv")
    concentration.assign(**tag, excluded_year=CRISIS_YEAR_TEST).to_csv(
        out / "concentration.csv", index=False
    )
    ablations.assign(**tag).to_csv(out / "ablations.csv", index=False)
    distribution.assign(**tag).to_csv(out / "specification_distribution.csv", index=False)
    randoms.assign(**tag).to_csv(out / "random_ranking_distribution.csv", index=False)
    caveats.assign(**tag).to_csv(out / "locked_configuration_caveats.csv", index=False)

    walk.predictions.assign(**tag).to_csv(out / "predictions.csv", index=False)
    ranking_panel.assign(**tag).to_csv(out / "forecast_rankings.csv")

    rotation.assign(phase=5).to_csv(out / "stress_scenario_rotation.csv", index=False)
    comparison.assign(phase=5).to_csv(out / "stress_scenario_comparison.csv", index=False)

    provenance = {
        "phase": 5,
        "snapshots": built.sources,
        "panel": built.provenance(),
        "locked_configuration": {
            "name": LOCKED_SPEC.name,
            "window": str(LOCKED_SPEC.window),
            "model": LOCKED_SPEC.model,
            "momentum_lookback": LOCKED_SPEC.momentum_lookback,
            "breadth": LOCKED_BREADTH.name,
            "selected_in": "Phase 3, by the pre-registered §7.4 procedure; NOT reselected",
            "caveats": caveats.set_index("caveat")["statement"].to_dict(),
        },
        "evaluation": {
            "n_months": int(len(common)),
            "first_month": str(common.min().date()),
            "last_month": str(common.max().date()),
            "period": "test",
            "window_requested": [str(test_start.date()), str(test_end.date())],
        },
        "costs": {
            "trading_bp": float(cfg.costs["trading_bp"]),
            "borrow_bp_per_year": float(cfg.costs["borrow_bp_per_year"]),
            "collateral_treatment": "excluded from the return series (§9.3)",
        },
        "risk_decomposition": reading,
        "specification_uncertainty": spec_summary,
        "selection_null": {
            **null_summary,
            "note": (
                "Carried forward from Phase 4 unchanged. §12.1 is a statement about the "
                "validation-period selection procedure and was not re-run on the test window."
            ),
        },
        "bootstrap": cfg.bootstrap,
        "touches_locked_test_window": {
            "any": True,
            "note": (
                "This IS the §15 single evaluation. Recorded in RUN_LOG.md with date and "
                "commit hash. Phase 4's pre-test artifacts in outputs/ are not overwritten."
            ),
        },
    }
    (out / "phase5_provenance.json").write_text(json.dumps(provenance, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
