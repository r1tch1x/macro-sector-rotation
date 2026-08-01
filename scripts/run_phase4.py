"""Phase 4 — backtest, costs, risk decomposition, specification uncertainty (§21).

Everything here runs on the **pre-test window, 1999-2015** (v2.8). §21 assigns
this work to Phase 4 and §15 reserves 2016-2025 for a single evaluation in
Phase 5, so the machinery is built and exercised on the months §15 permits and
Phase 5 changes one argument. `walk_forward` refuses later target months without
an explicit opt-in, which Phase 4 never passes.

    performance_summary.csv              §11.3, the locked configuration
    baselines.csv                        §14, all six, on shared months
    portfolio_returns.csv                monthly gross, costs, net, turnover
    cost_summary.csv                     §9.4 decomposed, plus the §9.1 sweep
    risk_decomposition.csv               §10.2/§10.3 nested regressions
    rolling_beta.csv                     §10.4
    factor_exposures.csv                 §10.3 factor block, aligned
    hedged_variant.csv                   §10.5
    ablations.csv                        §11.5, with intervals
    specification_distribution.csv       §12, all 192
    selection_null.csv                   §12.1 (from run_selection_null.py)
    random_ranking_distribution.csv      §14's null, 1,000 seeds
    locked_configuration_caveats.csv     v2.8 item 8
    phase4_provenance.json

Run:

    python scripts/run_selection_null.py    # ~16 min, once
    python scripts/run_phase4.py            # ~2 min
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
from src.costs import CostModel
from src.forecast_model import ForecastSpec, walk_forward
from src.pipeline import build_validated_panel, manifest_status
from src.portfolio import LOCKED_BREADTH
from src.ranking import locked_configuration_caveats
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
from src.specification import (
    SELECTION_NULL_DRAWS,
    feature_ablations,
    selection_null_summary,
    specification_distribution,
    specification_summary,
)

# The §7.4 selection, made in Phase 3 by the pre-registered procedure. Its own
# performance profile is not grounds to reselect; the four caveats that qualify
# it travel with it in `locked_configuration_caveats.csv` (v2.8 item 8) and are
# printed above the first Sharpe ratio rather than below the last one.
LOCKED_SPEC = ForecastSpec(36, "ridge")

# §11.4 asks for headline metrics with and without the year that dominates them.
# On the test window that is 2020. The pre-test window's analogue is 2008, and
# the machinery is identical — Phase 5 changes the year.
CRISIS_YEAR_PRETEST = 2008


def main() -> int:
    cfg = load_config()
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    built = build_validated_panel(cfg)
    monthly = built.monthly
    print(f"Snapshots: {', '.join(sorted(built.sources.values()))} (SHA256 verified)")
    print(f"Panel: {len(monthly)} months {monthly.index.min().date()} to {monthly.index.max().date()}")
    print(manifest_status(cfg)[["filename", "kind", "present", "matches"]].to_string(index=False))

    _, pretest_end = cfg.period_bounds("development_plus_validation")
    print(f"\nEverything below runs on 1999-{pretest_end.year}. §15 spends 2016-2025 once, in Phase 5.")

    cost_model = CostModel.from_config(cfg)
    absolute = absolute_return_frame(monthly, cfg)
    risk_free = risk_free_series(monthly, cfg)
    market = monthly[f"r_{cfg.benchmark}"]

    # ---- The locked configuration, end to end (§8, §9) ----------------------
    walk = walk_forward(monthly, cfg, LOCKED_SPEC)
    strategy = backtest_predictions(
        walk.predicted_frame(), absolute, cost_model, risk_free, LOCKED_SPEC.name, LOCKED_BREADTH
    )

    baselines = build_baselines(
        monthly, cfg, LOCKED_SPEC, absolute, cost_model, risk_free, strategy.months
    )
    aligned, common = align_to_common_months(
        {LOCKED_SPEC.name: strategy, **baselines}, absolute, cost_model, risk_free
    )
    strategy = aligned[LOCKED_SPEC.name]

    # The §12.1 null is loaded here rather than at its own section, because the
    # caveats it feeds must be printed BEFORE the first Sharpe ratio. A reader
    # who meets the headline number first has already formed an impression by
    # the time the qualification arrives.
    null, null_summary = _load_selection_null(cfg)
    caveats = _caveats(cfg, null_summary)

    print(f"\n{'=' * 78}")
    print(f"CAVEATS CARRIED WITH {LOCKED_SPEC.name.upper()} — read before any number below")
    print(f"{'=' * 78}")
    for _, row in caveats.iterrows():
        print(f"  [{row.caveat}]\n    {row.statement}\n")

    print(f"--- Backtest: {LOCKED_SPEC.name}, {len(common)} months "
          f"{common.min().date()} to {common.max().date()} ---")

    summaries = pd.DataFrame(
        [summarize(result, cfg, risk_free) for result in aligned.values()]
    )
    _print_baselines(summaries)

    # ---- Costs (§9.4) --------------------------------------------------------
    costs = _cost_table(strategy, walk, monthly, cfg, absolute, risk_free)
    _print_costs(strategy, costs)

    # ---- Risk decomposition (§10) -------------------------------------------
    factors = load_factors(cfg, common)
    sector_momentum = sector_momentum_factor(aligned["momentum_only"].gross)
    regressions = nested_decompositions(
        strategy.net, market.reindex(common), factors, sector_momentum, cfg
    )
    reading = interpretation(regressions[0])
    hedged = hedged_variant(strategy.net, market.reindex(common))
    rolling = rolling_beta_frame(strategy.net, market.reindex(common))
    _print_risk(regressions, reading, hedged, cfg)

    # ---- §11.4's concentration question -------------------------------------
    _print_concentration(strategy, cfg, risk_free)

    # ---- Specification uncertainty (§12) ------------------------------------
    print("\n--- §12 specification uncertainty: 192 configurations ---")
    distribution = specification_distribution(
        monthly, cfg, absolute, cost_model, risk_free, market, LOCKED_SPEC, LOCKED_BREADTH
    )
    spec_summary = specification_summary(distribution)
    _print_specification(spec_summary, distribution)

    # ---- §12.1's permutation null -------------------------------------------
    # Loaded at the top so its result could lead; reported in full here.
    _print_selection_null(null, null_summary)

    # ---- Ablations (§11.5) ---------------------------------------------------
    print("\n--- §11.5 feature ablations ---")
    ablations = feature_ablations(
        monthly, cfg, LOCKED_SPEC, absolute, cost_model, risk_free, market, LOCKED_BREADTH
    )
    _print_ablations(ablations)

    # ---- §14's random-ranking null -------------------------------------------
    randoms = random_ranking_distribution(common, cfg, absolute, cost_model, risk_free)
    print(
        f"\n§14 random-ranking null, {len(randoms)} seeds: mean net "
        f"{randoms.ann_net_return.mean():+.4f}/yr, mean gross "
        f"{randoms.mean_gross_monthly.mean() * 12:+.4f}/yr, "
        f"mean cost drag {randoms.total_cost_annual.mean():.4f}/yr. "
        "Random rankings earn nothing and still pay to trade (§16.2 item 2)."
    )

    _write_outputs(
        cfg, built, strategy, aligned, summaries, costs, regressions, reading, hedged,
        rolling, factors, distribution, spec_summary, null, null_summary, ablations,
        randoms, caveats, common,
    )
    print(f"\nWrote Phase 4 artifacts to {cfg.outputs_dir}")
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


def _cost_table(strategy, walk, monthly, cfg, absolute, risk_free) -> pd.DataFrame:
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
                "ann_gross": float(recosted.gross.mean() * 12),
                "ann_net": float(recosted.net.mean() * 12),
                **model.annualized_drag(recosted.monthly),
            }
        )
    return pd.DataFrame(rows)


def _print_costs(strategy, costs: pd.DataFrame) -> None:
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
    print(
        f"  gross {locked.ann_gross:+.4f}/yr -> net {locked.ann_net:+.4f}/yr"
    )
    print(
        f"  collateral interest EXCLUDED from the series (§9.3): "
        f"{locked.collateral_interest_annual_excluded:.4f}/yr — the Sharpe below "
        "does not subtract the risk-free rate again."
    )
    print("\n  §9.1 sweep:  " + "  ".join(
        f"c={row.trading_bp:g}bp -> {row.ann_net:+.4f}/yr" for _, row in costs.iterrows()
    ))


def _print_risk(regressions, reading, hedged, cfg) -> None:
    print("\n--- §10 beta/alpha decomposition ---")
    print(f"{'model':<28s} {'alpha/yr':>9s} {'95% CI':>20s} {'t(NW)':>7s} {'R2':>6s}")
    for fit in regressions:
        print(
            f"{fit.name:<28s} {fit.alpha_annual:>+9.4f} "
            f"[{fit.alpha_ci[0]:>+8.4f}, {fit.alpha_ci[1]:>+7.4f}] "
            f"{fit.alpha_t_newey_west:>+7.2f} {fit.r_squared:>6.3f}"
        )

    print(f"\n  {reading['alpha_statement']} (|t| {'>' if reading['alpha_distinguishable_from_zero'] else '<'} 2)")
    print(f"  {reading['beta_statement']}")

    def sharpe(series):
        return series.mean() / series.std(ddof=1) * np.sqrt(12)

    print(
        f"\n  §10.5 hedged variant over {hedged.months_hedged} months "
        f"(trailing {ROLLING_BETA_MONTHS}-month beta, mean {hedged.beta_used.mean():+.3f}): "
        f"Sharpe {sharpe(hedged.unhedged):+.3f} unhedged -> {sharpe(hedged.hedged):+.3f} hedged."
    )


def _print_concentration(strategy, cfg, risk_free) -> None:
    """§11.4: does a handful of months carry the result?"""
    from src.costs import excess_return

    returns = excess_return(strategy.net, strategy.return_basis, risk_free)
    ranked = returns.reindex(returns.abs().sort_values(ascending=False).index)
    top = ranked.head(5)

    def sharpe(series):
        return series.mean() / series.std(ddof=1) * np.sqrt(12)

    without_year = returns[returns.index.year != CRISIS_YEAR_PRETEST]

    print(f"\n--- §11.4 concentration ---")
    print("  five largest-magnitude months: " + ", ".join(
        f"{month.date()} {value:+.4f}" for month, value in top.items()
    ))
    print(
        f"  Sharpe {sharpe(returns):+.3f} on all {len(returns)} months, "
        f"{sharpe(returns.drop(top.index)):+.3f} without those five, "
        f"{sharpe(without_year):+.3f} excluding {CRISIS_YEAR_PRETEST}."
    )
    print(
        f"  median monthly {returns.median():+.5f} against mean {returns.mean():+.5f}. "
        f"Phase 5 asks the same question of 2020 (§11.4)."
    )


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
    """§12.1's artifact, produced by `scripts/run_selection_null.py`.

    Reused rather than recomputed because it is deterministic — draw `k` uses
    seed `k` — and takes ~16 minutes. A missing or short artifact is reported
    rather than silently skipped.
    """
    path = cfg.outputs_dir / "selection_null.csv"
    if not path.exists():
        print(
            f"\n--- §12.1 permutation null: NOT RUN ---\n"
            f"  {path.name} is absent. Run `python scripts/run_selection_null.py` "
            f"({SELECTION_NULL_DRAWS} draws, ~16 min)."
        )
        return pd.DataFrame(), {}

    null = pd.read_csv(path)
    observed = _observed_selection_sharpe(cfg)
    return null, selection_null_summary(null, observed)


def _observed_selection_sharpe(cfg) -> float:
    """The §7.4 winner's validation Sharpe, from Phase 3's own artifact."""
    selection = pd.read_csv(cfg.outputs_dir / "model_selection.csv")
    validation = selection[selection.period == "validation"]
    return float(validation.ann_sharpe.max())


def _print_selection_null(null: pd.DataFrame, summary: dict) -> None:
    if not summary:
        return
    print(f"\n--- §12.1 permutation null for the selection procedure ---")
    print(
        f"  {summary['n_draws']} draws. Under a true null of no timing skill anywhere in "
        "the grid, best-of-twelve produces:"
    )
    print(
        f"    median {summary['null_median']:+.3f}, p90 {summary['null_p90']:+.3f}, "
        f"p95 {summary['null_p95']:+.3f}, max {summary['null_max']:+.3f}"
    )
    print(
        f"  Observed selected Sharpe {summary['observed_max_sharpe']:+.3f} sits at the "
        f"{summary['observed_percentile']:.0%} percentile of that null "
        f"(empirical p = {summary['empirical_p_value']:.3f})."
    )
    print(
        f"  {summary['null_share_positive']:.0%} of null draws produce a positive "
        "best-of-twelve Sharpe — selecting the maximum of twelve noisy estimates is "
        "positive far more often than not, by construction."
    )
    if summary["n_draws"] != SELECTION_NULL_DRAWS:
        print(
            f"  WARNING: {summary['n_draws']} draws, not the pre-registered "
            f"{SELECTION_NULL_DRAWS}. Not the exhibit."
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
    cfg, built, strategy, aligned, summaries, costs, regressions, reading, hedged,
    rolling, factors, distribution, spec_summary, null, null_summary, ablations,
    randoms, caveats, common,
) -> None:
    out = cfg.outputs_dir
    tag = {"fit_period": "development_plus_validation", "phase": 4}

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
    ablations.assign(**tag).to_csv(out / "ablations.csv", index=False)
    distribution.assign(**tag).to_csv(out / "specification_distribution.csv", index=False)
    randoms.assign(**tag).to_csv(out / "random_ranking_distribution.csv", index=False)
    caveats.assign(**tag).to_csv(out / "locked_configuration_caveats.csv", index=False)

    provenance = {
        "phase": 4,
        "snapshots": built.sources,
        "panel": built.provenance(),
        "locked_configuration": {
            "name": LOCKED_SPEC.name,
            "window": str(LOCKED_SPEC.window),
            "model": LOCKED_SPEC.model,
            "momentum_lookback": LOCKED_SPEC.momentum_lookback,
            "breadth": LOCKED_BREADTH.name,
            "selected_in": "Phase 3, by the pre-registered §7.4 procedure",
            # v2.8 item 8: the caveats travel with the configuration, into every
            # provenance block and not only into the report that found them.
            "caveats": caveats.set_index("caveat")["statement"].to_dict(),
        },
        "evaluation": {
            "n_months": int(len(common)),
            "first_month": str(common.min().date()),
            "last_month": str(common.max().date()),
            "period": "development_plus_validation",
        },
        "costs": {
            "trading_bp": float(cfg.costs["trading_bp"]),
            "borrow_bp_per_year": float(cfg.costs["borrow_bp_per_year"]),
            "collateral_treatment": "excluded from the return series (§9.3)",
        },
        "risk_decomposition": reading,
        "specification_uncertainty": spec_summary,
        "selection_null": null_summary,
        "bootstrap": cfg.bootstrap,
        "touches_locked_test_window": {
            "any": False,
            "note": (
                "walk_forward stops at the pre-test boundary and raises if asked past it. "
                "Phase 4 adds no RUN_LOG.md entry."
            ),
        },
    }
    (out / "phase4_provenance.json").write_text(json.dumps(provenance, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
