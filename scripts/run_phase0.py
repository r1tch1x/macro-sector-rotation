"""Phase 0 — contemporaneous sensitivity model and §6.1 sign checks.

Validates the entire data pipeline against known economics before any
forecasting work exists (DESIGN.md §21). Estimates on the development period
1999-2010 only; the locked test window is not touched (§15, §16.3 as corrected
in v2.1).

    python scripts/run_phase0.py

Exits non-zero if a hard gate fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data_loader import load_snapshot
from src.data_validation import validate
from src.features import build_panel
from src.sensitivity_model import (
    benchmark_consistency,
    credit_robustness,
    evaluate_expected_signs,
    fit_sensitivity,
    hard_gate_passed,
)


def main() -> int:
    cfg = load_config()
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)

    prices, prices_path = load_snapshot("prices", cfg)
    macro, macro_path = load_snapshot("macro", cfg)
    sources = {"prices": prices_path.name, "macro": macro_path.name}
    print(f"Snapshots: {sources['prices']}, {sources['macro']}")

    panel = build_panel(prices, macro, cfg, sources)
    print(
        f"Panel: {len(panel.monthly)} months "
        f"{panel.monthly.index.min().date()} to {panel.monthly.index.max().date()}"
    )

    report = validate(panel, cfg)
    print("\n--- Validation (§4.4) ---")
    print(report.to_frame().to_string(index=False))
    if len(panel.exclusions):
        print(f"\n{len(panel.exclusions)} INCOMPLETE month/series pair(s) excluded per §4.3")

    # Two fits with distinct jobs (v2.4):
    #   descriptive — development only, so era-to-era regime differences stay visible
    #   gate        — development+validation, the widest window §15 permits before the
    #                 locked test, so a conventional p<0.05 can be demanded without
    #                 tuning the threshold to whatever the narrower window needs
    results = fit_sensitivity(panel.monthly, cfg, period_name=cfg.phase0_descriptive_period)
    print(
        f"\nDescriptive fit: period={results.period_name} "
        f"{results.period_start.date()} to {results.period_end.date()}, n={results.n_obs}"
    )

    gate_results = fit_sensitivity(panel.monthly, cfg, period_name=cfg.phase0_gate_period)
    print(
        f"Gate fit:        period={gate_results.period_name} "
        f"{gate_results.period_start.date()} to {gate_results.period_end.date()}, "
        f"n={gate_results.n_obs}"
    )

    checks = evaluate_expected_signs(gate_results)
    passed = hard_gate_passed(checks)
    _print_checks(checks)

    descriptive_checks = evaluate_expected_signs(results)
    print(f"\n--- Same checks on the descriptive window ({results.period_name}), for comparison ---")
    for _, row in descriptive_checks.iterrows():
        print(f"  [{row.tier}] {row.sector}/{row.feature}: {row.detail}")

    consistency = benchmark_consistency(results, cfg)
    print("\n--- Cross-sector alignment diagnostic (approximate; never asserted) ---")
    print(consistency.to_string(float_format=lambda v: f"{v:+.6f}"))

    robustness = credit_robustness(panel.monthly, cfg)
    _print_credit_robustness(robustness)

    _write_outputs(
        cfg, panel, report, results, gate_results, checks, consistency, robustness, sources
    )
    print(f"\nWrote artifacts to {cfg.outputs_dir}")

    if not passed:
        failed = checks[(checks.tier == "hard") & (~checks.passed)]
        print("\nHARD GATE FAILED — Phase 1 is blocked (§16.3):")
        for _, row in failed.iterrows():
            print(f"  {row.sector} on {row.feature}: {row.detail}")
        return 1

    print("\nHard gate passed. Phase 1 may proceed.")
    return 0


def _print_checks(checks: pd.DataFrame) -> None:
    columns = ["sector", "feature", "expected_sign", "beta_relative", "t_hc3", "partial_r2", "passed"]

    print("\n--- HARD GATE (§6.1; blocks Phase 1) ---")
    hard = checks[checks.tier == "hard"]
    for _, row in hard.iterrows():
        print(f"  {'PASS' if row.passed else 'FAIL'}  {row.sector}/{row.feature}: {row.detail}")

    print("\n--- SOFT CHECKS (reported only; never block) ---")
    soft = checks[checks.tier == "soft"]
    print(soft[columns].to_string(index=False))
    wrong = soft[~soft.passed]
    if len(wrong):
        print(
            f"  {len(wrong)} soft check(s) with unexpected sign — material for §17 "
            "limitations, not a pipeline bug:"
        )
        for _, row in wrong.iterrows():
            print(f"    {row.sector}/{row.feature}: {row.detail}")


def _print_credit_robustness(robustness: pd.DataFrame) -> None:
    """§4.2 robustness: does the alternative spread point the same way?"""
    if robustness.empty:
        print("\n--- Credit robustness: no alternative spread has enough overlap ---")
        return

    print("\n--- Credit robustness (§4.2, v2.3; descriptive only, short overlap) ---")
    for alternative, group in robustness.groupby("alternative"):
        agree = int(group.same_sign.sum())
        print(
            f"  {alternative}: n={group.n_obs.iloc[0]} months, "
            f"sign agreement {agree}/{len(group)} incl. benchmark"
        )
        for _, row in group.iterrows():
            flag = "  " if row.same_sign else " *"
            print(
                f"   {flag} {row.sector:4s} primary={row.beta_primary:+.6f} (t={row.t_primary:+5.2f})"
                f"   alt={row.beta_alternative:+.6f} (t={row.t_alternative:+5.2f})"
            )


def _tag(frame: pd.DataFrame, results) -> pd.DataFrame:
    """Stamp a fit's period onto its rows so the two windows are never conflated."""
    return frame.assign(fit_period=results.period_name, n_obs_window=results.n_obs)


def _write_outputs(
    cfg, panel, report, results, gate_results, checks, consistency, robustness, sources
) -> None:
    out = cfg.outputs_dir
    panel.monthly.to_parquet(cfg.processed_dir / f"panel_{sources['prices'][7:15]}.parquet")

    pd.concat(
        [_tag(results.coefficients, results), _tag(gate_results.coefficients, gate_results)]
    ).to_csv(out / "sensitivity_coefficients.csv", index=False)
    pd.concat(
        [_tag(results.fits, results), _tag(gate_results.fits, gate_results)]
    ).to_csv(out / "sensitivity_fit_summary.csv", index=False)
    pd.concat(
        [_tag(results.joint_tests, results), _tag(gate_results.joint_tests, gate_results)]
    ).to_csv(out / "sensitivity_joint_tests.csv", index=False)

    _tag(checks, gate_results).to_csv(out / "sensitivity_sign_checks.csv", index=False)
    robustness.to_csv(out / "credit_robustness.csv", index=False)
    consistency.to_csv(out / "sensitivity_benchmark_consistency.csv")
    report.to_frame().to_csv(out / "validation_report.csv", index=False)
    report.flags_frame().to_csv(out / "validation_flags.csv", index=False)
    panel.exclusions.to_csv(out / "incomplete_months.csv", index=False)

    provenance = {
        "phase": 0,
        "snapshots": sources,
        "descriptive_fit": {
            "period": results.period_name,
            "start": str(results.period_start.date()),
            "end": str(results.period_end.date()),
            "n_obs": results.n_obs,
        },
        "gate_fit": {
            "period": gate_results.period_name,
            "start": str(gate_results.period_start.date()),
            "end": str(gate_results.period_end.date()),
            "n_obs": gate_results.n_obs,
        },
        "features": results.features,
        "credit_spread": {
            "name": cfg.credit_primary.name,
            "definition": f"{cfg.credit_primary.long_leg} - {cfg.credit_primary.short_leg}",
        },
        "bootstrap": cfg.bootstrap,
        "hard_gate_passed": bool(hard_gate_passed(checks)),
        "panel_months": int(len(panel.monthly)),
        "usable_months": int(report.n_usable),
    }
    (out / "phase0_provenance.json").write_text(json.dumps(provenance, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
