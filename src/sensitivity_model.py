"""The Sensitivity Model — contemporaneous, no lag, no momentum (DESIGN.md §6.1).

    r_relative,i,t = a_i + b_i1*d2Y_t + b_i2*dSlope_t + b_i3*dCredit_t
                     + b_i4*OilRet_t + e_i,t

This answers "when rates/credit/oil move, how does each sector move *in that
same month*". It is not a forecast and must never drive the backtest; the
lagged Forecast Model of §6.2 lives in `forecast_model.py`.

Two things this module does that are easy to get wrong:

1. **Absolute coefficients are derived, not re-estimated.** Because
   `r_i = r_relative,i + r_SPY` and OLS is linear in the dependent variable,
   regressing SPY's own return on the same X over the same sample gives
   `beta_absolute = beta_relative + beta_SPY` exactly. One extra regression in
   total, not one per sector (v2.1).
2. **Coefficients are stored in raw units** — per basis point, per unit of oil
   return — because the Scenario Lab takes bp inputs. Standardized versions are
   stored alongside for the §18.3 contribution charts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import Config
from .features import is_momentum_column
from .metrics import bootstrap_ci, ols_coefficients

NEWEY_WEST_LAGS = 6

# §6.1 tiered pipeline checks (v2.1, re-pointed in v2.3). A hard-gate failure
# means the data pipeline is broken and blocks Phase 1. A soft-check failure is
# material for the §17 limitations section, never a build blocker.
#
# Two gate kinds:
#   "coefficient" — one coefficient, required sign and minimum |t| (HC3)
#   "joint"       — sign-constrained Wald test that several coefficients are
#                   jointly zero: every sign must match AND the joint test must
#                   reject at `max_p`
HARD_GATES = [
    {
        "kind": "coefficient",
        "sector": "XLE",
        "feature": "oil_ret",
        "sign": +1,
        "min_abs_t": 5.0,
        "rationale": "Energy company profits track oil directly",
    },
    {
        # v2.3: was a single |t| > 3 test on d_2y_bp. Utilities are long-duration
        # bond proxies, so their rate sensitivity runs mainly through the long
        # end: in the (d_2y_bp, d_slope_bp) basis, d_2y_bp is the parallel-shift
        # response and d_slope_bp is the 10y-only response. Testing either alone
        # splits one economic relationship across two coefficients. The joint
        # sign-constrained test asks the question that was actually intended:
        # "do utilities respond negatively to rates at all?"
        #
        # v2.4: threshold restored to a conventional 0.05. It was briefly 0.10,
        # which was the level the 143-month development window happened to need
        # — a threshold chosen after seeing the result, which is exactly what a
        # hard gate exists to prevent. The fix is a wider evaluation window
        # (1999-2015, per cfg.phase0_gate_period), not a looser bar.
        "kind": "joint",
        "sector": "XLU",
        "features": ["d_2y_bp", "d_slope_bp"],
        "signs": [-1, -1],
        "max_p": 0.05,
        "rationale": "Utilities are bond proxies; higher rates hurt, mainly via the long end",
    },
]

SOFT_CHECKS = [
    {"sector": "XLF", "feature": "d_slope_bp", "sign": +1,
     "rationale": "Banks borrow short and lend long"},
    {"sector": "XLF", "feature": "d_credit_bp", "sign": -1,
     "rationale": "Widening spreads signal loan losses"},
    {"sector": "XLK", "feature": "d_2y_bp", "sign": -1,
     "rationale": "Long-duration growth; higher discount rates hurt"},
]


def reject_momentum_features(features: list[str]) -> None:
    """Refuse any momentum column handed to a contemporaneous estimator (§6.1).

    The panel carries momentum for the Forecast Model (§5 Feature 5), so the
    separation cannot rest on absence. Every same-month estimator in this project
    — the whole-period fit, the Phase 2 rolling fit, anything added later —
    routes through here rather than trusting `config.yaml`, because a scenario
    answered with a momentum term is not answering "what if rates move now".
    """
    contaminated = [f for f in features if is_momentum_column(f)]
    if contaminated:
        raise ValueError(
            f"The Sensitivity Model was handed momentum feature(s) {contaminated}. "
            "It is contemporaneous by construction and takes no lagged or momentum "
            "term (DESIGN.md §6.1); those belong to forecast_model.py."
        )


@dataclass
class SensitivityResults:
    """Per-sector contemporaneous sensitivities and their fit diagnostics."""

    coefficients: pd.DataFrame
    fits: pd.DataFrame
    joint_tests: pd.DataFrame
    benchmark_betas: pd.Series
    features: list[str]
    period_name: str
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    n_obs: int

    def beta(self, sector: str, feature: str, kind: str = "beta_relative") -> float:
        row = self.coefficients
        match = row[(row.sector == sector) & (row.feature == feature)]
        if match.empty:
            raise KeyError(f"No coefficient for {sector} / {feature}.")
        return float(match.iloc[0][kind])


def fit_sensitivity(
    monthly: pd.DataFrame,
    cfg: Config,
    period_name: str | None = None,
    n_boot: int | None = None,
) -> SensitivityResults:
    """Fit §6.1 for every sector over a named period.

    Defaults to `phase0_descriptive_period` (development, 1999-2010), which is
    the Phase 0 reporting fit. The hard gates are evaluated on
    `phase0_gate_period` and the Scenario Lab uses `scenario_lab_period` — both
    1999-2015 per §15/v2.2/v2.4. Nothing here may touch the locked test window
    until Phase 5.
    """
    period_name = period_name or cfg.phase0_descriptive_period
    start, end = cfg.period_bounds(period_name)
    features = list(cfg.sensitivity_features)

    reject_momentum_features(features)

    columns = features + [f"rrel_{s}" for s in cfg.sectors] + [f"r_{cfg.benchmark}"]
    window = monthly.loc[start:end, columns].dropna()
    if window.empty:
        raise ValueError(f"No complete observations in period {period_name} ({start.date()}–{end.date()}).")

    x = sm.add_constant(window[features], has_constant="add")
    n_boot = n_boot if n_boot is not None else int(cfg.bootstrap["n_boot"])

    # The single benchmark regression that makes absolute betas exact.
    benchmark_fit = sm.OLS(window[f"r_{cfg.benchmark}"], x).fit(cov_type="HC3")
    benchmark_betas = benchmark_fit.params[features]

    mu = window[features].mean()
    sigma = window[features].std(ddof=1)

    coefficient_rows: list[dict] = []
    fit_rows: list[dict] = []
    joint_rows: list[dict] = []

    for sector in cfg.sectors:
        y = window[f"rrel_{sector}"]
        hc3 = sm.OLS(y, x).fit(cov_type="HC3")
        nw = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": NEWEY_WEST_LAGS})

        ci = bootstrap_ci(
            pd.concat([y, window[features]], axis=1),
            ols_coefficients,
            n_boot=n_boot,
            block_len=int(cfg.bootstrap["block_len"]),
            alpha=float(cfg.bootstrap["alpha"]),
            seed=int(cfg.bootstrap["seed"]),
        )
        partial = _partial_r2(y, x, features)

        for gate in HARD_GATES:
            if gate["kind"] == "joint" and gate["sector"] == sector:
                joint_rows.append(_joint_wald(hc3, sector, gate))

        fit_rows.append(
            {
                "sector": sector,
                "n_obs": int(hc3.nobs),
                "alpha_monthly": float(hc3.params["const"]),
                "alpha_t_hc3": float(hc3.tvalues["const"]),
                "r2": float(hc3.rsquared),
                "adj_r2": float(hc3.rsquared_adj),
                "resid_vol_monthly": float(np.std(hc3.resid, ddof=len(hc3.params))),
            }
        )

        for position, feature in enumerate(features, start=1):
            beta_relative = float(hc3.params[feature])
            beta_benchmark = float(benchmark_betas[feature])
            coefficient_rows.append(
                {
                    "sector": sector,
                    "feature": feature,
                    "beta_relative": beta_relative,
                    "beta_benchmark": beta_benchmark,
                    "beta_absolute": beta_relative + beta_benchmark,
                    "se_hc3": float(hc3.bse[feature]),
                    "t_hc3": float(hc3.tvalues[feature]),
                    "p_hc3": float(hc3.pvalues[feature]),
                    "se_nw": float(nw.bse[feature]),
                    "t_nw": float(nw.tvalues[feature]),
                    "ci_lower": float(ci.lower[position]),
                    "ci_upper": float(ci.upper[position]),
                    "beta_standardized": beta_relative * float(sigma[feature]),
                    "feature_mean": float(mu[feature]),
                    "feature_sd": float(sigma[feature]),
                    "partial_r2": partial[feature],
                }
            )

    return SensitivityResults(
        coefficients=pd.DataFrame(coefficient_rows),
        fits=pd.DataFrame(fit_rows),
        joint_tests=pd.DataFrame(joint_rows),
        benchmark_betas=benchmark_betas,
        features=features,
        period_name=period_name,
        period_start=window.index.min(),
        period_end=window.index.max(),
        n_obs=len(window),
    )


def _joint_wald(fit, sector: str, gate: dict) -> dict:
    """Sign-constrained joint test that `gate['features']` are all zero.

    Two conditions must both hold for the gate to pass: every coefficient
    carries its expected sign, and the HC3 Wald test rejects the joint null at
    `max_p`. The sign constraint matters — an F-test is two-sided, so without it
    a sector responding strongly in the *wrong* direction would pass.
    """
    hypothesis = ", ".join(f"{feature} = 0" for feature in gate["features"])
    test = fit.f_test(hypothesis)

    signs_ok = all(
        np.sign(fit.params[feature]) == sign
        for feature, sign in zip(gate["features"], gate["signs"])
    )
    return {
        "sector": sector,
        "features": "+".join(gate["features"]),
        "f_stat": float(np.squeeze(test.fvalue)),
        "p_value": float(np.squeeze(test.pvalue)),
        "df_num": int(np.squeeze(test.df_num)),
        "signs_as_expected": bool(signs_ok),
        **{f"beta_{feature}": float(fit.params[feature]) for feature in gate["features"]},
        **{f"t_{feature}": float(fit.tvalues[feature]) for feature in gate["features"]},
    }


def _partial_r2(y: pd.Series, x: pd.DataFrame, features: list[str]) -> dict[str, float]:
    """Share of residual variance each feature explains, given the others.

    `(RSS_without_j - RSS_full) / RSS_without_j`. This is what §20 means when it
    quotes an R² "for XLE on oil" — the incremental contribution of that one
    feature, not the whole model's R².
    """
    rss_full = float(sm.OLS(y, x).fit().ssr)
    partial = {}
    for feature in features:
        reduced = x.drop(columns=[feature])
        rss_reduced = float(sm.OLS(y, reduced).fit().ssr)
        partial[feature] = (rss_reduced - rss_full) / rss_reduced if rss_reduced > 0 else np.nan
    return partial


def evaluate_expected_signs(results: SensitivityResults) -> pd.DataFrame:
    """Run the §6.1 tiered checks against a fitted model.

    Returns one row per check with `tier`, `passed`, and the observed numbers.
    Callers decide what to do: the hard tier blocks Phase 1, the soft tier is
    reported and never blocks.
    """
    rows = [_evaluate_hard(results, gate) for gate in HARD_GATES]
    rows += [_evaluate_soft(results, check) for check in SOFT_CHECKS]
    return pd.DataFrame(rows)


def _evaluate_hard(results: SensitivityResults, gate: dict) -> dict:
    if gate["kind"] == "joint":
        match = results.joint_tests[
            (results.joint_tests.sector == gate["sector"])
            & (results.joint_tests.features == "+".join(gate["features"]))
        ]
        if match.empty:
            return {"tier": "hard", "sector": gate["sector"],
                    "feature": "+".join(gate["features"]), "passed": False,
                    "detail": "joint test not computed", "rationale": gate["rationale"]}

        row = match.iloc[0]
        passed = bool(row.signs_as_expected and row.p_value < gate["max_p"])
        expected = "".join("+" if s > 0 else "-" for s in gate["signs"])
        return {
            "tier": "hard",
            "sector": gate["sector"],
            "feature": "+".join(gate["features"]),
            "expected_sign": expected,
            "f_stat": float(row.f_stat),
            "p_value": float(row.p_value),
            "signs_as_expected": bool(row.signs_as_expected),
            "passed": passed,
            "detail": (
                f"F={row.f_stat:.3f}, p={row.p_value:.4f} "
                f"(need p<{gate['max_p']:.2f} and signs {expected}); "
                + ", ".join(
                    f"t({f})={row[f't_{f}']:+.2f}" for f in gate["features"]
                )
            ),
            "rationale": gate["rationale"],
        }

    match = results.coefficients[
        (results.coefficients.sector == gate["sector"])
        & (results.coefficients.feature == gate["feature"])
    ]
    if match.empty:
        return {"tier": "hard", "sector": gate["sector"], "feature": gate["feature"],
                "passed": False, "detail": "coefficient not estimated",
                "rationale": gate["rationale"]}

    row = match.iloc[0]
    sign_ok = np.sign(row.beta_relative) == gate["sign"]
    passed = bool(sign_ok and abs(row.t_hc3) >= gate["min_abs_t"])
    return {
        "tier": "hard",
        "sector": gate["sector"],
        "feature": gate["feature"],
        "expected_sign": "+" if gate["sign"] > 0 else "-",
        "beta_relative": float(row.beta_relative),
        "t_hc3": float(row.t_hc3),
        "ci_lower": float(row.ci_lower),
        "ci_upper": float(row.ci_upper),
        "partial_r2": float(row.partial_r2),
        "passed": passed,
        "detail": (
            f"beta={row.beta_relative:+.6g}, t(HC3)={row.t_hc3:+.2f} "
            f"(need sign {'+' if gate['sign'] > 0 else '-'}, |t|>{gate['min_abs_t']:.0f})"
        ),
        "rationale": gate["rationale"],
    }


def _evaluate_soft(results: SensitivityResults, check: dict) -> dict:
    match = results.coefficients[
        (results.coefficients.sector == check["sector"])
        & (results.coefficients.feature == check["feature"])
    ]
    if match.empty:
        return {"tier": "soft", "sector": check["sector"], "feature": check["feature"],
                "passed": False, "detail": "coefficient not estimated",
                "rationale": check["rationale"]}

    row = match.iloc[0]
    return {
        "tier": "soft",
        "sector": check["sector"],
        "feature": check["feature"],
        "expected_sign": "+" if check["sign"] > 0 else "-",
        "beta_relative": float(row.beta_relative),
        "t_hc3": float(row.t_hc3),
        "ci_lower": float(row.ci_lower),
        "ci_upper": float(row.ci_upper),
        "partial_r2": float(row.partial_r2),
        "passed": bool(np.sign(row.beta_relative) == check["sign"]),
        "detail": f"beta={row.beta_relative:+.6g}, t(HC3)={row.t_hc3:+.2f}",
        "rationale": check["rationale"],
    }


def hard_gate_passed(checks: pd.DataFrame) -> bool:
    """True when every hard-tier check passes. Soft checks are ignored by design."""
    hard = checks[checks.tier == "hard"]
    return bool(hard.passed.all()) and not hard.empty


def credit_robustness(monthly: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Compare credit coefficients under the primary and alternative spreads (§4.2, v2.3).

    The specified HY OAS series exists only for a rolling ~3-year FRED window, so
    this can only run on the overlap. Interpret accordingly: ~36 months is far
    too few to settle the question, and the overlap sits inside the locked test
    window, so this is descriptive only and is logged in RUN_LOG.md.
    """
    alternatives = [
        f"d_credit_{spec.name}_bp"
        for spec in cfg.credit_robustness
        if f"d_credit_{spec.name}_bp" in monthly.columns
    ]
    if not alternatives:
        return pd.DataFrame()

    base = [f for f in cfg.sensitivity_features if f != "d_credit_bp"]
    rows = []

    for alternative in alternatives:
        overlap = monthly[["d_credit_bp", alternative]].dropna().index
        if len(overlap) < 24:
            continue
        window = slice(overlap.min(), overlap.max())

        for sector in [*cfg.sectors, cfg.benchmark]:
            target = f"rrel_{sector}" if sector != cfg.benchmark else f"r_{cfg.benchmark}"
            row = {"alternative": alternative, "sector": sector, "n_obs": len(overlap)}

            for label, credit in (("primary", "d_credit_bp"), ("alternative", alternative)):
                data = pd.concat([monthly[target], monthly[base + [credit]]], axis=1).loc[window].dropna()
                fit = sm.OLS(data[target], sm.add_constant(data[base + [credit]])).fit(cov_type="HC3")
                row[f"beta_{label}"] = float(fit.params[credit])
                row[f"t_{label}"] = float(fit.tvalues[credit])

            row["same_sign"] = bool(np.sign(row["beta_primary"]) == np.sign(row["beta_alternative"]))
            rows.append(row)

    return pd.DataFrame(rows)


def benchmark_consistency(results: SensitivityResults, cfg: Config) -> pd.DataFrame:
    """Approximate cross-sector alignment diagnostic (§3, v2.1).

    Equal-weighted relative betas should sit near zero if the sectors roughly
    span the benchmark. They do not span it exactly — XLRE and XLC are excluded
    — so a non-zero total is expected and this is **logged, never asserted**. It
    only flags an alignment bug when the totals are wildly off.
    """
    pivot = results.coefficients.pivot(index="feature", columns="sector", values="beta_relative")
    return pd.DataFrame(
        {
            "mean_relative_beta": pivot.mean(axis=1),
            "max_abs_relative_beta": pivot.abs().max(axis=1),
            "benchmark_beta": results.benchmark_betas,
        }
    )
