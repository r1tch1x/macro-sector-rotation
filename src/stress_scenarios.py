"""Named historical stress episodes (DESIGN.md §13.2).

Five episodes preloaded as Scenario Lab presets. Each one supplies three things:

1. **What the macro variables actually did** — the cumulative factor move over
   the episode, in the same units the Scenario Lab sliders take.
2. **What the Sensitivity Model says should have happened** — those moves pushed
   through the §6.1 coefficients fit on 1999–2015.
3. **What actually happened** — realized relative sector returns over the same
   months, and the rank correlation between the two.

Item 3 is the point: four of the five episodes lie outside the coefficients' fit
window, so agreement there is a genuine out-of-sample check on the Sensitivity
Model rather than a restatement of its own fit.

**Which is exactly why item 3 is gated** (§15). Four episodes — Q4 2018, COVID,
the 2022 hiking cycle, and the 2023 banking stress — sit inside the locked test
window, which §15 reserves for a single evaluation in Phase 5. Realized sector
returns during those months are precisely the kind of outcome data that rule
protects. So `realized_rotation` refuses them unless a caller explicitly opts
in, and Phase 2 does not: those rows carry `realized_status = "pending_phase5"`
with empty realized columns. The taper tantrum (May–June 2013) lies inside the
validation period and is computed now, which exercises the whole comparison path
on real data.

The **factor moves** for all five are computed now, including the post-2015
ones. A yield curve move contains no information about which sector outperformed
— it is the input side of the scenario, and the Scenario Lab needs the presets
to be usable. That read of test-window macro is disclosed in `RUN_LOG.md`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .sensitivity_model import SensitivityResults

# §13.2. Windows are inclusive of both endpoint months and are stated as
# month-end labels, matching the panel index.
STRESS_SCENARIOS = [
    {
        "name": "taper_tantrum",
        "label": "Taper Tantrum",
        "start": pd.Timestamp("2013-05-31"),
        "end": pd.Timestamp("2013-06-30"),
        "character": "Sharp rate rise, curve steepening",
    },
    {
        "name": "q4_2018_selloff",
        "label": "Q4 2018 Selloff",
        "start": pd.Timestamp("2018-10-31"),
        "end": pd.Timestamp("2018-12-31"),
        "character": "Credit widening, equity drawdown",
    },
    {
        "name": "covid_crash",
        "label": "COVID Crash",
        "start": pd.Timestamp("2020-03-31"),
        "end": pd.Timestamp("2020-03-31"),
        "character": "Extreme credit widening, oil collapse, rate collapse",
    },
    {
        "name": "hiking_cycle_2022",
        "label": "2022 Hiking Cycle",
        "start": pd.Timestamp("2022-01-31"),
        "end": pd.Timestamp("2022-10-31"),
        "character": "Large rate rise, aggressive flattening",
    },
    {
        "name": "banking_stress_2023",
        "label": "2023 Banking Stress",
        "start": pd.Timestamp("2023-03-31"),
        "end": pd.Timestamp("2023-03-31"),
        "character": "Rate collapse, credit widening, sector-specific",
    },
]

# Features that accumulate additively (basis-point changes) versus
# multiplicatively (returns). Getting this backwards silently understates a
# multi-month oil move, so the two are named rather than inferred.
ADDITIVE_FEATURES = ("d_2y_bp", "d_slope_bp", "d_credit_bp")
COMPOUNDING_FEATURES = ("oil_ret",)


def scenarios_frame() -> pd.DataFrame:
    """`STRESS_SCENARIOS` as a table."""
    return pd.DataFrame(STRESS_SCENARIOS)


def scenario_factor_moves(monthly: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Cumulative macro move over each episode, in Scenario Lab input units.

    Basis-point features are summed, because each month's value is already a
    change and consecutive changes add to the change across the span. The oil
    return compounds, because returns do — summing a −20% and a −40% month gives
    −60% where the truth is −52%.

    A scenario whose months are not all present in the panel is returned with
    `complete = False` and `NaN` moves rather than a partial total, so a preset
    can never be built from half an episode.
    """
    features = list(cfg.sensitivity_features)
    rows = []

    for scenario in STRESS_SCENARIOS:
        window = monthly.loc[scenario["start"] : scenario["end"], features]
        expected = pd.date_range(scenario["start"], scenario["end"], freq="ME")
        complete = len(window) == len(expected) and not window.isna().any().any()

        row = {
            "scenario": scenario["name"],
            "label": scenario["label"],
            "character": scenario["character"],
            "start": scenario["start"],
            "end": scenario["end"],
            "n_months": len(window),
            "n_months_expected": len(expected),
            "complete": bool(complete),
        }
        for feature in features:
            if not complete:
                row[feature] = np.nan
            elif feature in COMPOUNDING_FEATURES:
                row[feature] = float(np.prod(1.0 + window[feature].to_numpy()) - 1.0)
            else:
                row[feature] = float(window[feature].sum())
        rows.append(row)

    return pd.DataFrame(rows)


def predicted_rotation(
    moves: pd.DataFrame, results: SensitivityResults, cfg: Config
) -> pd.DataFrame:
    """Push each scenario's factor moves through the §6.1 coefficients.

    Two predictions per sector, and the difference between them matters:

    - `predicted_relative_shock = sum_j beta_relative,i,j * move_j` — the pure
      response to the shock, which is what a scenario asks about.
    - `predicted_relative_total` adds `n_months * alpha_i`, the sector's
      unconditional drift over the fit window. Included because §18.3 decomposes
      `y_hat = alpha + sum(contributions)` and a reader comparing against a
      realized return is comparing against something that contains drift.

    Ranking uses the shock component. Drift is a property of the fit window, not
    of the scenario, and carrying it into the ranking would let 1999–2015 average
    performance decide which sector a rate shock favours.

    Absolute predictions use `beta_absolute = beta_relative + beta_SPY` (§6.1,
    v2.1), so the market's own response is visible next to the sector's.
    """
    features = list(results.features)
    coefficients = results.coefficients.set_index(["sector", "feature"])
    alphas = results.fits.set_index("sector")["alpha_monthly"]

    rows = []
    for _, scenario in moves.iterrows():
        shock = {f: scenario[f] for f in features}

        for sector in cfg.sectors:
            contributions = {
                f: float(coefficients.loc[(sector, f), "beta_relative"]) * shock[f]
                for f in features
            }
            absolute = sum(
                float(coefficients.loc[(sector, f), "beta_absolute"]) * shock[f]
                for f in features
            )
            relative = sum(contributions.values())

            rows.append(
                {
                    "scenario": scenario["scenario"],
                    "label": scenario["label"],
                    "sector": sector,
                    "predicted_relative_shock": relative,
                    "predicted_relative_total": relative
                    + int(scenario["n_months"]) * float(alphas[sector]),
                    "predicted_absolute_shock": absolute,
                    **{f"contribution_{f}": v for f, v in contributions.items()},
                }
            )

    frame = pd.DataFrame(rows)
    frame["predicted_rank"] = (
        frame.groupby("scenario")["predicted_relative_shock"]
        .rank(ascending=False, method="average")
    )

    # §13.2 calls the predicted-vs-realized comparison an out-of-sample check on
    # the Sensitivity Model. That is only true of episodes outside the window the
    # coefficients were fit on, and the taper tantrum is not one of them. Carry
    # the distinction in the data so no reader has to work it out from dates.
    spans = {s["name"]: (s["start"], s["end"]) for s in STRESS_SCENARIOS}
    frame["episode_in_fit_window"] = frame.scenario.map(
        lambda name: bool(
            results.period_start <= spans[name][0] and spans[name][1] <= results.period_end
        )
    )
    return frame.assign(
        coefficient_fit_period=results.period_name,
        coefficient_n_obs=results.n_obs,
    )


def realized_rotation(
    monthly: pd.DataFrame, cfg: Config, allow_test_window: bool = False
) -> pd.DataFrame:
    """Compounded relative sector return over each episode.

    Relative return is a **difference of compounded totals**, matching §5's
    momentum definition:

        compound(1 + r_i) - compound(1 + r_SPY)

    Summing monthly relative returns is a different and wrong quantity over a
    multi-month span, and the two agree closely enough over short windows to
    hide the error.

    `allow_test_window` gates episodes that end after the pre-test boundary.
    Default `False`, so Phase 2 gets the taper tantrum and marks the other four
    `pending_phase5` (§15). Phase 5 passes `True` and records the run in
    `RUN_LOG.md`.
    """
    _, pretest_end = cfg.period_bounds("development_plus_validation")
    tickers = [*cfg.sectors, cfg.benchmark]
    rows = []

    for scenario in STRESS_SCENARIOS:
        in_test_window = scenario["end"] > pretest_end
        window = monthly.loc[scenario["start"] : scenario["end"], [f"r_{t}" for t in tickers]]
        expected = pd.date_range(scenario["start"], scenario["end"], freq="ME")

        if in_test_window and not allow_test_window:
            status = "pending_phase5"
        elif len(window) != len(expected) or window.isna().any().any():
            status = "incomplete_data"
        else:
            status = "computed"

        compounded = (
            {t: float(np.prod(1.0 + window[f"r_{t}"].to_numpy())) for t in tickers}
            if status == "computed"
            else {t: np.nan for t in tickers}
        )

        for sector in cfg.sectors:
            rows.append(
                {
                    "scenario": scenario["name"],
                    "label": scenario["label"],
                    "sector": sector,
                    "realized_status": status,
                    "in_locked_test_window": bool(in_test_window),
                    "realized_relative": compounded[sector] - compounded[cfg.benchmark],
                    "realized_absolute": compounded[sector] - 1.0,
                    "realized_benchmark": compounded[cfg.benchmark] - 1.0,
                }
            )

    frame = pd.DataFrame(rows)
    frame["realized_rank"] = (
        frame.groupby("scenario")["realized_relative"].rank(ascending=False, method="average")
    )
    return frame


def scenario_comparison(predicted: pd.DataFrame, realized: pd.DataFrame) -> pd.DataFrame:
    """Predicted against realized rotation, one row per scenario (§13.2).

    Spearman rank correlation across the nine sectors, plus the count of sectors
    whose predicted and realized relative returns share a sign. Nine sectors is a
    small cross-section — a rank correlation on nine items has a standard error
    near 0.35 — so a single episode's agreement is weak evidence and the pattern
    across episodes is what carries weight.

    Scenarios whose realized side is withheld under §15 keep their row with
    `NaN` statistics and their `realized_status`, so a deferred check is visible
    rather than absent.
    """
    merged = predicted.merge(realized, on=["scenario", "label", "sector"], how="inner")
    rows = []

    for scenario, group in merged.groupby("scenario", sort=False):
        status = group.realized_status.iloc[0]
        usable = group.dropna(subset=["predicted_relative_shock", "realized_relative"])

        if status != "computed" or len(usable) < 3:
            rho, p_value, agreement = np.nan, np.nan, np.nan
        else:
            rho, p_value = stats.spearmanr(
                usable.predicted_relative_shock, usable.realized_relative
            )
            agreement = float(
                np.mean(
                    np.sign(usable.predicted_relative_shock)
                    == np.sign(usable.realized_relative)
                )
            )

        rows.append(
            {
                "scenario": scenario,
                "label": group.label.iloc[0],
                "realized_status": status,
                "in_locked_test_window": bool(group.in_locked_test_window.iloc[0]),
                "n_sectors": len(usable),
                "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                "spearman_p": float(p_value) if np.isfinite(p_value) else np.nan,
                "sign_agreement": agreement,
                "coefficient_fit_period": group.coefficient_fit_period.iloc[0],
                "episode_in_fit_window": bool(group.episode_in_fit_window.iloc[0]),
                "check_is_out_of_sample": not bool(group.episode_in_fit_window.iloc[0]),
            }
        )

    return pd.DataFrame(rows)
