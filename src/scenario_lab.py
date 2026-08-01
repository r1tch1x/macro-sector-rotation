"""The Scenario Lab's forward pass through stored §6.1 coefficients (§18.1, §18.2).

§18.1 permits the application exactly one computation on interaction:

> Scenario Lab performs a **single forward pass** through stored coefficients —
> fast enough for real-time interaction.

That forward pass is here rather than in `app.py`, because §18.1's other rule is
that model logic lives in `src/` and the browser never contains it. What the app
does is read a slider, call `apply_shock`, and draw the result.

**This module reads the Sensitivity Model and nothing else.** It loads
`outputs/scenario_lab_coefficients.csv` — the Phase 2 artifact tagged
`purpose = scenario_lab`, fit on 1999-2015 per §15 — and refuses to load anything
carrying a momentum feature. That refusal is CLAUDE.md's central rule made
executable: a contemporaneous "what if rates move now" question must never be
answered with Forecast Model coefficients, and the failure mode worth defending
against is not a developer typing the wrong number but a later refactor pointing
this loader at `outputs/coefficient_history.csv` because both files have a
`sector`/`feature`/`beta` shape.

**Why there is no momentum control.** §18.2's Page 2 description lists
"momentum controls (current / zero / custom)" alongside the macro sliders. That
sentence contradicts §6.1, §6.3 and CLAUDE.md, all of which state that the
Sensitivity Model has no momentum feature and that the two models' inputs are
never mixed. The narrower, thrice-stated rule wins; DESIGN.md v2.10 amends
§18.2. A momentum slider on this page would have no coefficient to multiply
against, and wiring one to the Forecast Model's momentum beta is the specific
error the architecture exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# §6.1's feature set, in the order the contribution charts read left to right.
# Deliberately a module constant and not a `config.yaml` read: this module is a
# consumer of a fitted artifact, and the artifact's own `feature` column is the
# authority. The constant is here to *check* against, not to define.
SCENARIO_FEATURES = ("d_2y_bp", "d_slope_bp", "d_credit_bp", "oil_ret")

# Anything matching this is a Forecast Model feature and must never appear in a
# Scenario Lab artifact (§6.1, CLAUDE.md).
FORBIDDEN_FEATURE_SUBSTRING = "mom"

FEATURE_LABELS = {
    "d_2y_bp": "2-year yield change",
    "d_slope_bp": "Curve slope change (10y − 2y)",
    "d_credit_bp": "Credit spread change (Baa − Aaa)",
    "oil_ret": "Oil return",
}

FEATURE_UNITS = {
    "d_2y_bp": "bp",
    "d_slope_bp": "bp",
    "d_credit_bp": "bp",
    "oil_ret": "return",
}


@dataclass(frozen=True)
class Shock:
    """One scenario, in the units a user types.

    The sliders are Δ2Y and Δ10Y because those are the two quantities a markets
    reader has a feel for; §5's regression basis is (Δ2Y, ΔSlope). The conversion
    is exact and lives in one place so the displayed slope and the slope fed to
    the coefficients cannot drift apart:

        ΔSlope = Δ10Y − Δ2Y

    In this basis Δ2Y is the **parallel-shift** response and ΔSlope is the
    **10-year-only** response — the reading §6.1's XLU gate depends on, and the
    reason the app displays the derived slope rather than hiding it.
    """

    d_2y_bp: float = 0.0
    d_10y_bp: float = 0.0
    d_credit_bp: float = 0.0
    oil_ret: float = 0.0

    @property
    def d_slope_bp(self) -> float:
        return self.d_10y_bp - self.d_2y_bp

    @property
    def is_baseline(self) -> bool:
        """Whether every input is zero — the no-shock case the app diffs against."""
        return not any(
            abs(v) > 0 for v in (self.d_2y_bp, self.d_10y_bp, self.d_credit_bp, self.oil_ret)
        )

    def as_features(self) -> dict[str, float]:
        """The shock in §6.1's regression basis, keyed by feature name."""
        return {
            "d_2y_bp": float(self.d_2y_bp),
            "d_slope_bp": float(self.d_slope_bp),
            "d_credit_bp": float(self.d_credit_bp),
            "oil_ret": float(self.oil_ret),
        }

    @classmethod
    def from_features(cls, features: dict[str, float]) -> "Shock":
        """Rebuild a `Shock` from §6.1-basis features — the §13.2 preset path.

        `stress_scenario_moves.csv` stores episodes in the regression basis, so
        the inverse conversion `Δ10Y = Δ2Y + ΔSlope` happens here rather than at
        every call site that loads a preset.
        """
        d_2y = float(features.get("d_2y_bp", 0.0))
        d_slope = float(features.get("d_slope_bp", 0.0))
        return cls(
            d_2y_bp=d_2y,
            d_10y_bp=d_2y + d_slope,
            d_credit_bp=float(features.get("d_credit_bp", 0.0)),
            oil_ret=float(features.get("oil_ret", 0.0)),
        )


@dataclass(frozen=True)
class ScenarioCoefficients:
    """The stored §6.1 fit the Scenario Lab serves, with its provenance attached.

    Provenance travels with the numbers because every claim the page makes is
    conditional on it: these are 1999-2015 coefficients (§15), they are averages
    over regimes that disagree (§17.3), and 32 of 36 sector × feature paths change
    sign somewhere inside the fit window. A page that showed the point estimate
    without the window would be making a stronger claim than the fit supports.
    """

    coefficients: pd.DataFrame
    fits: pd.DataFrame
    features: list[str]
    sectors: list[str]
    fit_period: str
    n_obs: int

    def beta(self, sector: str, feature: str, kind: str = "beta_relative") -> float:
        row = self.coefficients
        match = row[(row.sector == sector) & (row.feature == feature)]
        if match.empty:
            raise KeyError(f"No {kind} for {sector} / {feature} in the Scenario Lab artifact.")
        return float(match.iloc[0][kind])


def load_scenario_coefficients(outputs_dir: str | Path) -> ScenarioCoefficients:
    """Load the Phase 2 Scenario Lab artifact, refusing anything else.

    Four checks, each guarding a way the wrong file could arrive here:

    1. `purpose == "scenario_lab"` — the file is the one §19 designates for the
       application, not Phase 0's `sensitivity_coefficients.csv`, which carries
       two `fit_period` tags in one table and would silently serve whichever
       sorted first.
    2. No feature name contains "mom" — the Forecast Model tripwire (§6.1).
    3. The feature set is exactly §6.1's four.
    4. Every sector × feature cell is present, so a partial artifact fails at
       load rather than producing a scenario with a silently missing channel.
    """
    outputs_dir = Path(outputs_dir)
    coefficients = pd.read_csv(outputs_dir / "scenario_lab_coefficients.csv")
    fits = pd.read_csv(outputs_dir / "scenario_lab_fit_summary.csv")

    purposes = set(coefficients["purpose"].unique())
    if purposes != {"scenario_lab"}:
        raise ValueError(
            f"scenario_lab_coefficients.csv carries purpose(s) {sorted(purposes)}; the "
            "Scenario Lab serves only rows tagged 'scenario_lab' (§19). Loading a mixed "
            "or mistagged artifact is how a Phase 0 descriptive fit reaches the page."
        )

    features = list(dict.fromkeys(coefficients["feature"]))
    contaminated = [f for f in features if FORBIDDEN_FEATURE_SUBSTRING in f.lower()]
    if contaminated:
        raise ValueError(
            f"Scenario Lab artifact contains momentum feature(s) {contaminated}. The "
            "Sensitivity Model is contemporaneous and has no momentum term (§6.1); this "
            "file is a Forecast Model artifact and must not drive the Scenario Lab."
        )
    if set(features) != set(SCENARIO_FEATURES):
        raise ValueError(
            f"Scenario Lab artifact has features {sorted(features)}, expected "
            f"{sorted(SCENARIO_FEATURES)} (§6.1)."
        )

    # Completeness is checked per sector rather than by a row count. A row count
    # is self-consistent under the failure it is meant to catch: drop every row
    # for one sector and both the count and the expectation fall by four, so the
    # artifact validates while the Scenario Lab has lost a sector entirely.
    sectors = list(dict.fromkeys(coefficients["sector"]))
    present = coefficients.groupby("sector")["feature"].agg(set)
    incomplete = {
        sector: sorted(set(SCENARIO_FEATURES) - features)
        for sector, features in present.items()
        if set(SCENARIO_FEATURES) - features
    }
    if incomplete:
        raise ValueError(
            f"Scenario Lab artifact is missing coefficients: {incomplete}. A scenario built "
            "from a partial artifact silently drops a channel."
        )
    if len(coefficients) != len(sectors) * len(SCENARIO_FEATURES):
        raise ValueError(
            f"Scenario Lab artifact has {len(coefficients)} rows for {len(sectors)} sectors × "
            f"{len(SCENARIO_FEATURES)} features — duplicated sector/feature cells."
        )

    fit_sectors = list(dict.fromkeys(fits["sector"]))
    if set(fit_sectors) != set(sectors):
        raise ValueError(
            f"Coefficient and fit-summary artifacts disagree on sectors: "
            f"{sorted(set(sectors) ^ set(fit_sectors))} appear in one but not the other."
        )

    fit_periods = set(coefficients["fit_period"].unique())
    if len(fit_periods) != 1:
        raise ValueError(f"Scenario Lab artifact spans several fit periods: {sorted(fit_periods)}.")

    return ScenarioCoefficients(
        coefficients=coefficients,
        fits=fits,
        features=list(SCENARIO_FEATURES),
        sectors=sectors,
        fit_period=fit_periods.pop(),
        n_obs=int(coefficients["n_obs_window"].iloc[0]),
    )


def apply_shock(
    stored: ScenarioCoefficients, shock: Shock, include_drift: bool = False
) -> pd.DataFrame:
    """Push a shock through the stored coefficients — §18.1's single forward pass.

    Returns one row per sector with:

    - `predicted_relative` — `Σ_j β_relative,i,j × shock_j`, the sector's response
      *relative to SPY*. This is the headline and what the ranking uses.
    - `predicted_absolute` — the same sum against `β_absolute = β_relative + β_SPY`
      (§6.1 v2.1's exact identity). What a holder of the sector would experience.
    - `predicted_benchmark` — the market's own response, `predicted_absolute −
      predicted_relative`. §6.1 asks for this decomposition to be surfaced,
      because "utilities fall 2.1%" hides how much of that is simply the market
      falling.
    - `contribution_<feature>` — §18.3's per-feature terms, which sum exactly to
      `predicted_relative`.

    `include_drift` adds the sector's fitted monthly alpha. Off by default and
    excluded from the ranking: alpha is average 1999-2015 outperformance, a
    property of the fit window rather than of the scenario, and letting it decide
    which sector a rate shock favours would answer a different question than the
    one asked. It is available because a reader comparing a prediction against a
    realized return is comparing against something that does contain drift — the
    same distinction `stress_scenarios.predicted_rotation` draws between
    `predicted_relative_shock` and `predicted_relative_total`.

    A §17.2 caveat that belongs next to every contribution chart this feeds: the
    feature block is correlated (credit with Δ10Y at −0.23, credit with oil at
    −0.34), so a split into "rates" and "credit" apportions shared variance by the
    regression's conditioning. Report the contributions; do not describe them as
    independent channels.
    """
    features = list(stored.features)
    moves = shock.as_features()
    betas = stored.coefficients.set_index(["sector", "feature"])
    alphas = stored.fits.set_index("sector")["alpha_monthly"]

    rows = []
    for sector in stored.sectors:
        contributions = {
            feature: float(betas.loc[(sector, feature), "beta_relative"]) * moves[feature]
            for feature in features
        }
        absolute = sum(
            float(betas.loc[(sector, feature), "beta_absolute"]) * moves[feature]
            for feature in features
        )
        relative = sum(contributions.values())
        drift = float(alphas[sector]) if include_drift else 0.0

        rows.append(
            {
                "sector": sector,
                "predicted_relative": relative + drift,
                "predicted_absolute": absolute + drift,
                "predicted_benchmark": absolute - relative,
                "drift_monthly": drift,
                **{f"contribution_{f}": v for f, v in contributions.items()},
            }
        )

    frame = pd.DataFrame(rows)
    frame["rank"] = frame["predicted_relative"].rank(ascending=False, method="average")
    return frame.sort_values("predicted_relative", ascending=False).reset_index(drop=True)


def contribution_table(scenario: pd.DataFrame, sector: str) -> pd.DataFrame:
    """§18.3's per-sector bar-chart data: one row per feature, signed contribution.

    Labelled `model = "sensitivity"` in the output, per §18.3's requirement that
    a contribution chart state which of the two models it decomposes.
    """
    row = scenario[scenario.sector == sector]
    if row.empty:
        raise KeyError(f"{sector} is not in this scenario result.")
    row = row.iloc[0]

    return pd.DataFrame(
        [
            {
                "sector": sector,
                "feature": feature,
                "label": FEATURE_LABELS[feature],
                "contribution": float(row[f"contribution_{feature}"]),
                "model": "sensitivity",
            }
            for feature in SCENARIO_FEATURES
        ]
    )


def difference_from_baseline(scenario: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """§18.2's "difference from baseline" panel.

    With `include_drift=False` the baseline is identically zero and this is the
    scenario itself — which is the honest answer, and worth showing rather than
    hiding: a linear model's response to a shock *is* the difference it makes.
    The comparison earns its keep when drift is switched on, or when two
    non-trivial scenarios are compared against each other.
    """
    merged = scenario.merge(baseline, on="sector", suffixes=("", "_baseline"))
    merged["delta_relative"] = merged.predicted_relative - merged.predicted_relative_baseline
    merged["delta_absolute"] = merged.predicted_absolute - merged.predicted_absolute_baseline
    merged["delta_rank"] = merged["rank"] - merged["rank_baseline"]
    return merged[
        ["sector", "predicted_relative", "predicted_relative_baseline", "delta_relative",
         "predicted_absolute", "predicted_absolute_baseline", "delta_absolute",
         "rank", "rank_baseline", "delta_rank"]
    ]


def coefficient_interval_table(stored: ScenarioCoefficients, per_unit: dict[str, float]) -> pd.DataFrame:
    """Stored betas rescaled to readable units, with their bootstrap intervals.

    §11.2's rule — no point estimate without an interval — applies to the numbers
    on this page as much as to a Sharpe ratio. `per_unit` maps a feature to the
    move the table quotes it at (e.g. `{"d_2y_bp": 50}` for "per 50bp"), and the
    interval is rescaled by the same factor because it is a linear function of the
    coefficient.
    """
    frame = stored.coefficients.copy()
    scale = frame["feature"].map(per_unit).astype(float)
    for column in ("beta_relative", "beta_absolute", "ci_lower", "ci_upper"):
        frame[f"{column}_scaled"] = frame[column] * scale
    frame["quoted_per"] = scale
    frame["unit"] = frame["feature"].map(FEATURE_UNITS)
    frame["label"] = frame["feature"].map(FEATURE_LABELS)
    frame["excludes_zero"] = np.sign(frame.ci_lower) == np.sign(frame.ci_upper)
    return frame
