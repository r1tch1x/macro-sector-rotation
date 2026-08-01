"""Macro Sector Rotation — the application (DESIGN.md §18, Phase 6 of §21).

    streamlit run app.py

§18.1's separation is the rule this entry point exists to enforce:

> The model must run independently of the interface. The browser calls the
> model; it never contains model logic.

Nothing here fits, backtests, or bootstraps. Every number the six pages display
was precomputed by `scripts/run_phase0.py` through `run_phase6.py` and written
to `outputs/`; this process reads CSVs. The one exception §18.1 grants by name is
the Scenario Lab's single forward pass through stored coefficients, which lives
in `src/scenario_lab.py` and takes microseconds.

If a required artifact is missing, the app says which one and which script
writes it rather than raising inside a page — the failure mode of a research
application is usually a stale `outputs/`, and a traceback three frames into
pandas does not say that.

**§21's closing instruction, honoured in the build order:** *do not begin with
the interface. A polished front end cannot compensate for an incorrect backtest,
and building the UI first creates pressure to keep a result that should be
discarded.* This was built last, and the result it presents is a null one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# `streamlit run app.py` puts the script's directory on the path; other entry
# points into the same file (the `AppTest` harness in `tests/test_app.py`, a
# supervisor launching by absolute path) do not. Doing it here rather than
# relying on the launcher is what lets the app be started from any directory.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(
    page_title="Macro Sector Rotation",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src import app_data as data  # noqa: E402  (must follow set_page_config)

from app_pages import components as ui  # noqa: E402
from app_pages import (  # noqa: E402
    page1_current_market,
    page2_scenario_lab,
    page3_backtest,
    page4_diagnostics,
    page5_risk,
    page6_methodology,
)

PAGES = [
    ("Current Market", "📊", page1_current_market.render),
    ("Scenario Lab", "🎛️", page2_scenario_lab.render),
    ("Backtest", "📉", page3_backtest.render),
    ("Model Diagnostics", "🔬", page4_diagnostics.render),
    ("Risk Decomposition", "⚖️", page5_risk.render),
    ("Methodology", "📄", page6_methodology.render),
]


def _guard() -> bool:
    """Fail with an instruction rather than a traceback if `outputs/` is stale."""
    missing = data.missing_artifacts()
    if not missing:
        return True

    st.title("Macro Sector Rotation")
    st.error(
        f"**{len(missing)} required artifact(s) are missing.** This application only reads "
        "precomputed output (§18.1) — it cannot regenerate them itself.",
        icon="🚫",
    )
    for path, command in sorted(missing.items()):
        st.markdown(f"- `{path}` → `{command}`")
    st.caption(
        "Run the phase scripts in order. `scripts/run_phase5.py` evaluates the locked test "
        "window and every run of it must be recorded in `RUN_LOG.md` with the date and commit "
        "hash (§15)."
    )
    return False


def _sidebar() -> str:
    with st.sidebar:
        st.markdown("### Macro Sector Rotation")
        st.caption(
            "Research platform measuring how U.S. equity sectors respond to rates, credit and "
            "oil — and testing, honestly, whether that predicts anything."
        )
        choice = st.radio(
            "Page",
            [name for name, _, _ in PAGES],
            format_func=lambda name: f"{dict((n, i) for n, i, _ in PAGES)[name]}  {name}",
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**The headline finding**")
        st.markdown(
            "Macro variables describe sector behaviour well and **do not predict it**. "
            "Evaluated once on 2016–2025: Sharpe **−0.128** (95% CI −0.737 to +0.557) — no "
            "detectable edge."
        )
        st.caption(ui.NOT_ADVICE)
        st.divider()
        try:
            block = data.provenance(6)
            st.caption(
                f"Snapshot pinned at `{block['snapshot_date_pinned']}`. Panel "
                f"{block['panel']['months']} months through {block['panel']['last_month']}."
            )
        except (FileNotFoundError, KeyError):
            pass
        st.caption("DESIGN.md v2.10 · §18 application architecture")
    return choice


def main() -> None:
    if not _guard():
        return
    choice = _sidebar()
    for name, _, render in PAGES:
        if name == choice:
            render()
            return


main()
