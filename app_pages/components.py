"""Shared UI pieces. Presentation only — no page computes anything here.

The pieces that repeat are the ones carrying the project's standing rules:
which model a page is reading (§6.3), which window a number belongs to (§17.8),
and the interval that has to accompany every point estimate (§11.2). Each is a
function here rather than a paragraph retyped per page, because the rules only
hold if they hold everywhere.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import app_data as data
from . import theme

SENSITIVITY_BANNER = (
    "**Sensitivity Model — contemporaneous (§6.1).** This page answers *what happens in the "
    "same month* a macro variable moves. It has no time lag and no momentum term, and it is "
    "fit on 1999–2015. It is **not** the model that produces the backtest."
)

FORECAST_BANNER = (
    "**Forecast Model — lagged t → t+1 (§6.2).** This page answers *does this month's macro "
    "information help rank next month's relative performance*. It includes momentum and it "
    "drives the backtest and only the backtest. It is **not** the model behind the Scenario Lab."
)

NOT_ADVICE = (
    "Research output, not investment advice. Nothing here is a recommendation, and the "
    "measured out-of-sample result is that this strategy had no detectable edge."
)

TWO_MODELS = (
    "The Sensitivity Model measures relationships that exist within the same month. It tells "
    "you that utilities fall when rates rise — a real, strong, well-established relationship. "
    "The Forecast Model asks whether knowing this month's rate move helps you predict next "
    "month's *relative* sector performance. These are different claims, and the second is far "
    "harder. Markets incorporate known information quickly, so a strong contemporaneous "
    "relationship does not imply a predictive one. The scenario tool in this application uses "
    "the Sensitivity Model; the backtest uses the Forecast Model; the two are never mixed."
)


def model_banner(kind: str) -> None:
    """§6.3's persistent statement of which model a page reads.

    §18.2 requires this on the Scenario Lab specifically. It is on every
    model-bearing page here, because the failure it prevents — answering "what if
    rates move now" with forecast coefficients — is not specific to one page.
    """
    st.info(SENSITIVITY_BANNER if kind == "sensitivity" else FORECAST_BANNER)


def window_selector(key: str, default: str = data.TEST) -> str:
    """Pick a result window, defaulting to the locked test one.

    The default matters. §17.8 records that the locked configuration scores
    +0.026 pre-test and −0.128 out-of-sample, and that "the two must never be
    quoted as the same number". Out-of-sample is the one that counts, so it is
    what loads first; the pre-test window is available for contrast and says so
    whenever it is selected.
    """
    options = [data.TEST, data.PRE_TEST]
    window = st.radio(
        "Evaluation window",
        options,
        index=options.index(default),
        format_func=lambda w: data.WINDOW_LABELS[w],
        horizontal=True,
        key=key,
    )
    if window == data.PRE_TEST:
        st.warning(
            f"**{data.WINDOW_LABELS[window]}.** {data.WINDOW_NOTES[window]}",
            icon="⚠️",
        )
    return window


def caveat_block(window: str) -> None:
    """The four locked-configuration caveats, rendered before any result.

    These are facts about the **selection procedure** established in Phases 3
    and 4 on 1999–2015, carried into Phase 5 unchanged. They are rendered first
    on the Backtest page — not as a footnote — because each of them changes what
    the number below it is worth, and a caveat a reader meets after the headline
    is a caveat that arrives too late to do its job.
    """
    caveats = data.locked_configuration_caveats(window)
    st.markdown("##### Before the result: four facts about how this configuration was chosen")
    for row in caveats.itertuples():
        st.markdown(
            f"<div style='border-left:3px solid {theme.WARNING};padding:0.35rem 0 0.35rem 0.85rem;"
            f"margin:0.45rem 0;color:{theme.INK};'>{row.statement}</div>",
            unsafe_allow_html=True,
        )
    st.caption(
        "Source: `locked_configuration_caveats.csv` (§7.4, §12.1, v2.8 item 8). All four are "
        "measured on the development and validation periods — they describe the selection, not "
        "the test window, and Phase 5 carried them forward without recomputing them."
    )


def interval_metric(
    label: str,
    point: float,
    lower: float,
    upper: float,
    pct: bool = False,
    digits: int = 3,
    help_text: str | None = None,
) -> None:
    """A headline number that cannot be displayed without its interval.

    The interval is a caption directly beneath the value, **not** `st.metric`'s
    `delta` slot. `delta` renders a directional arrow whose direction it infers
    from the leading number of the string, so an interval put there arrives as
    "↑ 95% CI [−0.737, +0.557]" — an up-arrow on a Sharpe ratio of −0.128,
    pointing up because the interval text happens to start with "95".
    `delta_color="off"` greys the arrow but does not remove it.

    CLAUDE.md's rule is that a bare point estimate is not a result. What keeps
    that true is this function: every headline number in the app goes through it
    and gets its interval, so the binding is the call site rather than a widget
    slot that renders the wrong glyph.
    """
    fmt = (lambda v: f"{v:+.{digits - 1}%}") if pct else (lambda v: f"{v:+.{digits}f}")
    st.metric(label, fmt(point), help=help_text)
    st.caption(f"95% CI [{fmt(lower)}, {fmt(upper)}]")


def verdict(lower: float, upper: float, quantity: str = "This") -> str:
    """The sentence an interval spanning zero obliges (§10.2, §23)."""
    if data.excludes_zero(lower, upper):
        direction = "positive" if lower > 0 else "negative"
        return f"{quantity} interval excludes zero — the estimate is distinguishably {direction}."
    return (
        f"{quantity} interval spans zero. The correct statement is *indistinguishable from "
        "zero*, which §23 lists as a legitimate finding rather than a failure."
    )


def provenance_footer(phase: int, note: str = "") -> None:
    """Snapshot identity and window discipline, at the bottom of every page."""
    try:
        block = data.provenance(phase)
    except (FileNotFoundError, KeyError):
        return
    panel = block.get("panel", {})
    snapshots = panel.get("snapshots", {})
    with st.expander("Provenance — what produced the numbers on this page"):
        st.caption(
            f"Phase {phase}. Snapshots: "
            f"{', '.join(sorted(snapshots.values())) or 'n/a'} (SHA256 verified against "
            f"`data/raw/MANIFEST.csv`). Panel: {panel.get('months', '?')} months "
            f"{panel.get('first_month', '?')} → {panel.get('last_month', '?')}."
        )
        if note:
            st.caption(note)
        st.json(block, expanded=False)


def artifact_note(*paths: str) -> None:
    """Name the files a page read. §18.1's separation is only checkable if visible."""
    st.caption("Reads: " + ", ".join(f"`{p}`" for p in paths) + " — no computation on this page.")


def dataframe(frame: pd.DataFrame, **kwargs) -> None:
    """A table view, which several charts here depend on for accessibility relief."""
    st.dataframe(frame, width="stretch", hide_index=True, **kwargs)
