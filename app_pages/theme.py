"""Chart palette and figure helpers shared by all six pages.

One module so that no page invents its own colors. The palette below is a
validated categorical set — the lightness band, chroma floor, colorblind
separation, normal-vision floor and surface contrast were checked as a set
against the light surface `#fcfcfb`, which `.streamlit/config.toml` pins the app
to. The application commits to a single light look rather than flipping
automatically, because a validated palette describes one surface.

**Three deliberate constraints, each with a reason a reader can check:**

1. **No nine-color sector palette.** There are nine sectors and the categorical
   ceiling is eight; a generated ninth hue is indistinguishable from an existing
   one under colorblind simulation. Sector charts therefore use *emphasis*
   (the long/short book in accent colors, the flat middle in gray) or a
   diverging scale keyed to the value, never nine identities.
2. **No dual axes.** Two measures of different scale get two figures.
3. **Diverging means diverging.** Signed quantities — contributions,
   coefficients, monthly returns — use blue↔red with a neutral gray midpoint.
   Sequential magnitude uses one hue.
"""

from __future__ import annotations

import plotly.graph_objects as go

# Categorical slots, in fixed order. Only the first three are used with
# all-pairs forms; adjacent forms may go further, but nothing here needs to.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

ACCENT = SERIES[0]      # the subject of an emphasis chart
CONTRAST = SERIES[1]    # its single comparison
SUPPORT = SERIES[2]

# Diverging poles and midpoint, for signed values.
POS = "#2a78d6"
NEG = "#d03b3b"
MID = "#f0efec"

# Status. Reserved — never reused as a series color, and always paired with a
# word, because hue alone is not an accessible channel.
GOOD = "#0ca30c"
WARNING = "#fab219"
CRITICAL = "#d03b3b"

# Chrome and ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

# The de-emphasis gray for context series in an emphasis chart.
CONTEXT = "#c3c2b7"

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def figure(height: int = 380, showlegend: bool = False, **layout) -> go.Figure:
    """An empty figure carrying the house chrome: recessive grid, muted axes.

    Backgrounds are transparent so the figure sits on the Streamlit surface
    rather than painting a slightly-different white on top of it.
    """
    fig = go.Figure()
    fig.update_layout(
        height=height,
        showlegend=showlegend,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK_SECONDARY),
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            font=dict(color=INK_SECONDARY),
        ),
        **layout,
    )
    fig.update_xaxes(showgrid=False, linecolor=BASELINE, tickcolor=BASELINE, color=MUTED, zeroline=False)
    fig.update_yaxes(
        showgrid=True, gridcolor=GRID, linecolor="rgba(0,0,0,0)", color=MUTED,
        zeroline=True, zerolinecolor=BASELINE, zerolinewidth=1,
    )
    return fig


def diverging_colors(values) -> list[str]:
    """One color per value, by sign. The midpoint is neutral, never a hue."""
    return [POS if v > 0 else NEG if v < 0 else MID for v in values]


def emphasis_colors(names, highlighted: set[str]) -> list[str]:
    """Accent for the named entities, de-emphasis gray for everything else.

    The form §18's sector charts need: nine sectors, of which four carry the
    book. Color follows the entity's *role*, and the roles are stated in the
    legend and in the adjacent table, so identity never rests on hue alone.
    """
    return [ACCENT if name in highlighted else CONTEXT for name in names]


def interval_bar(fig: go.Figure, y, point, lower, upper, name: str, color: str = ACCENT) -> go.Figure:
    """A point estimate with its bootstrap interval, drawn horizontally.

    Used wherever §11.2's rule shows up as a chart rather than a table. The
    interval is the mark; the point is a dot on it. Drawing the point alone —
    the default a bar chart gives you — is the visual form of quoting a bare
    point estimate.
    """
    fig.add_trace(
        go.Scatter(
            x=[lower, upper], y=[y, y], mode="lines",
            line=dict(color=color, width=3), showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[point], y=[y], mode="markers", name=name,
            marker=dict(color=color, size=10, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"<b>{name}</b><br>%{{x:.3f}} [{lower:.3f}, {upper:.3f}]<extra></extra>",
            showlegend=False,
        )
    )
    return fig


def annotated_vline(fig: go.Figure, x, label: str, color: str = CRITICAL, dash: str = "dash") -> go.Figure:
    """A labelled vertical rule on a date axis.

    `add_vline(annotation_text=...)` positions its label by averaging the
    shape's endpoints, which is arithmetic a `Timestamp` (or a date string) does
    not support — it raises rather than drawing. Splitting the rule from its
    label avoids that code path entirely and places both explicitly.
    """
    fig.add_shape(
        type="line", x0=x, x1=x, yref="paper", y0=0, y1=1,
        line=dict(color=color, width=1.5, dash=dash),
    )
    fig.add_annotation(
        x=x, yref="paper", y=1.02, text=label, showarrow=False,
        xanchor="left", yanchor="bottom", font=dict(color=color, size=11),
    )
    return fig


def zero_line(fig: go.Figure, orientation: str = "v") -> go.Figure:
    """A visible zero reference — the line every interval on the page is read against."""
    if orientation == "v":
        fig.add_vline(x=0, line=dict(color=BASELINE, width=1, dash="dot"))
    else:
        fig.add_hline(y=0, line=dict(color=BASELINE, width=1, dash="dot"))
    return fig
