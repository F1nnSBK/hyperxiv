"""Shared, Tufte-inspired matplotlib style: little ink, range frames, muted axes."""

import matplotlib as mpl
from cycler import cycler
from matplotlib.axes import Axes

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e5e4e0"
SURFACE = "#fcfcfb"


def use_style() -> None:
    """Set figure-wide defaults once per notebook."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.prop_cycle": cycler(color=SERIES),
            "figure.figsize": (9, 4.5),
            "lines.linewidth": 2,
            "font.size": 10,
            "text.color": INK,
            "legend.frameon": False,
        }
    )


def style_ax(
    ax: Axes,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    grid: bool = False,
) -> Axes:
    """Style an axis in place. Call after plotting, since the range frame needs the data limits."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        spine = ax.spines[side]
        spine.set_position(("outward", 6))
        spine.set_color(MUTED)
        spine.set_linewidth(0.8)

    ax.tick_params(colors=MUTED, length=3, width=0.8, labelsize=9)
    # Passing line properties to grid() switches it on, so only pass them when the grid is wanted.
    if grid:
        ax.grid(visible=True, axis="y", color=GRID, linewidth=0.6)
    else:
        ax.grid(visible=False)
    ax.set_axisbelow(True)

    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    if legend := ax.get_legend():
        legend.set_frame_on(False)

    _range_frame(ax)
    return ax


def _range_frame(ax: Axes) -> None:
    # Tufte's range frame: spines span only the outermost visible ticks.
    for axis, side in ((ax.xaxis, "bottom"), (ax.yaxis, "left")):
        low, high = sorted(axis.get_view_interval())
        ticks = [t for t in axis.get_majorticklocs() if low <= t <= high]
        if ticks:
            ax.spines[side].set_bounds(ticks[0], ticks[-1])
