"""Dark theme with Satyrn logo for charts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from coloraide import Color
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import imread

BACKGROUND = "#101114"
BAND_TINTS = ("#14161a", "#191b21")
TEXT = "#c9ccd1"
MUTED = "#8a8e97"
GRID = "#23252b"
LOSS_GRAY = "#6b6f78"
PALETTE = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#E6E6E6")


@dataclass(frozen=True)
class SeriesStyle:
    label: str
    color: str
    hero: bool = False


SERIES = {
    "humaneval": SeriesStyle("HumanEval", PALETTE[0]),
    "python_eval": SeriesStyle("PythonEval", PALETTE[1]),
    "agent_eval": SeriesStyle("AgentEval", PALETTE[3]),
    "satyrn_score": SeriesStyle("Satyrn Score", PALETTE[2], hero=True),
}


def brighten(color: str) -> str:
    """Return an OKLCH-brightened hex tint for hero outlines."""
    return (
        Color(color)
        .convert("oklch")
        .set("lightness", lambda lightness: lightness + 0.4 * (1 - lightness))
        .convert("srgb")
        .fit()
        .to_string(hex=True)
    )


def plot_series(axis: Axes, x_values, scores, column: str) -> None:
    """Plot scores of a metric in its theme style, drawing the hero series bolder and outlined."""
    style = SERIES[column]
    line_width = 4 if style.hero else 2
    marker_size = 8 if style.hero else 6
    edge_color = brighten(style.color) if style.hero else BACKGROUND
    axis.plot(
        x_values,
        scores,
        color=style.color,
        label=style.label,
        linewidth=line_width,
        marker="o",
        markeredgecolor=edge_color,
        markeredgewidth=1.5,
        markersize=marker_size,
        zorder=3,
    )


def style_axes(*axes: Axes) -> None:
    """Make the axes transparent, with light tick labels and no frame."""
    for axis in axes:
        axis.set_facecolor("none")
        axis.tick_params(colors=TEXT, pad=8)
        for spine in axis.spines.values():
            spine.set_visible(False)


def add_logo(figure: Figure) -> None:
    """Place the Satyrn logo in the bottom right corner of the figure."""
    logo = imread(Path(__file__).with_name("satyrn-graphic-dark.png"))
    rows, columns = np.where(logo[..., 3] > 0)
    logo = logo[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]

    width = 0.0585
    height = width * logo.shape[0] / logo.shape[1] * figure.get_figwidth() / figure.get_figheight()
    logo_axis = figure.add_axes([0.94 - width, 0.09, width, height])
    logo_axis.imshow(logo)
    logo_axis.axis("off")


def add_legend(
    target: Axes | Figure,
    handles: list,
    labels: list[str] | None = None,
    *,
    loc: str = "upper center",
    y_anchor: float = -0.1,
    labelcolor: str = "linecolor",
    borderpad: float = 1.0,
) -> None:
    """Draw a styled horizontal legend on an axes or figure."""
    kwargs = {
        "handles": handles,
        "loc": loc,
        "bbox_to_anchor": (0.5, y_anchor),
        "ncol": max(len(handles), 1),
        "labelcolor": labelcolor,
        "borderpad": borderpad,
        "handletextpad": 0.6,
        "columnspacing": 2.0,
        "facecolor": BACKGROUND,
        "framealpha": 0.75,
        "edgecolor": GRID,
    }
    if labels is not None:
        kwargs["labels"] = labels
    target.legend(**kwargs)


def save_figure(figure: Figure, path: Path) -> None:
    """Save figure as a dark-background PNG at path atomically."""
    temporary_path = path.with_suffix(".tmp.png")
    figure.savefig(temporary_path, dpi=150, facecolor=BACKGROUND)
    temporary_path.replace(path)
