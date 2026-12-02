"""Chart of the scores and validation loss of a tuning run."""

import math
from pathlib import Path

import numpy
import pandas
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from satyrn.trainer.unsloth.eval.post_training.charts.theme import (
    BACKGROUND,
    BAND_TINTS,
    GRID,
    LOSS_GRAY,
    MUTED,
    SERIES,
    TEXT,
    add_legend,
    add_logo,
    plot_series,
    save_figure,
    style_axes,
)
from satyrn.trainer.unsloth.eval.post_training.tuning_run import TuningRun


def build_models(run: TuningRun) -> tuple[pandas.DataFrame, list[tuple[str, float, float]]]:
    """Return a DataFrame indexed by x position and stage (name, left, right) bounds."""
    rows, bounds, cursor = [], [], 0.0
    if run.pre_scores:
        bounds.append(("pre", 0.0, 0.15))
        rows.append({"stage": "pre", "x": 0.075, **run.pre_scores})
        cursor = 0.15
    for stage in run.stages:
        left, right = cursor, cursor + 1.0
        bounds.append((stage.name, left, right))
        max_step = max((checkpoint.state["global_step"] for checkpoint in stage.checkpoints), default=0)
        for checkpoint in stage.checkpoints:
            step = checkpoint.state["global_step"]
            x = left + 0.04 + (step / max_step) * 0.92 if max_step else (left + right) / 2
            rows.append(
                {
                    "stage": stage.name,
                    "x": x,
                    **checkpoint.scores,
                    "val_loss": checkpoint.last_logged("eval_loss"),
                    "epoch": checkpoint.state.get("epoch"),
                }
            )
        cursor = right
    return pandas.DataFrame(rows, columns=["stage", "x", *SERIES, "val_loss", "epoch"]).set_index("x"), bounds


def epoch_ticks(stage_models: pandas.DataFrame, zero_x: float) -> list[tuple[float, int]]:
    """Return (x_position, epoch_number) pairs where each epoch starts."""
    epochs = stage_models["epoch"].dropna().astype(float)
    if epochs.empty:
        return []
    xs = epochs.index.to_numpy(dtype=float)
    values = epochs.to_numpy()
    if values[0] > 0:
        xs = numpy.insert(xs, 0, zero_x)
        values = numpy.insert(values, 0, 0.0)
    starts = range(math.ceil(values[-1]))
    return [(float(x), start + 1) for start, x in zip(starts, numpy.interp(starts, values, xs), strict=True)]


def draw_stage(
    score_axis: Axes, loss_axis: Axes, index: int, bounds: tuple[str, float, float], stage_models: pandas.DataFrame
) -> list[tuple[float, str]]:
    """Draw one stage band, its validation loss, and return its x ticks."""
    name, left, right = bounds
    score_axis.axvspan(left, right, color=BAND_TINTS[index % 2], zorder=0)
    if index:
        score_axis.axvline(left, color=GRID, linewidth=1, zorder=1)
    score_axis.text(
        (left + right) / 2,
        0.965,
        name.upper(),
        color=MUTED,
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="top",
        transform=score_axis.get_xaxis_transform(),
    )

    losses = stage_models["val_loss"].dropna()
    if len(losses) > 1:
        label = None if loss_axis.lines else "Validation loss"
        loss_axis.plot(losses.index, losses, color=LOSS_GRAY, linewidth=1.6, linestyle="--", label=label, zorder=2)

    if name == "pre":
        return [((left + right) / 2, "Pre")]
    ticks = []
    for tick_x, epoch_number in epoch_ticks(stage_models, left + 0.04):
        ticks.append((tick_x, str(epoch_number)))
        if epoch_number > 1:
            score_axis.axvline(tick_x, color=GRID, linewidth=1, linestyle="--", zorder=1)
    return ticks


def plot_tuning_run(run: TuningRun, path: Path) -> None:
    """Save a chart of the run's scores and validation loss by checkpoint to path."""
    models, bounds = build_models(run)
    figure = Figure(figsize=(12, 6), facecolor=BACKGROUND)
    score_axis = figure.add_subplot()
    loss_axis = score_axis.twinx()
    style_axes(score_axis, loss_axis)
    score_axis.set_facecolor(BACKGROUND)

    ticks = [
        tick
        for index, stage_bounds in enumerate(bounds)
        for tick in draw_stage(score_axis, loss_axis, index, stage_bounds, models[models["stage"] == stage_bounds[0]])
    ]
    for column in SERIES:
        scores = models[column].dropna()
        if not scores.empty:
            plot_series(score_axis, scores.index, scores, column)

    score_axis.scatter(
        models.index,
        [0.025] * len(models),
        marker="|",
        s=60,
        color=MUTED,
        transform=score_axis.get_xaxis_transform(),
        zorder=2,
    )
    score_axis.set_ylim(0, 1)
    score_axis.set_xlim(0.0, bounds[-1][2] if bounds else 1.0)
    score_axis.set_xticks([x for x, _ in ticks], [label for _, label in ticks])
    if any(label != "Pre" for _, label in ticks):
        score_axis.annotate(
            "Epoch",
            xy=(0.0, 0.0),
            xycoords="axes fraction",
            xytext=(-14, -10),
            textcoords="offset points",
            ha="right",
            va="top",
            color=TEXT,
        )
    score_axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    score_axis.grid(axis="y", color=GRID, linewidth=0.8)
    score_axis.set_axisbelow(True)

    score_axis.set_title(run.config.run_name, color=TEXT, loc="left", pad=24, fontsize=14)
    score_axis.set_ylabel("Score", color=TEXT, labelpad=16)
    loss_axis.set_ylabel("Validation loss", color=LOSS_GRAY, labelpad=20)
    loss_axis.tick_params(axis="y", colors=LOSS_GRAY)
    loss_axis.set_visible(bool(loss_axis.lines))
    score_handles, score_labels = score_axis.get_legend_handles_labels()
    loss_handles, loss_labels = loss_axis.get_legend_handles_labels()
    add_legend(score_axis, score_handles + loss_handles, score_labels + loss_labels, y_anchor=-0.10 if ticks else -0.04)

    figure.tight_layout(pad=3)
    add_logo(figure)
    save_figure(figure, path)
