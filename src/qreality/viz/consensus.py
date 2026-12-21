"""Figures for the observer layer: the consensus stage chart and consensus sweeps.

Agreement is never drawn alone (IMPLEMENTATION_PLAN.md §2): it always sits next to the
knowledge measures K and C*, because observers who all know nothing agree perfectly.
The three measures are different quantities on one [0, 1] scale, so they take the first
three categorical slots (validated: CVD ΔE 12.6, normal-vision ΔE 28.1). Two of them are
under 3:1 contrast on white, so every line also carries its own marker shape and a
direct end label, and the same numbers are written as CSV/Markdown tables.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from qreality.experiments.consensus import StageRow
from qreality.viz.decoherence import (
    PRIMARY_INK,
    SECONDARY_INK,
    SURFACE,
    _style_axes,
    ordinal_colours,
)

CATEGORICAL = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "s", "^")
STAGE_SERIES = (
    ("agreement", "Agreement 1 − mean TV"),
    ("knowledge", "K, mean posterior on truth"),
    ("informed_consensus", "C*, informed consensus"),
)
SWEEP_PANELS = (
    ("knowledge", "Mean posterior on the true value K"),
    ("informed_consensus", "Informed consensus C*"),
    ("agreement", "Pairwise agreement 1 − mean TV"),
)
FEEDBACK_PANELS = (
    ("feedback_success", "Control success P(x = goal)"),
    ("feedback_purity", "Purity of S after feedback"),
)
ANGLE_HINTS = ("theta", "angle")
LABEL_GAP = 0.07  # minimum vertical spacing of end labels, in data units


def spread_labels(ys: Sequence[float], gap: float = LABEL_GAP) -> list[float]:
    """Label heights near ``ys`` but at least ``gap`` apart, in the same order as ``ys``.

    Labels are stacked downwards from the highest, so values at the top of a [0, 1] axis
    never push a label above the plot."""
    order = sorted(range(len(ys)), key=lambda i: -ys[i])
    placed = [0.0] * len(ys)
    previous = math.inf
    for i in order:
        placed[i] = min(ys[i], previous - gap)
        previous = placed[i]
    return placed


def _save(fig: Figure, out_stem: str | Path) -> list[Path]:
    stem = Path(out_stem)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".svg")]
    fig.savefig(paths[0], dpi=200, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(paths[1], facecolor=SURFACE, bbox_inches="tight")
    return paths


def _unit_axis(ax: Axes) -> None:
    ax.set_ylim(-0.04, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])


def plot_consensus_stages(rows: Sequence[StageRow], out_stem: str | Path) -> list[Path]:
    """Agreement, K and C* per stage of Experiment 8; saves PNG and SVG."""
    if not rows:
        raise ValueError("no stages to plot")
    fig, ax = plt.subplots(figsize=(8.5, 4.2), facecolor=SURFACE)
    try:
        xs = list(range(len(rows)))
        ends = spread_labels([float(getattr(rows[-1], metric)) for metric, _ in STAGE_SERIES])
        for (metric, label), colour, marker, end in zip(
            STAGE_SERIES, CATEGORICAL, MARKERS, ends, strict=True
        ):
            ys = [float(getattr(row, metric)) for row in rows]
            ax.plot(
                xs,
                ys,
                color=colour,
                linewidth=2,
                marker=marker,
                markersize=7,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
                label=label,
            )
            ax.annotate(
                label.split(",")[0],
                (xs[-1], ys[-1]),
                xytext=(xs[-1] + 0.08, end),
                textcoords="data",
                va="center",
                fontsize=8,
                color=SECONDARY_INK,
            )
        _style_axes(ax, "Observer Consensus Formation: agreement next to knowledge")
        ax.set_xlabel("")
        ax.set_xticks(
            xs, [f"{row.stage}\n({row.reading})" for row in rows], fontsize=8, color=PRIMARY_INK
        )
        ax.set_xlim(-0.3, len(rows) - 0.4)
        _unit_axis(ax)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=3,
            frameon=False,
            fontsize=8,
            labelcolor=SECONDARY_INK,
        )
        return _save(fig, out_stem)
    finally:
        plt.close(fig)


def _x_value(path: str, value: object) -> float:
    number = float(value)  # type: ignore[arg-type]
    return number / math.pi if any(h in path for h in ANGLE_HINTS) else number


def _x_label(path: str) -> str:
    leaf = path.rsplit(".", 1)[-1]
    return f"{leaf} / π" if any(h in path for h in ANGLE_HINTS) else leaf


def plot_consensus_sweep(
    rows: Sequence[Mapping[str, object]],
    out_stem: str | Path,
    x_path: str,
    series_path: str | None = None,
    panels: Sequence[tuple[str, str]] | None = None,
) -> list[Path]:
    """One panel per observer measure that has values, against ``x_path``; series by
    ``series_path`` (an ordered parameter, so an ordinal ramp)."""
    if not rows:
        raise ValueError("no rows to plot")
    shown = [(m, t) for m, t in (panels or SWEEP_PANELS) if any(r.get(m) is not None for r in rows)]
    if not shown:
        raise ValueError("the sweep has no metrics to plot for these panels")
    groups: dict[object, list[Mapping[str, object]]] = {}
    for row in rows:
        groups.setdefault(row[series_path] if series_path else None, []).append(row)
    # one series: the mid-ramp blue; named categories (e.g. open/closed): categorical
    # hues in fixed order; ordered numbers: the ordinal ramp
    if len(groups) == 1:
        colours = [CATEGORICAL[0]]
    elif any(isinstance(key, str) for key in groups) and len(groups) <= len(CATEGORICAL):
        colours = list(CATEGORICAL[: len(groups)])
    else:
        colours = ordinal_colours(len(groups))
    fig, axes = plt.subplots(
        1, len(shown), figsize=(3.8 * len(shown), 3.4), facecolor=SURFACE, squeeze=False
    )
    try:
        for ax, (metric, title) in zip(axes[0], shown, strict=True):
            for (key, members), colour in zip(groups.items(), colours, strict=True):
                pts = sorted(
                    (_x_value(x_path, r[x_path]), r[metric])
                    for r in members
                    if r.get(metric) is not None
                )
                label = None if series_path is None else f"{series_path.rsplit('.', 1)[-1]} = {key}"
                ax.plot(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    color=colour,
                    linewidth=2,
                    marker="o",
                    markersize=5,
                    markeredgecolor=SURFACE,
                    label=label,
                )
            _style_axes(ax, title)
            ax.set_xlabel(_x_label(x_path), color=SECONDARY_INK, fontsize=9)
            _unit_axis(ax)
        if series_path is not None:
            fig.legend(
                *axes[0][0].get_legend_handles_labels(),
                loc="upper center",
                ncol=len(groups),
                frameon=False,
                fontsize=8,
                labelcolor=SECONDARY_INK,
                bbox_to_anchor=(0.5, 1.08),
            )
        fig.tight_layout()
        return _save(fig, out_stem)
    finally:
        plt.close(fig)
