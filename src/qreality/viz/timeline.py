"""Experiment 4 figure: what the environment offers against what each observer knows.

Left: one small panel per observer (so overlapping steps never hide each other), with
the knowledge available in its fragment (dotted) and its delivered belief (solid steps),
a hollow marker at record time and a filled marker at delivery.
Observers are identities, so they take categorical slots in fixed order (validated:
CVD ΔE ≥ 11.8, normal-vision ΔE ≥ 20.5); four slots are under 3:1 on white, so every
line carries a direct label and the numbers are in timeline.csv.
Right: the group measures under delivered beliefs, in neutral ink, told apart by line
style and direct labels (they are not observers, so they do not borrow observer hues).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from qreality.observers import ObserverSection
from qreality.viz.consensus import _save, _unit_axis, spread_labels
from qreality.viz.decoherence import PRIMARY_INK, SECONDARY_INK, SURFACE, _style_axes

OBSERVER_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")


def _held(ts: Sequence[int], values: Sequence[float]) -> tuple[list[int], list[float]]:
    """Extend a step series by one tick so the final state gets a visible width."""
    return [*ts, ts[-1] + 1], [*values, values[-1]]


GROUP_SERIES = (
    ("knowledge", "K", "-"),
    ("agreement", "Agreement", "--"),
    ("informed_consensus", "C*", ":"),
)


def plot_timeline(section: ObserverSection, out_stem: str | Path) -> list[Path]:
    """One small panel per observer (left) and the group panel (right); PNG and SVG."""
    if not section.timeline:
        raise ValueError("no timeline to plot: run the config with run_experiment")
    k = len(section.schedule)
    if k > len(OBSERVER_COLOURS):
        raise ValueError(f"at most {len(OBSERVER_COLOURS)} observers can be told apart; facet")
    ts = [p.t for p in section.timeline]
    fig = plt.figure(figsize=(11, 1.2 + 1.3 * max(k, 2)), facecolor=SURFACE)
    grid = fig.add_gridspec(k, 2, width_ratios=(1, 1), hspace=0.9, wspace=0.18)
    try:
        for i in range(k):
            ax = fig.add_subplot(grid[i, 0])
            _observer_panel(ax, section, ts, i, is_last=i == k - 1)
        _group_panel(fig.add_subplot(grid[:, 1]), section, ts)
        return _save(fig, out_stem)
    finally:
        plt.close(fig)


def _observer_panel(
    ax: Axes, section: ObserverSection, ts: Sequence[int], i: int, is_last: bool
) -> None:
    entry, colour = section.schedule[i], OBSERVER_COLOURS[i]
    available = [p.available[i] for p in section.timeline]
    belief = [p.belief[i] for p in section.timeline]
    ax.step(*_held(ts, available), where="post", color=colour, linewidth=1.2, linestyle=":")
    ax.step(*_held(ts, belief), where="post", color=colour, linewidth=2)
    ax.plot(
        [entry.record_time],
        [available[entry.record_time]],
        marker="o",
        markersize=7,
        markerfacecolor=SURFACE,
        markeredgecolor=colour,
        markeredgewidth=1.5,
        zorder=3,
    )
    ax.plot(
        [entry.delivery_time],
        [belief[entry.delivery_time]],
        marker="o",
        markersize=5,
        color=colour,
        zorder=4,
    )
    _style_axes(
        ax,
        f"{entry.observer}: record at t = {entry.record_time}, "
        f"delivered at t = {entry.delivery_time}",
    )
    ax.set_ylim(0.4, 1.08)
    ax.set_yticks([0.5, 1.0])
    ax.set_xlabel("")
    if not is_last:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel(
            "Time t [steps]   dotted: available in the fragment   solid: belief"
            "   ○ record exists   ● delivered",
            color=SECONDARY_INK,
            fontsize=8,
        )


def _group_panel(ax: Axes, section: ObserverSection, ts: Sequence[int]) -> None:
    points = section.timeline
    series = [
        (label, style, [getattr(p, metric) for p in points])
        for metric, label, style in GROUP_SERIES
        if all(getattr(p, metric) is not None for p in points)
    ]
    ends = spread_labels([values[-1] for _, _, values in series])
    for (label, style, values), end in zip(series, ends, strict=True):
        ax.step(*_held(ts, values), where="post", color=PRIMARY_INK, linewidth=1.6, linestyle=style)
        ax.annotate(
            label,
            (ts[-1] + 1, values[-1]),
            xytext=(ts[-1] + 1.25, end),
            textcoords="data",
            va="center",
            fontsize=8,
            color=SECONDARY_INK,
        )
    _style_axes(ax, "Group, under delivered beliefs")
    ax.set_xlabel("Time t [steps]", color=SECONDARY_INK, fontsize=9)
    _unit_axis(ax)
