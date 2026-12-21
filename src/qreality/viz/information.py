"""Information-profile figure (Experiment 2): what a fragment of m qubits holds about S.

Two small multiples sharing the x-axis (fragment fraction m/N), each with its own single
y-axis in bits: accessible information (primary measure; a shaded band shows the
[lower, upper] bracket wherever it is not exact) and quantum mutual information
(secondary). Series are an ordered parameter (e.g. coupling θ), so they use the same
validated ordinal blue ramp as the decoherence figure. The threshold (1 − δ)·H(Π_S)
that defines R_δ is drawn as a labelled hairline.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from qreality.information import InformationProfile
from qreality.viz.decoherence import (
    AXIS,
    GRID,
    ORDINAL_BLUES,
    PRIMARY_INK,
    SECONDARY_INK,
    SURFACE,
    ordinal_colours,
)

Labelled = tuple[str, InformationProfile | None]


def series_label(point: Mapping[str, object]) -> str:
    """Readable label for a grid point; angles (paths containing 'theta') in units of π."""
    leaves = [path.rsplit(".", 1)[-1] for path in point]
    parts = []
    for path, value in point.items():
        leaf = path.rsplit(".", 1)[-1]
        name = path if leaves.count(leaf) > 1 else leaf
        if "theta" in leaf and isinstance(value, int | float):
            multiple = value / math.pi
            parts.append("θ = π" if math.isclose(multiple, 1.0) else f"θ = {multiple:.4g}π")
        else:
            parts.append(f"{name} = {value}")
    return ", ".join(parts)


def _validated(series: Sequence[Labelled]) -> list[tuple[str, InformationProfile]]:
    if not series:
        raise ValueError("no profiles to plot")
    checked = []
    for label, profile in series:
        if profile is None:
            raise ValueError(f"series {label!r} has no information profile (empty environment?)")
        checked.append((label, profile))
    ordinal_colours(len(checked))  # fail on too many series before drawing
    return checked


def _style(ax: Axes, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=PRIMARY_INK, fontsize=10, loc="left")
    ax.grid(True, color=GRID, linewidth=0.75, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.75)
    ax.tick_params(colors=SECONDARY_INK, labelsize=8, length=0)
    ax.set_xlabel("Fragment fraction m / N", color=SECONDARY_INK, fontsize=9)
    ax.set_xlim(0, 1.02)


def _line(ax: Axes, xs: list[float], ys: list[float], colour: str, label: str) -> None:
    ax.plot(
        xs,
        ys,
        color=colour,
        linewidth=1.5,
        solid_capstyle="round",
        marker="o",
        markersize=4.5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.0,
        label=label,
    )


def plot_information_profiles(
    series: Sequence[Labelled], out_stem: str | Path, delta: float
) -> list[Path]:
    """Save ``<stem>.png`` and ``<stem>.svg`` with the two-panel information profile."""
    checked = _validated(series)
    colours = ordinal_colours(len(checked))
    fig, (acc_ax, mi_ax) = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE)
    try:
        _style(acc_ax, "Accessible information I_acc(Π_S : F) [bits]")
        _style(mi_ax, "Quantum mutual information I(S : F) [bits]")
        for colour, (label, profile) in zip(colours, checked, strict=True):
            xs = [0.0] + [row.m / profile.n_env for row in profile.rows]
            lower = [0.0] + [row.accessible_lower for row in profile.rows]
            upper = [0.0] + [row.accessible_upper for row in profile.rows]
            if any(u - lo > 1e-9 for lo, u in zip(lower, upper, strict=True)):
                acc_ax.fill_between(xs, lower, upper, color=colour, alpha=0.18, linewidth=0)
            _line(acc_ax, xs, lower, colour, label)
            _line(mi_ax, xs, [0.0] + [r.mutual_information for r in profile.rows], colour, label)
        entropy = checked[0][1].pointer_entropy
        threshold = (1 - delta) * entropy
        acc_ax.axhline(threshold, color=SECONDARY_INK, linewidth=0.75)
        acc_ax.annotate(
            f"(1 − δ)·H(Π_S), δ = {delta:g}",
            xy=(1.0, threshold),
            xytext=(0, -11),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color=SECONDARY_INK,
        )
        legend = fig.legend(
            *acc_ax.get_legend_handles_labels(),
            loc="upper center",
            ncol=len(checked),
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, 1.02),
        )
        for text in legend.get_texts():
            text.set_color(SECONDARY_INK)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        stem = Path(out_stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        paths = [stem.with_suffix(".png"), stem.with_suffix(".svg")]
        fig.savefig(paths[0], dpi=200)
        fig.savefig(paths[1])
        return paths
    finally:
        plt.close(fig)


__all__ = ["ORDINAL_BLUES", "plot_information_profiles", "series_label"]
