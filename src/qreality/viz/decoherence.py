"""Static figures (PNG + SVG) for decoherence sweeps such as Experiment 1.

Design: three small multiples, one per measure (|ρ₀₁|, purity, H(S)), each with its own
single y-axis, sharing the x-axis θ/π. Series are environment sizes N, an ordered
quantity, so they use an ordinal one-hue blue ramp (validated with the dataviz
palette validator: monotone lightness, light end ≥ 2:1 on white). Interactive
hover versions belong to the Phase 4 UI; these are export figures.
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

# Ordinal blue ramp, light → dark (reference palette steps 250, 400, 500, 600, 700).
ORDINAL_BLUES = ("#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
SURFACE = "#ffffff"
PRIMARY_INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

X_PATH = "interaction.uniform_theta"
SERIES_PATH = "environment.n_qubits"
PANELS = (
    ("pointer_coherence", "Pointer coherence |ρ₀₁|"),
    ("purity", "Purity Tr(ρ²)"),
    ("entropy", "Entropy H(S) [bits]"),
)


def _series(
    rows: Sequence[Mapping[str, object]], x_path: str, series_path: str
) -> dict[object, list[Mapping[str, object]]]:
    if not rows:
        raise ValueError("no rows to plot")
    needed = {x_path, series_path, *(metric for metric, _ in PANELS)}
    missing = needed - set(rows[0])
    if missing:
        raise ValueError(f"rows are missing column(s) {sorted(missing)}")
    for metric, _ in PANELS:
        if any(row.get(metric) is None for row in rows):
            raise ValueError(f"column {metric!r} has missing values; cannot plot it")
    groups: dict[object, list[Mapping[str, object]]] = {}
    for row in rows:
        groups.setdefault(row[series_path], []).append(row)
    ordinal_colours(len(groups))  # fail on too many series before anything is drawn
    return groups


def check_plottable(
    rows: Sequence[Mapping[str, object]], x_path: str = X_PATH, series_path: str = SERIES_PATH
) -> None:
    """Raise ValueError if ``plot_sweep`` would refuse ``rows``; draws nothing."""
    _series(rows, x_path, series_path)


def ordinal_colours(n: int) -> list[str]:
    if n <= len(ORDINAL_BLUES):
        # spread across the ramp so few series still span light → dark
        picks = [round(i * (len(ORDINAL_BLUES) - 1) / max(n - 1, 1)) for i in range(n)]
        return [ORDINAL_BLUES[i] for i in picks]
    raise ValueError(f"{n} series exceed the {len(ORDINAL_BLUES)}-step ramp; facet instead")


def _style_axes(ax: Axes, title: str) -> None:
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
    ax.set_xlabel("Coupling θ / π", color=SECONDARY_INK, fontsize=9)


def plot_sweep(
    rows: Sequence[Mapping[str, object]],
    out_stem: str | Path,
    x_path: str = X_PATH,
    series_path: str = SERIES_PATH,
) -> list[Path]:
    """Draw the three-panel decoherence figure and save ``<stem>.png`` and ``<stem>.svg``."""
    groups = _series(rows, x_path, series_path)
    colours = ordinal_colours(len(groups))
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 3.4), facecolor=SURFACE)
    try:
        return _draw_and_save(fig, axes, groups, colours, out_stem, x_path)
    finally:
        plt.close(fig)


def _draw_and_save(
    fig: Figure,
    axes: Sequence[Axes],
    groups: dict[object, list[Mapping[str, object]]],
    colours: list[str],
    out_stem: str | Path,
    x_path: str,
) -> list[Path]:
    for ax, (metric, title) in zip(axes, PANELS, strict=True):
        _style_axes(ax, title)
        for colour, (series, members) in zip(colours, groups.items(), strict=True):
            ordered = sorted(members, key=lambda r: float(r[x_path]))  # type: ignore[arg-type]
            xs = [float(r[x_path]) / math.pi for r in ordered]  # type: ignore[arg-type]
            ys = [float(r[metric]) for r in ordered]  # type: ignore[arg-type]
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
                label=f"N = {series}",
            )
    legend = fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=len(groups),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 1.02),
    )
    for text in legend.get_texts():
        text.set_color(SECONDARY_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".svg")]
    fig.savefig(paths[0], dpi=200)
    fig.savefig(paths[1])
    return paths
