"""The Experiment 7 figure: what survives noise.

Small multiples: one row per noise kind (the facet), three columns: R_δ on its own
0…N axis, then K and C* on [0, 1]. Series are readout-error values, an ordered quantity,
so they take the ordinal blue ramp. A point where no fragment reaches the threshold
(R_δ undefined, "not redundant") is drawn at 0 with a hollow marker, and the panel says so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from qreality.viz.consensus import _save, _unit_axis, _x_label, _x_value
from qreality.viz.decoherence import SECONDARY_INK, SURFACE, _style_axes, ordinal_colours

Row = Mapping[str, object]
REDUNDANCY = ("redundancy", "redundancy R_δ")
NOT_REDUNDANT_NOTE = "Hollow markers at 0 = not redundant: no fragment reaches (1 − δ)·H(Π_S)."
UNIT_PANELS = (
    ("knowledge", "knowledge K"),
    ("informed_consensus", "informed consensus C*"),
)


def _groups(rows: Sequence[Row], path: str | None) -> dict[object, list[Row]]:
    groups: dict[object, list[Row]] = {}
    for row in rows:
        groups.setdefault(row[path] if path else None, []).append(row)
    return groups


def _draw_panel(
    ax: Axes,
    series: dict[object, list[Row]],
    colours: Sequence[str],
    metric: str,
    x_path: str,
    series_path: str | None,
) -> None:
    for (key, members), colour in zip(series.items(), colours, strict=True):
        pts = sorted(
            ((_x_value(x_path, r[x_path]), r.get(metric)) for r in members), key=lambda pt: pt[0]
        )
        ys = [0.0 if y is None else float(y) for _, y in pts]  # type: ignore[arg-type]
        xs = [x for x, _ in pts]
        label = None if series_path is None else f"{series_path.rsplit('.', 1)[-1]} = {key}"
        ax.plot(xs, ys, color=colour, linewidth=2, label=label)
        defined = [raw is not None for _, raw in pts]
        for keep, face in ((True, colour), (False, SURFACE)):
            px = [x for x, ok in zip(xs, defined, strict=True) if ok is keep]
            py = [y for y, ok in zip(ys, defined, strict=True) if ok is keep]
            if px:  # filled where R_δ is defined, hollow where it is not
                ax.scatter(
                    px,
                    py,
                    s=28,
                    facecolors=face,
                    edgecolors=colour if not keep else SURFACE,
                    linewidths=1.5,
                    zorder=3,
                )


def plot_robustness(
    rows: Sequence[Row],
    out_stem: str | Path,
    facet_path: str,
    x_path: str,
    series_path: str | None,
    n_env: int,
) -> list[Path]:
    """One row of panels (R_δ, K, C*) per value of ``facet_path``; saves PNG and SVG."""
    if not rows:
        raise ValueError("no rows to plot")
    if all(row.get("knowledge") is None for row in rows):
        raise ValueError("plot 'robustness' needs observers in the sweep's base config")
    facets = _groups(rows, facet_path)
    n_series = len(_groups(rows, series_path))
    colours = ordinal_colours(n_series) if n_series > 1 else [ordinal_colours(3)[1]]
    panels = (REDUNDANCY, *UNIT_PANELS)
    fig, axes = plt.subplots(
        len(facets),
        len(panels),
        figsize=(11, 2.9 * len(facets)),
        facecolor=SURFACE,
        squeeze=False,
    )
    try:
        for ax_row, (facet, members) in zip(axes, facets.items(), strict=True):
            series = _groups(members, series_path)
            for ax, (metric, title) in zip(ax_row, panels, strict=True):
                _draw_panel(ax, series, colours[: len(series)], metric, x_path, series_path)
                _style_axes(ax, f"{str(facet).replace('_', ' ')} · {title}")
                ax.set_xlabel(_x_label(x_path), color=SECONDARY_INK, fontsize=9)
                if metric == "redundancy":
                    ax.set_ylim(-0.3, n_env + 0.4)
                else:
                    _unit_axis(ax)
        if series_path is not None:
            fig.legend(
                *axes[0][0].get_legend_handles_labels(),
                loc="upper center",
                ncol=n_series,
                frameon=False,
                fontsize=8,
                labelcolor=SECONDARY_INK,
                bbox_to_anchor=(0.5, 1.03),
            )
        fig.tight_layout()
        fig.text(0.0, -0.01, NOT_REDUNDANT_NOTE, fontsize=8, color=SECONDARY_INK, ha="left")
        return _save(fig, out_stem)
    finally:
        plt.close(fig)
