"""Figures. Importing this package needs matplotlib (the ``plot`` extra)."""

from qreality.viz.consensus import (
    FEEDBACK_PANELS,
    plot_consensus_stages,
    plot_consensus_sweep,
)
from qreality.viz.decoherence import ORDINAL_BLUES, check_plottable, plot_sweep
from qreality.viz.information import plot_information_profiles, series_label
from qreality.viz.robustness import plot_robustness
from qreality.viz.timeline import plot_timeline

__all__ = [
    "FEEDBACK_PANELS",
    "ORDINAL_BLUES",
    "check_plottable",
    "plot_consensus_stages",
    "plot_consensus_sweep",
    "plot_information_profiles",
    "plot_robustness",
    "plot_sweep",
    "plot_timeline",
    "series_label",
]
