"""Figures. Importing this package needs matplotlib (the ``plot`` extra)."""

from qreality.viz.decoherence import ORDINAL_BLUES, check_plottable, plot_sweep
from qreality.viz.information import plot_information_profiles, series_label

__all__ = [
    "ORDINAL_BLUES",
    "check_plottable",
    "plot_information_profiles",
    "plot_sweep",
    "series_label",
]
