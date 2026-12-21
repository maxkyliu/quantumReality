"""Experiment 5, filtering and post-selection.

A filter selects joint outcomes by a declared condition on one observer
(``qreality.config.filters``). Its report shows how much was thrown away (exact
selection rate, and kept/excluded trial counts) next to the full and conditional
distributions of the pointer value and of the observer metrics. A conditional
distribution that differs from the full one is a selection effect: the underlying
process, and the unfiltered results, are untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from qreality.config import ExperimentConfig, FilterConfig
from qreality.observers.joint import FloatArray, JointTable
from qreality.observers.metrics import KNOW_TOL, MAP_TIE_TOL, ConsensusMetrics, exact_metrics

BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class FilterReport:
    name: str
    description: str
    selection_rate: float  # exact probability that a run passes the filter
    n_selected: int  # sampled trials kept
    n_excluded: int  # sampled trials excluded (negative control: always reported)
    full_pointer: tuple[float, ...]
    conditional_pointer: tuple[float, ...] | None  # None when nothing is selected
    full: ConsensusMetrics | None  # None when the table is too large to enumerate
    conditional: ConsensusMetrics | None


def _record_mask(post: FloatArray, f: FilterConfig, delta: float) -> BoolArray:
    """Which of the observer's records pass ``f``. ``post`` is its (records, values)
    posterior table; the result has shape (records,). Records with zero probability keep
    the prior as posterior; they may pass ``map`` or ``confident`` but carry no weight."""
    if f.kind == "record":
        selected = np.zeros(post.shape[0], dtype=bool)
        selected[int(str(f.value), 2) if f.value else 0] = True
        return selected
    if f.kind == "map":
        near_max = post >= post.max(axis=1, keepdims=True) - MAP_TIE_TOL
        return np.asarray(near_max[:, int(f.value or 0)], dtype=bool)
    return np.asarray(post.max(axis=1) >= 1 - delta - KNOW_TOL, dtype=bool)


def _observer_records(
    config: ExperimentConfig, posts: list[FloatArray], f: FilterConfig
) -> tuple[int, BoolArray]:
    index = [o.name for o in config.observers].index(f.observer)
    return index, _record_mask(posts[index], f, config.analysis.delta)


def outcome_mask(
    config: ExperimentConfig, table: JointTable, posts: list[FloatArray], f: FilterConfig
) -> BoolArray:
    """Boolean array shaped like the joint table: True where the filter keeps the outcome."""
    index, records = _observer_records(config, posts, f)
    shape = [1] * table.probs.ndim
    shape[index + 1] = records.size
    return np.broadcast_to(records.reshape(shape), table.probs.shape)


def _pointer(probs: FloatArray) -> FloatArray:
    return np.asarray(probs.reshape(probs.shape[0], -1).sum(axis=1), dtype=np.float64)


def filter_reports(
    config: ExperimentConfig,
    table: JointTable,
    posts: list[FloatArray],
    drawn: npt.NDArray[np.int_],
    exact: bool,
) -> tuple[FilterReport, ...]:
    delta = config.analysis.delta
    full_pointer = tuple(float(v) for v in _pointer(table.probs))
    full = exact_metrics(table, posts, delta) if exact else None
    reports = []
    for f in config.filters:
        mask = outcome_mask(config, table, posts, f)
        kept = np.where(mask, table.probs, 0.0)
        rate = float(kept.sum())
        index, records = _observer_records(config, posts, f)
        drawn_records = np.unravel_index(drawn, table.probs.shape)[index + 1]
        n_selected = int(records[drawn_records].sum())
        reports.append(
            FilterReport(
                name=f.name,
                description=f.describe(),
                selection_rate=rate,
                n_selected=n_selected,
                n_excluded=int(drawn.size) - n_selected,
                full_pointer=full_pointer,
                conditional_pointer=(
                    tuple(float(v) for v in _pointer(kept) / rate) if rate > 0 else None
                ),
                full=full,
                conditional=exact_metrics(table, posts, delta, mask=mask) if exact else None,
            )
        )
    return tuple(reports)
