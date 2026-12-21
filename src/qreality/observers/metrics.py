"""Agreement and knowledge measures over observers' posteriors.

Per joint outcome (true value x, records d_1 … d_k) with posteriors p_o = P_o(· | d_o):

* agreement: 1 − mean pairwise total variation distance (headline, decided);
* jsd: mean pairwise Jensen–Shannon divergence in bits (secondary);
* knowledge K: mean over observers of p_o(x), the posterior on the true value;
* informed consensus C*: 1 if every p_o(x) ≥ 1 − δ, else 0;
* knowing fraction: share of observers with p_o(x) ≥ 1 − δ;
* MAP agreement: 1 if the observers' most probable values (ties within 1e-12 included)
  share a common value.

Pairwise measures need at least two observers and are None otherwise. Expectations are
weighted sums of these per-outcome values.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from qreality.observers.joint import FloatArray

KNOW_TOL = 1e-12
MAP_TIE_TOL = 1e-12
PAIRWISE = ("agreement", "jsd", "map_agreement")
METRICS = (
    "agreement",
    "jsd",
    "knowledge",
    "informed_consensus",
    "knowing_fraction",
    "map_agreement",
)


@dataclass(frozen=True)
class ConsensusMetrics:
    agreement: float | None
    jsd: float | None
    knowledge: float
    informed_consensus: float
    knowing_fraction: float
    map_agreement: float | None


def _entropy_bits(p: FloatArray) -> FloatArray:
    safe = np.where(p > 0, p, 1.0)
    return np.asarray(-(p * np.log2(safe)).sum(axis=-1), dtype=np.float64)


def knows(posterior_on_truth: FloatArray, delta: float) -> FloatArray:
    return np.asarray(posterior_on_truth >= 1 - delta - KNOW_TOL, dtype=np.float64)


def per_outcome(posts: list[FloatArray], truth: np.ndarray, delta: float) -> dict[str, FloatArray]:
    """Metric values per outcome. ``posts[o]`` has shape (outcomes, pointer values)."""
    rows = np.arange(truth.size)
    on_truth = np.stack([p[rows, truth] for p in posts])  # (observers, outcomes)
    knowing = knows(on_truth, delta)
    values: dict[str, FloatArray] = {
        "knowledge": on_truth.mean(axis=0),
        "informed_consensus": knowing.min(axis=0),
        "knowing_fraction": knowing.mean(axis=0),
    }
    if len(posts) > 1:
        pairs = list(itertools.combinations(posts, 2))
        tv = sum(0.5 * np.abs(a - b).sum(axis=1) for a, b in pairs) / len(pairs)
        jsd = sum(
            _entropy_bits((a + b) / 2) - (_entropy_bits(a) + _entropy_bits(b)) / 2 for a, b in pairs
        ) / len(pairs)
        # MAP sets: every value within MAP_TIE_TOL of the maximum; observers agree when
        # their sets share a value (so a rounding-level tie never decides agreement)
        near_max = [p >= p.max(axis=1, keepdims=True) - MAP_TIE_TOL for p in posts]
        shared = np.stack(near_max).all(axis=0).any(axis=1)
        values["agreement"] = 1.0 - np.asarray(tv, dtype=np.float64)
        values["jsd"] = np.clip(np.asarray(jsd, dtype=np.float64), 0.0, 1.0)
        values["map_agreement"] = shared.astype(np.float64)
    return values


def expectation(values: dict[str, FloatArray], weights: FloatArray) -> ConsensusMetrics:
    def mean(name: str) -> float | None:
        return float(np.dot(weights, values[name])) if name in values else None

    def required(name: str) -> float:
        return float(np.dot(weights, values[name]))

    return ConsensusMetrics(
        agreement=mean("agreement"),
        jsd=mean("jsd"),
        knowledge=required("knowledge"),
        informed_consensus=required("informed_consensus"),
        knowing_fraction=required("knowing_fraction"),
        map_agreement=mean("map_agreement"),
    )
