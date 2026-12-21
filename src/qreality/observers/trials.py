"""Seeded trials drawn from the joint Born-rule table, with an evidence log.

Each trial draws the true pointer value and every observer's record together from one
joint distribution (D4). The evidence log says, per observer, which qubits it read, at
which step, what it saw and what it then believed. Sampled metric means come with 95%
percentile-bootstrap confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from qreality.observers.joint import FloatArray, JointTable
from qreality.observers.metrics import per_outcome

TRIAL_STREAM = 101
BOOTSTRAP_STREAM = 202
BOOTSTRAP_RESAMPLES = 1000
CI_LEVEL = 0.95
BOOTSTRAP_CHUNK = 100  # resamples drawn at once, to bound memory
MAX_LOGGED_TRIALS = 1000  # evidence-log entries kept; metrics use every trial


@dataclass(frozen=True)
class Observation:
    observer: str
    step: int
    qubits: tuple[str, ...]
    record: str  # bits in fragment order; "" for an empty fragment
    posterior: tuple[float, ...]


@dataclass(frozen=True)
class Trial:
    index: int
    true_value: int
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class Estimate:
    mean: float
    ci_low: float
    ci_high: float
    n: int


def bootstrap_means(values: dict[str, FloatArray], seed: int) -> dict[str, FloatArray]:
    """Resampled means of every metric, drawn in chunks so memory stays O(chunk · n)."""
    n = next(iter(values.values())).size
    rng = np.random.default_rng([seed, BOOTSTRAP_STREAM])
    means: dict[str, list[FloatArray]] = {name: [] for name in values}
    for start in range(0, BOOTSTRAP_RESAMPLES, BOOTSTRAP_CHUNK):
        rows = min(BOOTSTRAP_CHUNK, BOOTSTRAP_RESAMPLES - start)
        idx = rng.integers(0, n, size=(rows, n))
        for name, v in values.items():
            means[name].append(v[idx].mean(axis=1))
    return {name: np.concatenate(chunks) for name, chunks in means.items()}


def estimate(values: FloatArray, means: FloatArray) -> Estimate:
    """Sample mean with a percentile-bootstrap interval. The interval is widened to
    contain the mean, which only matters for degenerate (near-constant) samples."""
    tail = (1 - CI_LEVEL) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    mean = float(values.mean())
    return Estimate(mean, min(float(low), mean), max(float(high), mean), int(values.size))


def _record(index: int, width: int) -> str:
    return format(index, f"0{width}b") if width else ""


def sample_trials(
    table: JointTable,
    posts: list[FloatArray],
    steps: tuple[int, ...],
    n_trials: int,
    seed: int,
    delta: float,
) -> tuple[tuple[Trial, ...], dict[str, Estimate], npt.NDArray[np.int_]]:
    """Draw ``n_trials`` joint outcomes. Returns the evidence log (the first
    ``MAX_LOGGED_TRIALS`` trials), metrics estimated from all of them, and the drawn
    flat indices into the joint table (for filter counts)."""
    rng = np.random.default_rng([seed, TRIAL_STREAM])
    flat = table.probs.ravel()
    drawn = rng.choice(flat.size, size=n_trials, p=flat / flat.sum())
    coords = np.unravel_index(drawn, table.probs.shape)
    truth = np.asarray(coords[0])
    gathered = [post[coords[o + 1]] for o, post in enumerate(posts)]
    trials = tuple(
        Trial(
            index=t,
            true_value=int(truth[t]),
            observations=tuple(
                Observation(
                    observer=observer.name,
                    step=steps[o],
                    qubits=tuple(str(ref) for ref in observer.fragment),
                    record=_record(int(coords[o + 1][t]), len(observer.fragment)),
                    posterior=tuple(float(v) for v in gathered[o][t]),
                )
                for o, observer in enumerate(table.observers)
            ),
        )
        for t in range(min(n_trials, MAX_LOGGED_TRIALS))
    )
    values = per_outcome(gathered, truth, delta)
    means = bootstrap_means(values, seed)
    estimates = {name: estimate(v, means[name]) for name, v in values.items()}
    return trials, estimates, np.asarray(drawn, dtype=np.int_)
