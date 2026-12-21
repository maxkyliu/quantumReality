"""Joint Born-rule distribution of the pointer outcome and every observer's record (D4).

Each observer measures each qubit of its fragment along an axis at ``basis_angle`` in the
X–Z plane (0 = Z, the pointer basis; pi/2 = X) and each bit is then flipped with
probability ``readout_error``. The system register is measured in the pointer
(computational) basis. Fragments are disjoint, so all of this is one joint measurement of
the global state, and the observers' records stay mutually consistent and consistent
with the true pointer value.

Observation time: an observer may read at ``observe_at_step``, but only when no later
step acts on its fragment. A local measurement then commutes with every later operation,
so reading it early and reading it at the end give the same joint distribution. Reading
a fragment that is still changing needs delayed-access scheduling (Experiment 4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from qreality.config import ExperimentConfig, ObserverConfig, QubitRef
from qreality.information import GlobalState
from qreality.physics import ry
from qreality.physics.builder import channel_label, coupling_label
from qreality.physics.density import apply_single_density
from qreality.physics.gates import apply_single

FloatArray = npt.NDArray[np.float64]
# Entries below this are floating-point residue (e.g. from the density route), not physics.
TABLE_FLOOR = 1e-13


@dataclass(frozen=True)
class JointTable:
    """``probs[x, d_1, ..., d_k]``: P(pointer value x and observer records d_1 … d_k).

    Record index ``d_o`` reads the fragment's bits in the order the fragment lists them,
    first qubit most significant.
    """

    probs: FloatArray
    observers: tuple[ObserverConfig, ...]
    fragments: tuple[tuple[int, ...], ...]  # global qubit indices per observer


def _touched_qubits(config: ExperimentConfig) -> list[tuple[str, frozenset[QubitRef]]]:
    """(label, qubits acted on) for steps 1, 2, … in the order ``evolve`` applies them."""
    steps = [
        (coupling_label(c), frozenset({c.control, c.target})) for c in config.resolved_couplings()
    ]
    steps += [(channel_label(ch), frozenset(ch.qubits)) for ch in config.noise.channels]
    return steps


def observation_steps(config: ExperimentConfig) -> tuple[int, ...]:
    """The step at which each observer reads its fragment (default: the final step).

    Raises:
        ValueError: if an observer reads after the last step, or before a later step that
            still acts on its fragment.
    """
    touched = _touched_qubits(config)
    last = len(touched)
    steps: list[int] = []
    for observer in config.observers:
        step = last if observer.observe_at_step is None else observer.observe_at_step
        if step > last:
            raise ValueError(
                f"observer {observer.name} reads at step {step}, but the run has only {last} steps"
            )
        fragment = set(observer.fragment)
        for later, (label, qubits) in enumerate(touched[step:], start=step + 1):
            if fragment & qubits:
                raise ValueError(
                    f"observer {observer.name} reads at step {step}, but step {later} "
                    f"({label}) still acts on its fragment; reading a fragment before it stops "
                    "changing needs delayed-access scheduling (Experiment 4, not yet supported)"
                )
        steps.append(step)
    return tuple(steps)


def _flip(eps: float) -> FloatArray:
    return np.array([[1 - eps, eps], [eps, 1 - eps]], dtype=np.float64)


def _computational_probabilities(gs: GlobalState, rotations: dict[int, float]) -> FloatArray:
    """Diagonal of the state after rotating each measured qubit's axis onto Z."""
    n = gs.n_qubits
    state = gs.state
    for qubit, angle in rotations.items():
        gate = ry(-angle)
        state = (
            apply_single(state, gate, qubit, n)
            if gs.is_pure
            else apply_single_density(state, gate, qubit, n)
        )
    diag = np.abs(state) ** 2 if gs.is_pure else np.diagonal(state).real
    return np.clip(np.asarray(diag, dtype=np.float64), 0.0, None).reshape([2] * n)


def joint_distribution(gs: GlobalState, config: ExperimentConfig) -> JointTable:
    """The joint table of the pointer outcome and every observer's (noisy) record."""
    n_s = config.system.n_qubits
    fragments = tuple(
        tuple(config.global_index(ref) for ref in o.fragment) for o in config.observers
    )
    if len({q for frag in fragments for q in frag}) != sum(len(f) for f in fragments):
        raise ValueError("observer fragments overlap")  # the schema forbids this already
    rotations = {
        q: o.basis_angle
        for o, frag in zip(config.observers, fragments, strict=True)
        for q in frag
        if o.basis_angle != 0.0
    }
    probs = _computational_probabilities(gs, rotations)
    keep = list(range(n_s)) + [q for frag in fragments for q in frag]
    dropped = tuple(q for q in range(gs.n_qubits) if q not in keep)
    marginal = probs.sum(axis=dropped) if dropped else probs
    order = sorted(keep)
    marginal = np.transpose(marginal, [order.index(q) for q in keep])
    axis = n_s
    for observer, frag in zip(config.observers, fragments, strict=True):
        if observer.readout_error > 0.0:
            flip = _flip(observer.readout_error)
            for offset in range(len(frag)):
                moved = np.moveaxis(marginal, axis + offset, 0)
                marginal = np.moveaxis(np.tensordot(flip, moved, axes=1), 0, axis + offset)
        axis += len(frag)
    shape = (2**n_s, *(2 ** len(frag) for frag in fragments))
    table = np.ascontiguousarray(marginal).reshape(shape)
    table = np.where(table < TABLE_FLOOR, 0.0, table)
    return JointTable(table / table.sum(), config.observers, fragments)
