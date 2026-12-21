"""Joint Born-rule distribution of the pointer outcome and every observer's record (D4).

Each observer measures each qubit of its fragment along an axis at ``basis_angle`` in the
X–Z plane (0 = Z, the pointer basis; pi/2 = X) and each bit is then flipped with
probability ``readout_error``. The system register is measured in the pointer
(computational) basis. Fragments are disjoint, so all of this is one joint measurement of
the global state, and the observers' records stay mutually consistent and consistent
with the true pointer value.

Observation time: by default an observer reads as soon as its record is complete (the
last step acting on its fragment). It may read later via ``observe_at_step``, but never
while a later step still acts on its fragment. A local measurement then commutes with
every later operation, so reading early and reading at the end give the same joint
distribution. The delay between a record and its delivery is handled by ``schedule``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from qreality.config import ExperimentConfig, ObserverConfig, QubitRef
from qreality.information import GlobalState
from qreality.physics import partial_trace, ry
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


def record_completion(config: ExperimentConfig, observer: ObserverConfig) -> int:
    """The last step that acts on the observer's fragment (0 if none does): from then on
    the fragment's record exists and no longer changes."""
    fragment = set(observer.fragment)
    touched = _touched_qubits(config)
    return max(
        (i for i, (_, qubits) in enumerate(touched, start=1) if fragment & qubits), default=0
    )


def observation_steps(config: ExperimentConfig) -> tuple[int, ...]:
    """The step at which each observer reads its fragment: ``observe_at_step``, or by
    default the step at which its record is complete (``record_completion``).

    Raises:
        ValueError: if an observer reads after the last step, or before a later step that
            still acts on its fragment.
    """
    touched = _touched_qubits(config)
    last = len(touched)
    steps: list[int] = []
    for observer in config.observers:
        step = (
            record_completion(config, observer)
            if observer.observe_at_step is None
            else observer.observe_at_step
        )
        if step > last:
            raise ValueError(
                f"observer {observer.name} reads at step {step}, but the run has only {last} steps"
            )
        fragment = set(observer.fragment)
        for later, (label, qubits) in enumerate(touched[step:], start=step + 1):
            if fragment & qubits:
                raise ValueError(
                    f"observer {observer.name} reads at step {step}, but step {later} "
                    f"({label}) still acts on its fragment; read once the record is complete "
                    "and use delivery_delay to model latency (Experiment 4)"
                )
        steps.append(step)
    return tuple(steps)


def _flip(eps: float) -> FloatArray:
    return np.array([[1 - eps, eps], [eps, 1 - eps]], dtype=np.float64)


def _measured_probabilities(
    gs: GlobalState, keep: list[int], rotations: dict[int, float]
) -> FloatArray:
    """Computational-basis probabilities of the ``keep`` qubits (axes in ``keep`` order)
    after rotating each measured qubit's axis onto Z.

    Mixed states are reduced to the kept qubits *before* rotating, so the cost scales
    with the observed register, not the whole system (rotations on kept qubits commute
    with tracing out the others).
    """
    n = gs.n_qubits
    if gs.is_pure:
        psi = gs.state
        for qubit, angle in rotations.items():
            psi = apply_single(psi, ry(-angle), qubit, n)
        probs = (np.abs(psi) ** 2).reshape([2] * n)
        dropped = tuple(q for q in range(n) if q not in keep)
        marginal = probs.sum(axis=dropped) if dropped else probs
        order = sorted(keep)
        tensor = np.transpose(marginal, [order.index(q) for q in keep])
    else:
        rho = (
            gs.state
            if len(keep) == n and keep == sorted(keep)
            else partial_trace(gs.state, keep, n)
        )
        m = len(keep)
        for qubit, angle in rotations.items():
            rho = apply_single_density(rho, ry(-angle), keep.index(qubit), m)
        tensor = np.diagonal(rho).real.reshape([2] * m)
    clipped: FloatArray = np.asarray(np.clip(tensor, 0.0, None), dtype=np.float64)
    return clipped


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
    keep = list(range(n_s)) + [q for frag in fragments for q in frag]
    marginal = _measured_probabilities(gs, keep, rotations)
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
