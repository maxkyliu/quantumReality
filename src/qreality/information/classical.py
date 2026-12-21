"""Classical information extracted from quantum states: Shannon, measurement MI, Holevo,
Helstrom and accessible information (docs/spec/definitions.md §3)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from qreality.information.entropy import von_neumann_entropy

ComplexArray = npt.NDArray[np.complex128]
PROB_TOL = 1e-9
EXACT_TOL = 1e-9
HELSTROM_MAX_QUBITS = 8
_GRID_POINTS = 4001
_GOLDEN = (math.sqrt(5) - 1) / 2


def shannon_entropy(probabilities: Sequence[float] | npt.NDArray[np.float64]) -> float:
    """H(p) = −Σ p log₂ p in bits for a probability distribution."""
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    if p.size == 0 or float(np.min(p)) < -PROB_TOL or abs(float(p.sum()) - 1.0) > PROB_TOL:
        raise ValueError(f"not a probability distribution: {p.tolist()[:8]}")
    positive = p[p > 0.0]
    return max(float(-(positive * np.log2(positive)).sum()), 0.0) + 0.0


def _check_priors(priors: Sequence[float], n_states: int) -> npt.NDArray[np.float64]:
    p = np.asarray(priors, dtype=np.float64)
    if p.shape != (n_states,):
        raise ValueError(f"need {n_states} priors, got {p.shape[0] if p.ndim else 0}")
    shannon_entropy(p)  # validates the distribution
    return p


def _joint_information(joint: npt.NDArray[np.float64]) -> float:
    """I(X:K) from a joint table P(x, k)."""
    joint = np.clip(joint, 0.0, None)
    joint = joint / joint.sum()
    return (
        max(
            shannon_entropy(joint.sum(axis=1))
            + shannon_entropy(joint.sum(axis=0))
            - shannon_entropy(joint.ravel()),
            0.0,
        )
        + 0.0
    )


def measurement_information(
    priors: Sequence[float], states: Sequence[npt.ArrayLike], povm: Sequence[npt.ArrayLike]
) -> float:
    """I(X:K) when state ``states[x]`` (prior ``priors[x]``) is measured with ``povm``."""
    p = _check_priors(priors, len(states))
    effects = [np.asarray(e, dtype=np.complex128) for e in povm]
    dim = effects[0].shape[0]
    if not np.allclose(sum(effects), np.eye(dim), atol=PROB_TOL):
        raise ValueError("POVM effects do not sum to the identity")
    joint = np.array(
        [
            [px * float(np.real(np.trace(e @ np.asarray(s, dtype=np.complex128)))) for e in effects]
            for px, s in zip(p, states, strict=True)
        ]
    )
    return _joint_information(joint)


def holevo_quantity(priors: Sequence[float], states: Sequence[npt.ArrayLike]) -> float:
    """χ = H(Σ p_x ρ_x) − Σ p_x H(ρ_x)."""
    p = _check_priors(priors, len(states))
    mats = [np.asarray(s, dtype=np.complex128) for s in states]
    average = sum(px * m for px, m in zip(p, mats, strict=True))
    value = von_neumann_entropy(average) - sum(
        px * von_neumann_entropy(m) for px, m in zip(p, mats, strict=True) if px > 0
    )
    return max(value, 0.0) + 0.0


def helstrom_povm(
    priors: Sequence[float], state0: npt.ArrayLike, state1: npt.ArrayLike
) -> list[ComplexArray]:
    """Projectors onto the positive and non-positive parts of p₀ρ₀ − p₁ρ₁."""
    p = _check_priors(priors, 2)
    gamma = p[0] * np.asarray(state0, dtype=np.complex128) - p[1] * np.asarray(
        state1, dtype=np.complex128
    )
    values, vectors = np.linalg.eigh(gamma)
    positive = vectors[:, values > 0]
    proj0 = positive @ positive.conj().T
    return [proj0, np.eye(gamma.shape[0], dtype=np.complex128) - proj0]


def _binary_mi(priors: npt.NDArray[np.float64], q0: float, q1: float) -> float:
    joint = np.array(
        [[priors[0] * q0, priors[0] * (1 - q0)], [priors[1] * q1, priors[1] * (1 - q1)]]
    )
    return _joint_information(joint)


def _xlogx(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    safe = np.where(values > 0.0, values, 1.0)
    return np.where(values > 0.0, values * np.log2(safe), 0.0)


def _binary_mi_grid(
    priors: npt.NDArray[np.float64], q0: npt.NDArray[np.float64], q1: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Vectorised I(X:K) for a two-outcome readout over many measurement angles."""
    joint = [priors[0] * q0, priors[0] * (1 - q0), priors[1] * q1, priors[1] * (1 - q1)]
    k0, k1 = joint[0] + joint[2], joint[1] + joint[3]
    h_x = -sum(_xlogx(np.full_like(q0, px)) for px in priors)
    h_k = -(_xlogx(k0) + _xlogx(k1))
    h_xk = -sum(_xlogx(j) for j in joint)
    return np.asarray(h_x + h_k - h_xk, dtype=np.float64)


def pure_binary_accessible(
    priors: Sequence[float], phi0: npt.ArrayLike, phi1: npt.ArrayLike
) -> float:
    """Accessible information of two pure states: optimal projective measurement in their span.

    The pair is rotated into real 2-D coordinates; the measurement angle is found by a grid
    search refined with golden-section search.
    """
    p = _check_priors(priors, 2)
    v0 = np.asarray(phi0, dtype=np.complex128)
    v1 = np.asarray(phi1, dtype=np.complex128)
    v0, v1 = v0 / np.linalg.norm(v0), v1 / np.linalg.norm(v1)
    overlap = abs(complex(np.vdot(v0, v1)))
    orthogonal = math.sqrt(max(0.0, 1.0 - overlap**2))
    if orthogonal < 1e-12:
        return 0.0

    def info(angle: float) -> float:
        q0 = math.cos(angle) ** 2
        q1 = (overlap * math.cos(angle) + orthogonal * math.sin(angle)) ** 2
        return _binary_mi(p, q0, q1)

    grid = np.linspace(0.0, math.pi, _GRID_POINTS)
    q0 = np.cos(grid) ** 2
    q1 = (overlap * np.cos(grid) + orthogonal * np.sin(grid)) ** 2
    best = int(np.argmax(_binary_mi_grid(p, q0, q1)))
    step = grid[1] - grid[0]
    lo, hi = grid[best] - step, grid[best] + step
    for _ in range(80):
        a, b = hi - _GOLDEN * (hi - lo), lo + _GOLDEN * (hi - lo)
        if info(a) >= info(b):
            hi = b
        else:
            lo = a
    return max(info((lo + hi) / 2), info(grid[best]))


@dataclass(frozen=True)
class AccessibleInfo:
    """Accessible information, or a bracket [lower, upper] when it is not known exactly."""

    lower: float
    upper: float
    exact: bool
    method: str


def basis_information(
    priors: npt.NDArray[np.float64], distributions: Sequence[npt.ArrayLike]
) -> float:
    """I(X:K) for a computational-basis readout with outcome distributions P(k|x)."""
    joint = np.array(
        [px * np.asarray(d, dtype=np.float64) for px, d in zip(priors, distributions, strict=True)]
    )
    return _joint_information(joint)


def _pure_vector(state: ComplexArray) -> ComplexArray | None:
    if state.ndim == 1:
        return state
    values, vectors = np.linalg.eigh(state)
    if values[-1] >= 1.0 - EXACT_TOL:
        return np.asarray(vectors[:, -1], dtype=np.complex128)
    return None


def accessible_information(
    priors: Sequence[float], states: Sequence[npt.ArrayLike]
) -> AccessibleInfo:
    """I_acc for an ensemble of state vectors or density matrices (spec §3)."""
    p = _check_priors(priors, len(states))
    kept = [
        (px, np.asarray(s, dtype=np.complex128))
        for px, s in zip(p, states, strict=True)
        if px > 1e-15
    ]
    if len(kept) <= 1:
        return AccessibleInfo(0.0, 0.0, True, "single-branch")
    weights = np.array([px for px, _ in kept]) / sum(px for px, _ in kept)
    if len(kept) == 2:
        vectors = [_pure_vector(s) for _, s in kept]
        if vectors[0] is not None and vectors[1] is not None:
            value = pure_binary_accessible(weights, vectors[0], vectors[1])
            return AccessibleInfo(value, value, True, "pure-binary")
    mats = [s if s.ndim == 2 else np.outer(s, s.conj()) for _, s in kept]
    upper = holevo_quantity(weights, mats)
    lower = basis_information(weights, [np.real(np.diag(m)) for m in mats])
    method = "basis"
    dim = mats[0].shape[0]
    if len(mats) == 2 and dim <= 2**HELSTROM_MAX_QUBITS:
        helstrom = measurement_information(weights, mats, helstrom_povm(weights, *mats))
        if helstrom > lower:
            lower, method = helstrom, "helstrom"
    lower = min(lower, upper)
    return AccessibleInfo(lower, upper, upper - lower <= EXACT_TOL, method)
