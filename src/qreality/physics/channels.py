"""Single-qubit noise channels in Kraus form (docs/spec/definitions.md §5).

These are physical (environmental) channels. Detector readout noise is classical and
belongs to the observer layer, not here.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from qreality.physics._types import ComplexArray
from qreality.physics.density import kraus_sum
from qreality.physics.gates import PAULI_I, PAULI_X, PAULI_Y, PAULI_Z

CHANNEL_KINDS = ("dephasing", "depolarising", "amplitude_damping")


def kraus_operators(kind: str, p: float) -> list[ComplexArray]:
    """Kraus operators of a named channel with strength ``p`` in [0, 1].

    - dephasing(p): ρ₀₁ → (1 − 2p) ρ₀₁
    - depolarising(p): ρ → (1 − p) ρ + p I/2
    - amplitude_damping(g = p): |1⟩ decays to |0⟩ with probability g
    """
    if not 0.0 <= p <= 1.0:  # also rejects NaN
        raise ValueError(f"channel strength must be a probability in [0, 1], got {p}")
    if kind == "dephasing":
        return [math.sqrt(1 - p) * PAULI_I, math.sqrt(p) * PAULI_Z]
    if kind == "depolarising":
        # (1 − p)ρ + p I/2 = (1 − 3p/4)ρ + (p/4)(XρX + YρY + ZρZ)
        return [math.sqrt(1 - 3 * p / 4) * PAULI_I] + [
            math.sqrt(p / 4) * pauli for pauli in (PAULI_X, PAULI_Y, PAULI_Z)
        ]
    if kind == "amplitude_damping":
        return [
            np.array([[1, 0], [0, math.sqrt(1 - p)]], dtype=np.complex128),
            np.array([[0, math.sqrt(p)], [0, 0]], dtype=np.complex128),
        ]
    raise ValueError(f"unknown channel {kind!r}: expected one of {CHANNEL_KINDS}")


def apply_channel(
    rho: npt.ArrayLike, kind: str, p: float, qubit: int, n_qubits: int
) -> ComplexArray:
    """Apply the named channel to one qubit of an n-qubit density matrix."""
    return kraus_sum(rho, kraus_operators(kind, p), qubit, n_qubits)
