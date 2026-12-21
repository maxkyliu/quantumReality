"""State preparation. Qubit 0 is the leftmost tensor factor (big-endian)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from qreality.physics._types import ComplexArray

_R = 1 / math.sqrt(2)
_SINGLE: MappingProxyType[str, tuple[complex, complex]] = MappingProxyType(
    {
        "zero": (1.0, 0.0),
        "one": (0.0, 1.0),
        "plus": (_R, _R),
        "minus": (_R, -_R),
    }
)


def single_qubit_state(label: str) -> ComplexArray:
    """Return |0⟩, |1⟩, |+⟩ or |−⟩ for the labels zero, one, plus, minus."""
    try:
        return np.array(_SINGLE[label], dtype=np.complex128)
    except KeyError:
        raise ValueError(
            f"unknown single-qubit state {label!r}: expected one of {sorted(_SINGLE)}"
        ) from None


def product_state(labels: Sequence[str]) -> ComplexArray:
    """Tensor product of single-qubit states, the first label being qubit 0."""
    if not labels:
        raise ValueError("a product state needs at least one qubit")
    psi = single_qubit_state(labels[0])
    for label in labels[1:]:
        psi = np.asarray(np.kron(psi, single_qubit_state(label)), dtype=np.complex128)
    return psi


def to_density(psi: npt.ArrayLike) -> ComplexArray:
    """|ψ⟩⟨ψ| for a state vector."""
    vec = np.asarray(psi, dtype=np.complex128)
    return np.outer(vec, vec.conj())
