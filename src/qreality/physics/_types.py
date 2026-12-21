"""Shared array types and argument checks for the physics layer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

ComplexArray = npt.NDArray[np.complex128]


def as_state(psi: npt.ArrayLike, n_qubits: int) -> ComplexArray:
    """Return ``psi`` as a complex vector of length 2**n_qubits, or raise ValueError."""
    if n_qubits < 1:
        raise ValueError(f"need at least one qubit, got {n_qubits}")
    vec = np.asarray(psi, dtype=np.complex128)
    if vec.shape != (2**n_qubits,):
        raise ValueError(
            f"state length {vec.shape} does not match {n_qubits} qubit(s) (expected {2**n_qubits})"
        )
    return vec


def as_density(rho: npt.ArrayLike, n_qubits: int) -> ComplexArray:
    """Return ``rho`` as a complex (2**n, 2**n) matrix, or raise ValueError."""
    mat = np.asarray(rho, dtype=np.complex128)
    dim = 2**n_qubits
    if mat.shape != (dim, dim):
        raise ValueError(f"density matrix shape {mat.shape} does not match {n_qubits} qubit(s)")
    return mat


def check_qubit(index: int, n_qubits: int) -> None:
    if not 0 <= index < n_qubits:
        raise ValueError(f"qubit index {index} is outside 0..{n_qubits - 1}")


def check_keep(keep: Sequence[int], n_qubits: int) -> list[int]:
    kept = list(keep)
    if len(set(kept)) != len(kept):
        raise ValueError(f"keep lists a qubit twice: {kept}")
    for q in kept:
        if not 0 <= q < n_qubits:
            raise ValueError(f"keep index {q} is outside 0..{n_qubits - 1}")
    return kept
