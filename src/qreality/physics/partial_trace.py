"""Partial traces for pure and mixed states.

``keep`` lists the qubits to keep; the result's tensor factors follow that order.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from qreality.physics._types import ComplexArray, as_density, as_state, check_keep


def reduced_density_matrix(psi: npt.ArrayLike, keep: Sequence[int], n_qubits: int) -> ComplexArray:
    """ρ_keep = Tr_rest |ψ⟩⟨ψ|, computed without forming the full density matrix."""
    vec = as_state(psi, n_qubits)
    kept = check_keep(keep, n_qubits)
    rest = [q for q in range(n_qubits) if q not in kept]
    matrix = np.transpose(vec.reshape([2] * n_qubits), kept + rest).reshape(2 ** len(kept), -1)
    return matrix @ matrix.conj().T


def partial_trace(rho: npt.ArrayLike, keep: Sequence[int], n_qubits: int) -> ComplexArray:
    """ρ_keep = Tr_rest ρ for a density matrix on ``n_qubits`` qubits."""
    mat = as_density(rho, n_qubits)
    kept = check_keep(keep, n_qubits)
    rest = [q for q in range(n_qubits) if q not in kept]
    tensor = mat.reshape([2] * (2 * n_qubits))
    order = kept + rest + [n_qubits + q for q in kept] + [n_qubits + q for q in rest]
    dk, dr = 2 ** len(kept), 2 ** len(rest)
    grouped = np.transpose(tensor, order).reshape(dk, dr, dk, dr)
    return np.asarray(np.einsum("arbr->ab", grouped), dtype=np.complex128)
