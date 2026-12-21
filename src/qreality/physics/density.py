"""Unitary evolution of density matrices: ρ → U ρ U†.

A density matrix on n qubits is handled as a tensor with 2n axes: axis q is the row
index of qubit q and axis n + q its column index. U acts on the row axes and U* on the
column axes.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from qreality.physics._types import ComplexArray, as_density, check_qubit
from qreality.physics.gates import as_gate, check_pair, tensor_controlled, tensor_single


def apply_single_density(
    rho: npt.ArrayLike, gate: npt.ArrayLike, qubit: int, n_qubits: int
) -> ComplexArray:
    """U ρ U† for a 2x2 ``gate`` on ``qubit``."""
    mat = as_gate(gate)
    check_qubit(qubit, n_qubits)
    tensor = as_density(rho, n_qubits).reshape([2] * (2 * n_qubits))
    tensor = tensor_single(tensor, mat, qubit)
    tensor = tensor_single(tensor, mat.conj(), n_qubits + qubit)
    return tensor.reshape(2**n_qubits, 2**n_qubits)


def apply_controlled_density(
    rho: npt.ArrayLike, gate: npt.ArrayLike, control: int, target: int, n_qubits: int
) -> ComplexArray:
    """U ρ U† for ``gate`` on ``target`` controlled by ``control``."""
    mat = as_gate(gate)
    check_pair(control, target, n_qubits)
    tensor = as_density(rho, n_qubits).reshape([2] * (2 * n_qubits))
    tensor = tensor_controlled(tensor, mat, control, target)
    tensor = tensor_controlled(tensor, mat.conj(), n_qubits + control, n_qubits + target)
    return tensor.reshape(2**n_qubits, 2**n_qubits)


def kraus_sum(
    rho: npt.ArrayLike, operators: list[ComplexArray], qubit: int, n_qubits: int
) -> ComplexArray:
    """Σ_k K_k ρ K_k† with every K_k acting on ``qubit``."""
    check_qubit(qubit, n_qubits)
    tensor = as_density(rho, n_qubits).reshape([2] * (2 * n_qubits))
    total = np.zeros_like(tensor)
    for op in operators:
        term = tensor_single(tensor, op, qubit)
        total = total + tensor_single(term, op.conj(), n_qubits + qubit)
    return total.reshape(2**n_qubits, 2**n_qubits)
