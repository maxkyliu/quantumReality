"""Gates and their application to state vectors. Functions return new arrays."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from qreality.physics._types import ComplexArray, as_state, check_qubit

PAULI_I: ComplexArray = np.eye(2, dtype=np.complex128)
PAULI_X: ComplexArray = np.array([[0, 1], [1, 0]], dtype=np.complex128)
PAULI_Y: ComplexArray = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
PAULI_Z: ComplexArray = np.array([[1, 0], [0, -1]], dtype=np.complex128)
HADAMARD: ComplexArray = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)

for _gate in (PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, HADAMARD):
    _gate.flags.writeable = False


def ry(theta: float) -> ComplexArray:
    """Ry(θ) = [[cos θ/2, −sin θ/2], [sin θ/2, cos θ/2]]."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def cry(theta: float) -> ComplexArray:
    """The 2x2 target operation of a controlled-Ry(θ); use with ``apply_controlled``."""
    return ry(theta)


def as_gate(gate: npt.ArrayLike) -> ComplexArray:
    mat = np.asarray(gate, dtype=np.complex128)
    if mat.shape != (2, 2):
        raise ValueError(f"expected a 2x2 single-qubit gate, got shape {mat.shape}")
    return mat


def tensor_single(tensor: ComplexArray, mat: ComplexArray, axis: int) -> ComplexArray:
    """Contract ``mat`` into one axis of a qubit tensor; returns a new array."""
    moved = np.tensordot(mat, np.moveaxis(tensor, axis, 0), axes=1)
    return np.moveaxis(moved, 0, axis)


def tensor_controlled(
    tensor: ComplexArray, mat: ComplexArray, control_axis: int, target_axis: int
) -> ComplexArray:
    """Apply ``mat`` to ``target_axis`` on the slice where ``control_axis`` is 1."""
    out = tensor.copy()
    branch: list[slice] = [slice(None)] * tensor.ndim
    branch[control_axis] = slice(1, 2)
    out[tuple(branch)] = tensor_single(out[tuple(branch)], mat, target_axis)
    return out


def check_pair(control: int, target: int, n_qubits: int) -> None:
    check_qubit(control, n_qubits)
    check_qubit(target, n_qubits)
    if control == target:
        raise ValueError(f"control and target are the same qubit {control}")


def apply_single(
    psi: npt.ArrayLike, gate: npt.ArrayLike, qubit: int, n_qubits: int
) -> ComplexArray:
    """Apply a 2x2 ``gate`` to ``qubit`` of an ``n_qubits`` state vector."""
    vec = as_state(psi, n_qubits)
    mat = as_gate(gate)
    check_qubit(qubit, n_qubits)
    return tensor_single(vec.reshape([2] * n_qubits), mat, qubit).reshape(-1)


def apply_controlled(
    psi: npt.ArrayLike, gate: npt.ArrayLike, control: int, target: int, n_qubits: int
) -> ComplexArray:
    """Apply ``gate`` to ``target`` on the branch where ``control`` is |1⟩."""
    vec = as_state(psi, n_qubits)
    mat = as_gate(gate)
    check_pair(control, target, n_qubits)
    return tensor_controlled(vec.reshape([2] * n_qubits), mat, control, target).reshape(-1)
