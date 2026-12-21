"""Validation of density-matrix inputs for the information layer."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

ComplexArray = npt.NDArray[np.complex128]

TRACE_TOL = 1e-9
HERMITIAN_TOL = 1e-9
EIGEN_TOL = 1e-9


def as_square(rho: npt.ArrayLike) -> ComplexArray:
    mat = np.asarray(rho, dtype=np.complex128)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {mat.shape}")
    return mat


def as_density_matrix(rho: npt.ArrayLike) -> ComplexArray:
    """Return ``rho`` after checking it is Hermitian, unit-trace and positive semidefinite."""
    mat = as_square(rho)
    if not np.allclose(mat, mat.conj().T, rtol=0.0, atol=HERMITIAN_TOL):
        raise ValueError("not a density matrix: it is not Hermitian")
    trace = np.trace(mat).real
    if abs(trace - 1.0) > TRACE_TOL:
        raise ValueError(f"not a density matrix: trace is {trace}, not 1")
    if float(np.min(np.linalg.eigvalsh(mat))) < -EIGEN_TOL:
        raise ValueError("not a density matrix: it has a negative eigenvalue")
    return mat
