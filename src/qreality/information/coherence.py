"""Purity and coherence measures in the pointer (computational) basis.

Inputs are validated as density matrices, like every other information measure.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from qreality.information._checks import as_density_matrix


def purity(rho: npt.ArrayLike) -> float:
    """γ = Tr(ρ²); 1 for a pure state, 1/d for the maximally mixed state."""
    mat = as_density_matrix(rho)
    return float(np.einsum("ij,ji->", mat, mat).real)


def pointer_coherence(rho: npt.ArrayLike) -> float:
    """|ρ₀₁| of a single-qubit density matrix."""
    mat = as_density_matrix(rho)
    if mat.shape != (2, 2):
        raise ValueError(f"pointer coherence |ρ01| is defined for one qubit, got shape {mat.shape}")
    return float(abs(mat[0, 1]))


def l1_coherence(rho: npt.ArrayLike) -> float:
    """C_l1 = Σ_{i≠j} |ρ_ij|."""
    mat = as_density_matrix(rho)
    magnitudes = np.abs(mat)
    return float(magnitudes.sum() - np.trace(magnitudes))
