"""Entropies in bits (log base 2)."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from qreality.information._checks import as_density_matrix

ZERO_EIGENVALUE = 1e-12


def binary_entropy(p: float) -> float:
    """H₂(p) = −p log₂ p − (1 − p) log₂(1 − p), with H₂(0) = H₂(1) = 0."""
    if not 0.0 <= p <= 1.0:  # also rejects NaN
        raise ValueError(f"binary entropy needs a probability in [0, 1], got {p}")
    return sum(-q * math.log2(q) for q in (p, 1.0 - p) if q > 0.0) + 0.0


def von_neumann_entropy(rho: npt.ArrayLike) -> float:
    """H(ρ) = −Σ λ log₂ λ over the eigenvalues of a validated density matrix."""
    eigenvalues = np.linalg.eigvalsh(as_density_matrix(rho))
    positive = eigenvalues[eigenvalues > ZERO_EIGENVALUE]
    # clamp tiny negative rounding error and turn -0.0 into 0.0
    return max(float(-(positive * np.log2(positive)).sum()), 0.0) + 0.0
