"""Analytic oracle: baseline model of docs/spec/definitions.md §4.

S starts in |+⟩, N environment qubits start in |0⟩, and CRy(θ) acts from S to each one.
With c = cos(θ/2) and h_k = H₂((1 + c^k)/2):
|ρ₀₁| = c^N / 2,   γ = (1 + c^{2N}) / 2,   H(S) = h_N.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from qreality.information import (
    binary_entropy,
    l1_coherence,
    pointer_coherence,
    purity,
    von_neumann_entropy,
)
from qreality.physics import baseline_state, reduced_density_matrix

TOL = 1e-10
THETAS = [0.0, math.pi / 8, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi]
ENV_SIZES = [1, 2, 4, 8, 12]


def system_state(n_env: int, theta: float) -> np.ndarray:
    psi = baseline_state(n_env=n_env, theta=theta)
    return reduced_density_matrix(psi, keep=[0], n_qubits=n_env + 1)


def h(k: int, c: float) -> float:
    return 0.0 if k == 0 else binary_entropy((1 + c**k) / 2)


@pytest.mark.analytic
@pytest.mark.parametrize("n_env", ENV_SIZES)
@pytest.mark.parametrize("theta", THETAS)
class TestBaselineClosedForms:
    def test_pointer_coherence(self, n_env: int, theta: float) -> None:
        c = math.cos(theta / 2)
        assert pointer_coherence(system_state(n_env, theta)) == pytest.approx(
            abs(c**n_env) / 2, abs=TOL
        )

    def test_purity(self, n_env: int, theta: float) -> None:
        c = math.cos(theta / 2)
        assert purity(system_state(n_env, theta)) == pytest.approx(
            (1 + c ** (2 * n_env)) / 2, abs=TOL
        )

    def test_entropy(self, n_env: int, theta: float) -> None:
        c = math.cos(theta / 2)
        assert von_neumann_entropy(system_state(n_env, theta)) == pytest.approx(
            h(n_env, c), abs=TOL
        )

    def test_l1_coherence_is_twice_pointer_coherence(self, n_env: int, theta: float) -> None:
        rho = system_state(n_env, theta)
        assert l1_coherence(rho) == pytest.approx(2 * pointer_coherence(rho), abs=TOL)


@pytest.mark.analytic
def test_no_coupling_leaves_system_pure_and_fully_coherent() -> None:
    rho = system_state(6, 0.0)
    assert purity(rho) == pytest.approx(1.0, abs=TOL)
    assert pointer_coherence(rho) == pytest.approx(0.5, abs=TOL)
    assert von_neumann_entropy(rho) == pytest.approx(0.0, abs=TOL)


@pytest.mark.analytic
def test_ideal_copy_fully_decoheres_system_into_one_bit_of_entropy() -> None:
    rho = system_state(6, math.pi)
    np.testing.assert_allclose(rho, np.eye(2) / 2, atol=TOL)
    assert von_neumann_entropy(rho) == pytest.approx(1.0, abs=TOL)


@pytest.mark.analytic
def test_coherence_never_increases_as_environment_grows() -> None:
    theta = math.pi / 3
    values = [pointer_coherence(system_state(n, theta)) for n in range(1, 9)]
    assert all(a >= b - TOL for a, b in itertools.pairwise(values))
