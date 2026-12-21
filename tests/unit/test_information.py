"""Unit tests for entropy and coherence measures."""

from __future__ import annotations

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
from qreality.physics import single_qubit_state, to_density

TOL = 1e-12


@pytest.mark.unit
class TestBinaryEntropy:
    @pytest.mark.parametrize(("p", "expected"), [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)])
    def test_known_values(self, p: float, expected: float) -> None:
        assert binary_entropy(p) == pytest.approx(expected, abs=TOL)

    def test_is_symmetric(self) -> None:
        assert binary_entropy(0.2) == pytest.approx(binary_entropy(0.8), abs=TOL)

    @pytest.mark.parametrize("p", [-0.1, 1.1, math.nan])
    def test_rejects_non_probabilities(self, p: float) -> None:
        with pytest.raises(ValueError, match="probability"):
            binary_entropy(p)


@pytest.mark.unit
class TestVonNeumannEntropy:
    @pytest.mark.parametrize("d", [2, 4, 8])
    def test_maximally_mixed_state_has_log2_d_bits(self, d: int) -> None:
        assert von_neumann_entropy(np.eye(d) / d) == pytest.approx(math.log2(d), abs=TOL)

    def test_pure_state_has_zero_entropy(self) -> None:
        assert von_neumann_entropy(to_density(single_qubit_state("plus"))) == pytest.approx(
            0.0, abs=TOL
        )

    def test_matches_binary_entropy_for_diagonal_qubit(self) -> None:
        assert von_neumann_entropy(np.diag([0.3, 0.7])) == pytest.approx(
            binary_entropy(0.3), abs=TOL
        )

    def test_is_never_negative_zero(self) -> None:
        value = von_neumann_entropy(np.diag([1.0, 0.0]))
        assert math.copysign(1.0, value) == 1.0

    @pytest.mark.parametrize(
        "rho",
        [np.array([[1.0, 1.0], [0.0, 0.0]]), np.diag([0.6, 0.6]), np.diag([1.5, -0.5])],
        ids=["not-hermitian", "trace-not-one", "negative-eigenvalue"],
    )
    def test_rejects_invalid_density_matrices(self, rho: np.ndarray) -> None:
        with pytest.raises(ValueError, match="density"):
            von_neumann_entropy(rho)


@pytest.mark.unit
class TestCoherence:
    def test_purity_bounds(self) -> None:
        assert purity(np.eye(2) / 2) == pytest.approx(0.5, abs=TOL)
        assert purity(to_density(single_qubit_state("minus"))) == pytest.approx(1.0, abs=TOL)

    def test_pointer_coherence_of_plus_state(self) -> None:
        assert pointer_coherence(to_density(single_qubit_state("plus"))) == pytest.approx(
            0.5, abs=TOL
        )

    def test_pointer_coherence_requires_qubit(self) -> None:
        with pytest.raises(ValueError, match="qubit"):
            pointer_coherence(np.eye(4) / 4)

    def test_l1_coherence_sums_all_off_diagonals(self) -> None:
        plus2 = np.full((4, 4), 0.25)
        assert l1_coherence(plus2) == pytest.approx(3.0, abs=TOL)

    def test_measures_reject_non_square_input(self) -> None:
        with pytest.raises(ValueError, match="square"):
            purity(np.ones((2, 3)))


@pytest.mark.unit
class TestReviewHardening:
    def test_slightly_non_hermitian_matrix_is_rejected(self) -> None:
        rho = np.array([[0.5, 0.25 + 1e-6], [0.25, 0.5]])
        with pytest.raises(ValueError, match="Hermitian"):
            von_neumann_entropy(rho)

    @pytest.mark.parametrize(
        "measure", [purity, l1_coherence, pointer_coherence], ids=lambda f: f.__name__
    )
    def test_coherence_measures_validate_density_matrices(self, measure: object) -> None:
        with pytest.raises(ValueError, match="density"):
            measure(np.array([[1.0, 1.0], [0.0, 0.0]]))  # type: ignore[operator]
