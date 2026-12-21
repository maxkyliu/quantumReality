"""Unit tests for classical-from-quantum information measures on conditional states."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qreality.information import (
    accessible_information,
    helstrom_povm,
    holevo_quantity,
    measurement_information,
    pure_binary_accessible,
    shannon_entropy,
)
from qreality.physics import single_qubit_state, to_density

TOL = 1e-9


def h2(p: float) -> float:
    return -sum(v * math.log2(v) for v in (p, 1 - p) if v > 0)


def pure_pair(overlap_angle: float) -> tuple[np.ndarray, np.ndarray]:
    phi0 = np.array([1.0, 0.0], dtype=complex)
    phi1 = np.array([math.cos(overlap_angle), math.sin(overlap_angle)], dtype=complex)
    return phi0, phi1


def brute_force_projective(priors: list[float], phi0: np.ndarray, phi1: np.ndarray) -> float:
    """Independent oracle: best real projective qubit measurement on a fine grid."""
    best = 0.0
    for a in np.linspace(0, math.pi, 20001):
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        povm = [np.outer(u, u), np.outer(v, v)]
        best = max(
            best, measurement_information(priors, [to_density(phi0), to_density(phi1)], povm)
        )
    return best


@pytest.mark.unit
class TestShannon:
    def test_values(self) -> None:
        assert shannon_entropy([0.5, 0.5]) == pytest.approx(1.0)
        assert shannon_entropy([1.0, 0.0, 0.0]) == 0.0
        assert shannon_entropy([0.25] * 4) == pytest.approx(2.0)

    @pytest.mark.parametrize("p", [[0.5, 0.6], [-0.1, 1.1], []])
    def test_rejects_non_distributions(self, p: list[float]) -> None:
        with pytest.raises(ValueError, match="distribution"):
            shannon_entropy(p)


@pytest.mark.unit
class TestMeasurementInformation:
    def test_perfect_distinguishing_measurement_gives_one_bit(self) -> None:
        states = [to_density(single_qubit_state("zero")), to_density(single_qubit_state("one"))]
        povm = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]
        assert measurement_information([0.5, 0.5], states, povm) == pytest.approx(1.0)

    def test_wrong_basis_gives_nothing(self) -> None:
        states = [to_density(single_qubit_state("zero")), to_density(single_qubit_state("one"))]
        plus, minus = single_qubit_state("plus"), single_qubit_state("minus")
        povm = [to_density(plus), to_density(minus)]
        assert measurement_information([0.5, 0.5], states, povm) == pytest.approx(0.0, abs=TOL)

    def test_rejects_incomplete_povm(self) -> None:
        states = [np.eye(2) / 2, np.eye(2) / 2]
        with pytest.raises(ValueError, match="POVM"):
            measurement_information([0.5, 0.5], states, [np.diag([1.0, 0.0])])


@pytest.mark.unit
class TestPureBinary:
    @pytest.mark.parametrize("angle", [0.0, 0.3, math.pi / 4, 1.2, math.pi / 2])
    def test_equal_priors_closed_form(self, angle: float) -> None:
        phi0, phi1 = pure_pair(angle)
        s = abs(np.vdot(phi0, phi1))
        expected = 1 - h2((1 + math.sqrt(1 - s**2)) / 2)
        assert pure_binary_accessible([0.5, 0.5], phi0, phi1) == pytest.approx(expected, abs=TOL)

    @pytest.mark.parametrize("prior", [0.1, 0.3, 0.8])
    def test_unequal_priors_match_brute_force(self, prior: float) -> None:
        phi0, phi1 = pure_pair(0.7)
        priors = [prior, 1 - prior]
        assert pure_binary_accessible(priors, phi0, phi1) == pytest.approx(
            brute_force_projective(priors, phi0, phi1), abs=1e-7
        )

    def test_complex_overlap_phase_is_irrelevant(self) -> None:
        phi0, phi1 = pure_pair(0.6)
        rotated = phi1 * np.exp(1j * 0.9)
        rotated = np.array([rotated[0], rotated[1] * np.exp(1j * 0.4)])
        s = abs(np.vdot(phi0, rotated))
        expected = 1 - h2((1 + math.sqrt(1 - s**2)) / 2)
        assert pure_binary_accessible([0.5, 0.5], phi0, rotated) == pytest.approx(expected, abs=TOL)

    def test_works_in_higher_dimensions(self) -> None:
        rng = np.random.default_rng(4)
        phi0 = rng.normal(size=8) + 1j * rng.normal(size=8)
        phi1 = rng.normal(size=8) + 1j * rng.normal(size=8)
        phi0, phi1 = phi0 / np.linalg.norm(phi0), phi1 / np.linalg.norm(phi1)
        s = abs(np.vdot(phi0, phi1))
        expected = 1 - h2((1 + math.sqrt(1 - s**2)) / 2)
        assert pure_binary_accessible([0.5, 0.5], phi0, phi1) == pytest.approx(expected, abs=TOL)


@pytest.mark.unit
class TestBoundsAndBracket:
    def test_holevo_of_orthogonal_states_is_one_bit(self) -> None:
        states = [to_density(single_qubit_state("zero")), to_density(single_qubit_state("one"))]
        assert holevo_quantity([0.5, 0.5], states) == pytest.approx(1.0)

    def test_helstrom_povm_is_complete_and_projective(self) -> None:
        s0 = to_density(single_qubit_state("zero"))
        s1 = 0.7 * to_density(single_qubit_state("plus")) + 0.3 * np.eye(2) / 2
        povm = helstrom_povm([0.5, 0.5], s0, s1)
        np.testing.assert_allclose(sum(povm), np.eye(2), atol=TOL)
        for e in povm:
            np.testing.assert_allclose(e @ e, e, atol=TOL)

    def test_mixed_states_give_ordered_bracket(self) -> None:
        s0 = 0.9 * to_density(single_qubit_state("zero")) + 0.1 * np.eye(2) / 2
        s1 = 0.9 * to_density(single_qubit_state("plus")) + 0.1 * np.eye(2) / 2
        result = accessible_information([0.5, 0.5], [s0, s1])
        assert 0.0 < result.lower <= result.upper + TOL
        assert result.upper == pytest.approx(holevo_quantity([0.5, 0.5], [s0, s1]))
        assert not result.exact

    def test_pure_vectors_give_exact_value(self) -> None:
        phi0, phi1 = pure_pair(0.5)
        result = accessible_information([0.5, 0.5], [phi0, phi1])
        assert result.exact
        assert result.lower == result.upper

    def test_identical_states_carry_no_information(self) -> None:
        rho = np.eye(2) / 2
        result = accessible_information([0.5, 0.5], [rho, rho])
        assert result.upper == pytest.approx(0.0, abs=TOL)
        assert result.exact

    def test_three_outcomes_use_basis_lower_bound(self) -> None:
        basis = [np.diag(v).astype(complex) for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        result = accessible_information([1 / 3] * 3, basis)
        assert result.lower == pytest.approx(math.log2(3))
        assert result.exact

    def test_rejects_mismatched_priors(self) -> None:
        with pytest.raises(ValueError, match="priors"):
            accessible_information([1.0], [np.eye(2) / 2, np.eye(2) / 2])
