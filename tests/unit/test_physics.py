"""Unit tests for states, gates, partial trace and the config-driven state builder."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from qreality.config import ExperimentConfig, load_config
from qreality.physics import (
    HADAMARD,
    PAULI_X,
    apply_controlled,
    apply_single,
    build_state,
    cry,
    partial_trace,
    product_state,
    reduced_density_matrix,
    ry,
    single_qubit_state,
    to_density,
)

TOL = 1e-12
LIBRARY = Path(__file__).parents[2] / "src" / "qreality" / "experiments" / "library"


def bell() -> np.ndarray:
    psi = product_state(["plus", "zero"])
    return apply_controlled(psi, PAULI_X, control=0, target=1, n_qubits=2)


def random_state(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


@pytest.mark.unit
class TestStates:
    @pytest.mark.parametrize(
        ("label", "vec"),
        [
            ("zero", [1, 0]),
            ("one", [0, 1]),
            ("plus", [1 / math.sqrt(2), 1 / math.sqrt(2)]),
            ("minus", [1 / math.sqrt(2), -1 / math.sqrt(2)]),
        ],
    )
    def test_single_qubit_states(self, label: str, vec: list[float]) -> None:
        np.testing.assert_allclose(single_qubit_state(label), vec, atol=TOL)

    def test_unknown_label_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="state"):
            single_qubit_state("up")

    def test_product_state_is_big_endian(self) -> None:
        psi = product_state(["one", "zero", "zero"])
        assert psi[0b100] == pytest.approx(1.0)

    def test_product_state_requires_at_least_one_qubit(self) -> None:
        with pytest.raises(ValueError, match="qubit"):
            product_state([])

    def test_to_density_of_pure_state_is_projector(self) -> None:
        rho = to_density(single_qubit_state("plus"))
        np.testing.assert_allclose(rho @ rho, rho, atol=TOL)
        assert np.trace(rho).real == pytest.approx(1.0)


@pytest.mark.unit
class TestGates:
    def test_ry_pi_maps_zero_to_one(self) -> None:
        np.testing.assert_allclose(ry(math.pi) @ [1, 0], [0, 1], atol=TOL)

    def test_cry_pi_on_zero_target_matches_cnot(self) -> None:
        psi = product_state(["plus", "zero"])
        a = apply_controlled(psi, cry(math.pi), control=0, target=1, n_qubits=2)
        b = apply_controlled(psi, PAULI_X, control=0, target=1, n_qubits=2)
        np.testing.assert_allclose(a, b, atol=TOL)

    def test_apply_single_acts_on_requested_qubit_only(self) -> None:
        psi = product_state(["zero", "zero", "zero"])
        out = apply_single(psi, PAULI_X, qubit=1, n_qubits=3)
        assert out[0b010] == pytest.approx(1.0)

    def test_gates_do_not_mutate_input(self) -> None:
        psi = product_state(["plus", "zero"])
        before = psi.copy()
        apply_single(psi, HADAMARD, qubit=0, n_qubits=2)
        apply_controlled(psi, PAULI_X, control=0, target=1, n_qubits=2)
        np.testing.assert_array_equal(psi, before)

    def test_control_after_target_works(self) -> None:
        psi = product_state(["zero", "one"])
        out = apply_controlled(psi, PAULI_X, control=1, target=0, n_qubits=2)
        assert out[0b11] == pytest.approx(1.0)

    @pytest.mark.parametrize(("control", "target"), [(0, 0), (0, 3), (-1, 1)])
    def test_invalid_qubit_indices_are_rejected(self, control: int, target: int) -> None:
        with pytest.raises(ValueError, match="qubit"):
            apply_controlled(product_state(["zero"] * 3), PAULI_X, control, target, 3)

    def test_state_size_must_match_qubit_count(self) -> None:
        with pytest.raises(ValueError, match="length"):
            apply_single(np.ones(3), PAULI_X, qubit=0, n_qubits=2)

    def test_gate_must_be_2x2(self) -> None:
        with pytest.raises(ValueError, match="2x2"):
            apply_single(product_state(["zero"]), np.eye(4), qubit=0, n_qubits=1)


@pytest.mark.unit
class TestPartialTrace:
    def test_bell_state_reduces_to_maximally_mixed(self) -> None:
        rho_a = reduced_density_matrix(bell(), keep=[0], n_qubits=2)
        np.testing.assert_allclose(rho_a, np.eye(2) / 2, atol=TOL)

    def test_pure_and_mixed_routes_agree(self) -> None:
        psi = random_state(4, seed=7)
        for keep in ([0], [2], [1, 3], [3, 0], [0, 1, 2, 3]):
            np.testing.assert_allclose(
                reduced_density_matrix(psi, keep, 4),
                partial_trace(to_density(psi), keep, 4),
                atol=TOL,
            )

    def test_keep_order_is_respected(self) -> None:
        psi = product_state(["one", "zero"])
        rho = reduced_density_matrix(psi, keep=[1, 0], n_qubits=2)
        assert rho[0b01, 0b01].real == pytest.approx(1.0)

    def test_empty_keep_returns_trace(self) -> None:
        rho = partial_trace(to_density(bell()), keep=[], n_qubits=2)
        assert rho.shape == (1, 1)
        assert rho[0, 0].real == pytest.approx(1.0)

    @pytest.mark.parametrize("keep", [[0, 0], [2], [-1]])
    def test_invalid_keep_is_rejected(self, keep: list[int]) -> None:
        with pytest.raises(ValueError, match="keep"):
            reduced_density_matrix(bell(), keep, 2)

    def test_density_shape_must_match_qubit_count(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            partial_trace(np.eye(3), keep=[0], n_qubits=2)

    @settings(max_examples=40, deadline=None)
    @given(
        seed=st.integers(0, 10_000),
        n=st.integers(1, 5),
        data=st.data(),
    )
    def test_reduced_state_is_valid_density_matrix(
        self, seed: int, n: int, data: st.DataObject
    ) -> None:
        keep = data.draw(st.lists(st.integers(0, n - 1), unique=True, max_size=n))
        rho = reduced_density_matrix(random_state(n, seed), keep, n)
        assert np.trace(rho).real == pytest.approx(1.0, abs=1e-10)
        np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)
        assert np.linalg.eigvalsh(rho).min() >= -1e-12


@pytest.mark.unit
class TestBuildState:
    def test_mvp_2_builds_ghz_like_record_state(self) -> None:
        cfg = load_config(LIBRARY / "mvp_2_ideal_records.yaml")
        psi = build_state(cfg)
        expected = np.zeros(2**7, dtype=complex)
        expected[0] = expected[-1] = 1 / math.sqrt(2)
        np.testing.assert_allclose(psi, expected, atol=TOL)

    def test_environment_to_environment_copying(self) -> None:
        cfg = ExperimentConfig.model_validate(
            {
                "name": "spread",
                "seed": 0,
                "system": {"n_qubits": 1},
                "environment": {"n_qubits": 2},
                "interaction": {
                    "couplings": [
                        {"control": "S0", "target": "E0", "theta": "pi"},
                        {"control": "E0", "target": "E1", "theta": "pi"},
                    ]
                },
            }
        )
        psi = build_state(cfg)
        assert abs(psi[0b111]) ** 2 == pytest.approx(0.5)
        assert abs(psi[0b000]) ** 2 == pytest.approx(0.5)

    def test_two_system_qubits_each_recorded_once(self) -> None:
        cfg = ExperimentConfig.model_validate(
            {
                "name": "two",
                "seed": 0,
                "system": {"n_qubits": 2},
                "environment": {"n_qubits": 2},
                "interaction": {
                    "couplings": [
                        {"control": "S0", "target": "E0", "theta": "pi"},
                        {"control": "S1", "target": "E1", "theta": "pi"},
                    ]
                },
            }
        )
        rho_s = reduced_density_matrix(build_state(cfg), keep=[0, 1], n_qubits=4)
        np.testing.assert_allclose(rho_s, np.eye(4) / 4, atol=TOL)

    def test_noisy_config_is_refused_by_pure_state_builder(self) -> None:
        cfg = load_config(LIBRARY / "mvp_3_partial_noisy.yaml")
        with pytest.raises(ValueError, match="noise"):
            build_state(cfg)


def explicit_controlled(gate: np.ndarray, control: int, target: int, n: int) -> np.ndarray:
    """Independent oracle: build the full 2^n controlled gate from Kronecker products."""
    p0, p1 = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    off = [np.eye(2)] * n
    on = [np.eye(2)] * n
    off[control], on[control], on[target] = p0, p1, gate
    total = np.zeros((2**n, 2**n), dtype=complex)
    for factors in (off, on):
        term = np.array([[1.0]])
        for f in factors:
            term = np.kron(term, f)
        total += term
    return total


def explicit_partial_trace(psi: np.ndarray, keep: list[int], n: int) -> np.ndarray:
    """Independent oracle: sum over basis strings of traced qubits, element by element."""
    t = psi.reshape([2] * n)
    rest = [q for q in range(n) if q not in keep]
    dk = 2 ** len(keep)
    out = np.zeros((dk, dk), dtype=complex)
    for i in range(dk):
        bits_i = [(i >> (len(keep) - 1 - k)) & 1 for k in range(len(keep))]
        for j in range(dk):
            bits_j = [(j >> (len(keep) - 1 - k)) & 1 for k in range(len(keep))]
            for r in range(2 ** len(rest)):
                bits_r = [(r >> (len(rest) - 1 - k)) & 1 for k in range(len(rest))]
                idx_i, idx_j = [0] * n, [0] * n
                for q, b in zip(keep, bits_i, strict=True):
                    idx_i[q] = b
                for q, b in zip(keep, bits_j, strict=True):
                    idx_j[q] = b
                for q, b in zip(rest, bits_r, strict=True):
                    idx_i[q] = idx_j[q] = b
                out[i, j] += t[tuple(idx_i)] * np.conj(t[tuple(idx_j)])
    return out


@pytest.mark.unit
class TestAgainstIndependentOracles:
    @pytest.mark.parametrize(
        ("control", "target"), [(c, t) for c in range(4) for t in range(4) if c != t]
    )
    def test_controlled_ry_matches_kronecker_matrix(self, control: int, target: int) -> None:
        psi = random_state(4, seed=11)
        gate = ry(0.7)
        expected = explicit_controlled(gate, control, target, 4) @ psi
        actual = apply_controlled(psi, gate, control, target, 4)
        np.testing.assert_allclose(actual, expected, atol=TOL)

    def test_ry_sign_convention(self) -> None:
        np.testing.assert_allclose(
            ry(math.pi / 2) @ [1, 0], [1 / math.sqrt(2), 1 / math.sqrt(2)], atol=TOL
        )
        np.testing.assert_allclose(
            ry(math.pi / 2) @ [0, 1], [-1 / math.sqrt(2), 1 / math.sqrt(2)], atol=TOL
        )

    @pytest.mark.parametrize("keep", [[3, 0], [2, 1, 3], [1], [0, 2], [3, 2, 1, 0]])
    def test_partial_trace_matches_elementwise_oracle(self, keep: list[int]) -> None:
        psi = random_state(4, seed=5)
        expected = explicit_partial_trace(psi, keep, 4)
        np.testing.assert_allclose(reduced_density_matrix(psi, keep, 4), expected, atol=TOL)
        np.testing.assert_allclose(partial_trace(to_density(psi), keep, 4), expected, atol=TOL)
