"""Tests for Kraus channels and density-matrix evolution."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qreality.config import ExperimentConfig
from qreality.physics import (
    PAULI_X,
    apply_channel,
    apply_controlled,
    apply_controlled_density,
    apply_single,
    apply_single_density,
    build_density,
    build_state,
    kraus_operators,
    partial_trace,
    product_state,
    reduced_density_matrix,
    ry,
    to_density,
)

TOL = 1e-12
KINDS = ["dephasing", "depolarising", "amplitude_damping"]


def random_state(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


def config(**overrides: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "t",
        "seed": 0,
        "environment": {"n_qubits": 3},
        "interaction": {"uniform_theta": "pi/3"},
    }
    return ExperimentConfig.model_validate({**base, **overrides})


@pytest.mark.unit
class TestKrausOperators:
    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 1.0])
    def test_channels_are_trace_preserving(self, kind: str, p: float) -> None:
        total = sum(k.conj().T @ k for k in kraus_operators(kind, p))
        np.testing.assert_allclose(total, np.eye(2), atol=TOL)

    def test_unknown_kind_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="channel"):
            kraus_operators("bitflip", 0.1)

    @pytest.mark.parametrize("p", [-0.1, 1.1, math.nan])
    def test_probability_out_of_range_is_rejected(self, p: float) -> None:
        with pytest.raises(ValueError, match="probability"):
            kraus_operators("dephasing", p)


@pytest.mark.unit
class TestChannelActions:
    """Closed forms from docs/spec/definitions.md §5."""

    @pytest.mark.parametrize("p", [0.0, 0.1, 0.25, 0.5])
    def test_dephasing_scales_coherence_by_one_minus_2p(self, p: float) -> None:
        rho = to_density(product_state(["plus"]))
        out = apply_channel(rho, "dephasing", p, qubit=0, n_qubits=1)
        assert out[0, 1] == pytest.approx((1 - 2 * p) * 0.5, abs=TOL)
        assert out[0, 0] == pytest.approx(0.5, abs=TOL)

    @pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
    def test_depolarising_mixes_towards_identity(self, p: float) -> None:
        rho = to_density(random_state(1, seed=3))
        out = apply_channel(rho, "depolarising", p, qubit=0, n_qubits=1)
        np.testing.assert_allclose(out, (1 - p) * rho + p * np.eye(2) / 2, atol=TOL)

    @pytest.mark.parametrize("g", [0.0, 0.4, 1.0])
    def test_amplitude_damping_moves_population_to_ground(self, g: float) -> None:
        rho = to_density(product_state(["one"]))
        out = apply_channel(rho, "amplitude_damping", g, qubit=0, n_qubits=1)
        np.testing.assert_allclose(np.diag(out).real, [g, 1 - g], atol=TOL)

    def test_channel_on_one_qubit_leaves_the_other_untouched(self) -> None:
        rho = to_density(random_state(3, seed=9))
        out = apply_channel(rho, "depolarising", 1.0, qubit=1, n_qubits=3)
        before = reduced_density_matrix(random_state(3, seed=9), keep=[0, 2], n_qubits=3)
        np.testing.assert_allclose(partial_trace(out, [0, 2], 3), before, atol=TOL)
        np.testing.assert_allclose(partial_trace(out, [1], 3), np.eye(2) / 2, atol=TOL)

    def test_channel_does_not_mutate_input(self) -> None:
        rho = to_density(product_state(["plus", "zero"]))
        before = rho.copy()
        apply_channel(rho, "dephasing", 0.3, qubit=0, n_qubits=2)
        np.testing.assert_array_equal(rho, before)


@pytest.mark.unit
class TestDensityUnitaries:
    def test_single_qubit_gate_matches_statevector_route(self) -> None:
        psi = random_state(3, seed=1)
        gate = ry(0.9)
        for q in range(3):
            np.testing.assert_allclose(
                apply_single_density(to_density(psi), gate, q, 3),
                to_density(apply_single(psi, gate, q, 3)),
                atol=TOL,
            )

    @pytest.mark.parametrize(
        ("control", "target"), [(c, t) for c in range(3) for t in range(3) if c != t]
    )
    def test_controlled_gate_matches_statevector_route(self, control: int, target: int) -> None:
        psi = random_state(3, seed=2)
        np.testing.assert_allclose(
            apply_controlled_density(to_density(psi), PAULI_X, control, target, 3),
            to_density(apply_controlled(psi, PAULI_X, control, target, 3)),
            atol=TOL,
        )

    def test_same_control_and_target_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="same qubit"):
            apply_controlled_density(np.eye(4) / 4, PAULI_X, 1, 1, 2)


@pytest.mark.unit
class TestBuildDensity:
    def test_noiseless_density_equals_pure_route(self) -> None:
        cfg = config()
        np.testing.assert_allclose(build_density(cfg), to_density(build_state(cfg)), atol=TOL)

    @pytest.mark.parametrize("p", [0.0, 0.2, 0.5])
    def test_dephasing_on_system_after_coupling_matches_closed_form(self, p: float) -> None:
        theta = math.pi / 3
        cfg = config(noise={"channels": [{"kind": "dephasing", "p": p, "qubits": ["S0"]}]})
        rho_s = _system(build_density(cfg), cfg)
        c = math.cos(theta / 2)
        assert abs(rho_s[0, 1]) == pytest.approx((1 - 2 * p) * c**3 / 2, abs=TOL)

    def test_noise_on_environment_does_not_touch_system_populations(self) -> None:
        cfg = config(
            noise={"channels": [{"kind": "depolarising", "p": 0.7, "qubits": ["E0", "E1"]}]}
        )
        rho_s = _system(build_density(cfg), cfg)
        np.testing.assert_allclose(np.diag(rho_s).real, [0.5, 0.5], atol=TOL)

    def test_refuses_registers_above_density_limit(self) -> None:
        cfg = config(environment={"n_qubits": 14}, interaction={"uniform_theta": 0.0})
        with pytest.raises(ValueError, match="density"):
            build_density(cfg)


def _system(rho: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    return partial_trace(rho, keep=[0], n_qubits=cfg.n_total_qubits)
