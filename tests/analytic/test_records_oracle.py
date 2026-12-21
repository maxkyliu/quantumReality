"""Analytic oracle for the records layer (docs/spec/definitions.md §4 and §6).

Baseline: S in |+⟩, N environment qubits in |0⟩, CRy(θ) from S to each. With
c = cos(θ/2) and h_k = H₂((1 + c^k)/2), a fragment of m qubits has
I(S:F) = h_N + h_m − h_{N−m},  χ = h_m,  I_acc = 1 − H₂((1 + √(1 − c^{2m}))/2).
"""

from __future__ import annotations

import math

import pytest

from qreality.config import ExperimentConfig
from qreality.information import binary_entropy, information_profile, redundancy

TOL = 1e-9
THETAS = [0.0, math.pi / 8, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi]


def baseline(n_env: int, theta: float) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "b",
            "seed": 3,
            "environment": {"n_qubits": n_env},
            "interaction": {"uniform_theta": theta},
        }
    )


def h(k: int, c: float) -> float:
    return 0.0 if k == 0 else binary_entropy((1 + c**k) / 2)


def i_acc(m: int, c: float) -> float:
    return 1 - binary_entropy((1 + math.sqrt(max(0.0, 1 - c ** (2 * m)))) / 2)


@pytest.mark.analytic
@pytest.mark.parametrize("n_env", [1, 4, 8])
@pytest.mark.parametrize("theta", THETAS)
def test_profile_matches_closed_forms(n_env: int, theta: float) -> None:
    c = math.cos(theta / 2)
    profile = information_profile(baseline(n_env, theta))
    assert profile.pointer_entropy == pytest.approx(1.0, abs=TOL)
    assert [row.m for row in profile.rows] == list(range(1, n_env + 1))
    for row in profile.rows:
        m = row.m
        assert row.mutual_information == pytest.approx(
            h(n_env, c) + h(m, c) - h(n_env - m, c), abs=TOL
        )
        assert row.holevo == pytest.approx(h(m, c), abs=TOL)
        assert row.accessible_lower == pytest.approx(i_acc(m, c), abs=TOL)
        assert row.accessible_upper == pytest.approx(i_acc(m, c), abs=TOL)
        assert row.accessible_exact
        assert row.exact_average


@pytest.mark.analytic
def test_ideal_copying_gives_classical_plateau_and_full_redundancy() -> None:
    profile = information_profile(baseline(6, math.pi))
    assert [r.accessible_lower for r in profile.rows] == pytest.approx([1.0] * 6, abs=TOL)
    assert [r.mutual_information for r in profile.rows] == pytest.approx([1.0] * 5 + [2.0], abs=TOL)
    assert redundancy(profile, delta=0.1) == pytest.approx(6.0)


@pytest.mark.analytic
def test_no_coupling_gives_no_records_and_no_redundancy() -> None:
    profile = information_profile(baseline(4, 0.0))
    assert all(r.accessible_upper == pytest.approx(0.0, abs=TOL) for r in profile.rows)
    assert redundancy(profile, delta=0.1) is None


@pytest.mark.analytic
@pytest.mark.parametrize(("delta", "expected"), [(0.2, 3.0), (0.1, 3.0), (0.05, 3.0), (0.01, 2.0)])
def test_redundancy_follows_threshold_crossings(delta: float, expected: float) -> None:
    theta = 3 * math.pi / 4
    c = math.cos(theta / 2)
    m_delta = next(m for m in range(1, 7) if i_acc(m, c) >= 1 - delta)
    assert 6 / m_delta == pytest.approx(expected)
    assert redundancy(information_profile(baseline(6, theta)), delta=delta) == pytest.approx(
        expected
    )
