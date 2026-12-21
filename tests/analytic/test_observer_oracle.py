"""Observer layer against closed forms (binomial posterior oracle, Phase 3 exit criterion).

Baseline: S in |+>, every environment qubit coupled to S by CRy(θ). Given the pointer
value x, the environment is a product of identical states at Bloch angle θ_x (θ_0 = 0,
θ_1 = θ). An observer measuring along angle φ reads 1 on each qubit with probability
a_x = sin²((θ_x − φ)/2), flipped with probability ε, independently. So the number of 1s
an observer sees is binomial given x, and its posterior depends only on that count.
"""

from __future__ import annotations

import itertools
import math

import pytest

from qreality.config import ExperimentConfig
from qreality.observers import observer_section

TOL = 1e-10


def read_one_probability(theta: float, phi: float, eps: float, x: int) -> float:
    a = math.sin(((theta if x else 0.0) - phi) / 2) ** 2
    return a * (1 - eps) + (1 - a) * eps


def count_likelihood(r: float, m: int, k: int) -> float:
    return math.comb(m, k) * r**k * (1 - r) ** (m - k)


def posterior_true(theta: float, phi: float, eps: float, m: int, k: int, x: int) -> float:
    """Posterior on x after seeing k ones among m qubits (uniform prior)."""
    weights = [
        read_one_probability(theta, phi, eps, v) ** k
        * (1 - read_one_probability(theta, phi, eps, v)) ** (m - k)
        for v in (0, 1)
    ]
    return weights[x] / sum(weights)


def oracle(
    theta: float, phi: float, eps: float, sizes: list[int], delta: float = 0.1
) -> dict[str, float]:
    """Exact K, C*, knowing fraction and agreement by enumerating the per-observer counts."""
    k_obs = len(sizes)
    out = {"knowledge": 0.0, "informed_consensus": 0.0, "knowing_fraction": 0.0, "tv": 0.0}
    for x in (0, 1):
        r = read_one_probability(theta, phi, eps, x)
        for counts in itertools.product(*(range(m + 1) for m in sizes)):
            w = 0.5 * math.prod(
                count_likelihood(r, m, c) for m, c in zip(sizes, counts, strict=True)
            )
            if w == 0.0:
                continue  # impossible counts carry no weight (and no defined posterior)
            posts = [
                posterior_true(theta, phi, eps, m, c, x) for m, c in zip(sizes, counts, strict=True)
            ]
            knows = [p >= 1 - delta - 1e-12 for p in posts]
            out["knowledge"] += w * sum(posts) / k_obs
            out["informed_consensus"] += w * all(knows)
            out["knowing_fraction"] += w * sum(knows) / k_obs
            if k_obs > 1:
                pairs = list(itertools.combinations(posts, 2))
                out["tv"] += w * sum(abs(a - b) for a, b in pairs) / len(pairs)
    out["agreement"] = 1 - out["tv"]
    return out


def config(theta: float, phi: float, eps: float, sizes: list[int]) -> ExperimentConfig:
    observers, start = [], 0
    for i, m in enumerate(sizes):
        observers.append(
            {
                "name": f"O{i}",
                "fragment": [f"E{start + j}" for j in range(m)],
                "basis_angle": phi,
                "readout_error": eps,
            }
        )
        start += m
    return ExperimentConfig.model_validate(
        {
            "name": "oracle",
            "seed": 3,
            "environment": {"n_qubits": start + 1},  # one qubit nobody reads
            "interaction": {"uniform_theta": theta},
            "observers": observers,
        }
    )


CASES = [
    (math.pi, 0.0, 0.0, [2, 2, 2]),
    (math.pi / 2, 0.0, 0.0, [1, 2, 3]),
    (2.0, 0.0, 0.1, [3, 3]),
    (math.pi, math.pi / 4, 0.05, [2, 2, 2]),
    (math.pi, math.pi / 2, 0.0, [2, 2]),
    (1.3, 0.4, 0.2, [4]),
]


@pytest.mark.analytic
@pytest.mark.parametrize(("theta", "phi", "eps", "sizes"), CASES)
def test_exact_metrics_match_binomial_oracle(
    theta: float, phi: float, eps: float, sizes: list[int]
) -> None:
    section = observer_section(config(theta, phi, eps, sizes))
    assert section is not None
    assert section.exact is not None
    expected = oracle(theta, phi, eps, sizes)
    exact = section.exact
    assert exact.knowledge == pytest.approx(expected["knowledge"], abs=TOL)
    assert exact.informed_consensus == pytest.approx(expected["informed_consensus"], abs=TOL)
    assert exact.knowing_fraction == pytest.approx(expected["knowing_fraction"], abs=TOL)
    if len(sizes) > 1:
        assert exact.agreement == pytest.approx(expected["agreement"], abs=TOL)
    else:
        assert exact.agreement is None


@pytest.mark.analytic
@pytest.mark.parametrize(("theta", "phi", "eps", "sizes"), CASES[:4])
def test_every_logged_posterior_matches_the_binomial_posterior(
    theta: float, phi: float, eps: float, sizes: list[int]
) -> None:
    section = observer_section(config(theta, phi, eps, sizes))
    assert section is not None
    for trial in section.trials[:200]:
        for obs, m in zip(trial.observations, sizes, strict=True):
            k = obs.record.count("1")
            expected = posterior_true(theta, phi, eps, m, k, trial.true_value)
            assert obs.posterior[trial.true_value] == pytest.approx(expected, abs=TOL)
