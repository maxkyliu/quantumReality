"""Experiment 8, Observer Consensus Formation: staged spreading and its controls."""

from __future__ import annotations

import itertools
import math

import pytest
from pydantic import ValidationError

from qreality.config import ExperimentConfig
from qreality.experiments import (
    ConsensusParams,
    consensus_stage_configs,
    run_consensus,
    run_experiment,
)

TOL = 1e-10


@pytest.mark.analytic
def test_ideal_stages_reproduce_the_consensus_table() -> None:
    result = run_consensus(ConsensusParams())
    rows = result.rows
    assert [r.stage for r in rows] == [
        "Initial",
        "After interaction",
        "Information spreads",
        "Information distributed",
    ]
    assert [r.statuses for r in rows] == [
        ("Uncertain",) * 3,
        ("Knows state", "Uncertain", "Uncertain"),
        ("Knows state", "Knows state", "Uncertain"),
        ("Knows state",) * 3,
    ]
    expected = [(1.0, 0.5, 0.0), (2 / 3, 2 / 3, 0.0), (2 / 3, 5 / 6, 0.0), (1.0, 1.0, 1.0)]
    for row, (agreement, knowledge, consensus) in zip(rows, expected, strict=True):
        assert row.agreement == pytest.approx(agreement, abs=TOL)
        assert row.knowledge == pytest.approx(knowledge, abs=TOL)
        assert row.informed_consensus == pytest.approx(consensus, abs=TOL)
    assert [r.reading for r in rows] == [
        "Consensus in ignorance",
        "Private knowledge",
        "Partial consensus",
        "Informed consensus",
    ]


@pytest.mark.unit
class TestStages:
    def test_two_observers_have_three_stages(self) -> None:
        stages = consensus_stage_configs(ConsensusParams(n_observers=2))
        assert [name for name, _ in stages] == [
            "Initial",
            "After interaction",
            "Information distributed",
        ]

    def test_stage_couplings_spread_from_observer_to_observer(self) -> None:
        stages = dict(consensus_stage_configs(ConsensusParams(theta=2.0)))
        couplings = stages["Information spreads"].interaction.couplings
        assert [(str(c.control), str(c.target)) for c in couplings] == [
            ("S0", "E0"),
            ("S0", "E1"),
            ("E0", "E2"),
            ("E0", "E3"),
        ]
        assert all(c.theta == 2.0 for c in couplings)

    def test_readout_noise_breaks_informed_consensus(self) -> None:
        result = run_consensus(ConsensusParams(readout_error=0.2))
        assert result.rows[-1].informed_consensus < 0.9
        assert result.rows[-1].reading != "Informed consensus"

    def test_dephasing_runs_on_the_density_route(self) -> None:
        result = run_consensus(ConsensusParams(dephasing=0.3))
        assert result.rows[-1].informed_consensus == pytest.approx(1.0, abs=TOL)

    def test_dephasing_with_too_many_qubits_is_rejected_up_front(self) -> None:
        with pytest.raises(ValidationError, match="density"):
            ConsensusParams(dephasing=0.1, fragment_size=4)

    def test_redundancy_is_reported_per_stage(self) -> None:
        rows = run_consensus(ConsensusParams()).rows
        assert rows[0].redundancy is None
        assert rows[-1].redundancy == pytest.approx(6.0)

    @pytest.mark.parametrize("bad", [{"n_observers": 1}, {"fragment_size": 0}, {"delta": 0.3}])
    def test_invalid_params_are_rejected(self, bad: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            ConsensusParams.model_validate(bad)


@pytest.mark.analytic
class TestHypotheses:
    def test_h2_parity_records_decohere_without_consensus(self) -> None:
        config = ExperimentConfig.model_validate(
            {
                "name": "parity",
                "seed": 2,
                "environment": {
                    "n_qubits": 6,
                    "initial_state": ["plus"] * 5 + ["zero"],
                },
                "interaction": {
                    "couplings": [
                        *({"control": f"E{i}", "target": "E5", "theta": "pi"} for i in range(5)),
                        {"control": "S0", "target": "E5", "theta": "pi"},
                    ]
                },
                "observers": [
                    {"name": n, "fragment": [f"E{2 * i}", f"E{2 * i + 1}"]}
                    for i, n in enumerate("ABC")
                ],
            }
        )
        result = run_experiment(config)
        assert result.physical.final.system.pointer_coherence == pytest.approx(0.0, abs=TOL)
        assert result.observer is not None
        assert result.observer.exact is not None
        assert result.observer.exact.informed_consensus == pytest.approx(0.0, abs=TOL)
        assert result.observer.exact.knowledge == pytest.approx(0.5, abs=TOL)

    def test_h1_consensus_is_monotone_in_redundancy_for_the_symmetric_model(self) -> None:
        points = []
        for k in range(9):
            config = ExperimentConfig.model_validate(
                {
                    "name": "h1",
                    "seed": 1,
                    "environment": {"n_qubits": 6},
                    "interaction": {"uniform_theta": k * math.pi / 8},
                    "observers": [
                        {"name": n, "fragment": [f"E{2 * i}", f"E{2 * i + 1}"]}
                        for i, n in enumerate("ABC")
                    ],
                }
            )
            result = run_experiment(config)
            assert result.records is not None
            assert result.observer is not None
            assert result.observer.exact is not None
            r = result.records.headline_redundancy or 0.0
            points.append((r, result.observer.exact.informed_consensus))
        points.sort()
        consensus = [c for _, c in points]
        assert all(b >= a - TOL for a, b in itertools.pairwise(consensus))
        assert consensus[0] == pytest.approx(0.0, abs=TOL)
        assert consensus[-1] == pytest.approx(1.0, abs=TOL)


@pytest.mark.unit
class TestReviewHardening:
    def test_setups_too_large_for_exact_metrics_are_rejected_up_front(self) -> None:
        with pytest.raises(ValidationError, match="exact"):
            ConsensusParams(fragment_size=7, n_observers=3)

    def test_reading_at_exactly_the_threshold_is_informed(self) -> None:
        from qreality.experiments.consensus import reading

        assert reading(("Knows state",) * 3, 0.95, 0.9, 0.1) == "Informed consensus"
