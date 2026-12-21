"""Tests for parameter sweeps and the Experiment 1 baseline-decoherence sweep."""

from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from qreality.config import ExperimentConfig
from qreality.experiments import SweepSpec, load_sweep, run_sweep, with_parameter
from qreality.export import write_rows_csv
from qreality.information import binary_entropy

SWEEPS = Path(__file__).parents[2] / "src" / "qreality" / "experiments" / "library" / "sweeps"
TOL = 1e-10


def base() -> dict[str, object]:
    return {
        "name": "base",
        "seed": 1,
        "environment": {"n_qubits": 2},
        "interaction": {"uniform_theta": 0.0},
    }


def spec(grid: dict[str, list[object]]) -> SweepSpec:
    return SweepSpec.model_validate({"name": "s", "base": base(), "grid": grid})


@pytest.mark.unit
class TestWithParameter:
    def test_returns_new_validated_config(self) -> None:
        cfg = ExperimentConfig.model_validate(base())
        out = with_parameter(cfg, "interaction.uniform_theta", "pi/2")
        assert out.interaction.uniform_theta == pytest.approx(math.pi / 2)
        assert cfg.interaction.uniform_theta == 0.0

    def test_unknown_path_is_rejected(self) -> None:
        cfg = ExperimentConfig.model_validate(base())
        with pytest.raises(ValueError, match=r"interaction\.nope"):
            with_parameter(cfg, "interaction.nope", 1)

    def test_invalid_value_fails_validation(self) -> None:
        cfg = ExperimentConfig.model_validate(base())
        with pytest.raises(ValidationError):
            with_parameter(cfg, "interaction.uniform_theta", 5.0)


@pytest.mark.unit
class TestSweepSpec:
    def test_grid_is_expanded_in_order(self) -> None:
        s = spec({"environment.n_qubits": [1, 2], "interaction.uniform_theta": [0.0, "pi"]})
        points = s.points()
        assert len(points) == 4
        assert [p["environment.n_qubits"] for p in points] == [1, 1, 2, 2]

    def test_rejects_unknown_paths_at_load(self) -> None:
        with pytest.raises(ValidationError, match="bogus"):
            spec({"bogus.path": [1]})

    def test_rejects_empty_value_lists(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            spec({"seed": []})

    def test_rejects_invalid_grid_values_at_load(self) -> None:
        with pytest.raises(ValidationError, match="uniform_theta"):
            spec({"interaction.uniform_theta": [0.0, 9.0]})

    def test_rejects_unreasonably_large_grids(self) -> None:
        with pytest.raises(ValidationError, match="points"):
            spec({"seed": list(range(100)), "environment.n_qubits": list(range(1, 101))})


@pytest.mark.unit
class TestRunSweep:
    def test_rows_hold_parameters_metrics_and_hash(self, tmp_path: Path) -> None:
        result = run_sweep(spec({"interaction.uniform_theta": [0.0, "pi"]}))
        assert len(result.rows) == 2
        first, last = result.rows
        assert first["interaction.uniform_theta"] == 0.0
        assert first["purity"] == pytest.approx(1.0)
        assert last["entropy"] == pytest.approx(1.0)
        assert first["config_hash"] != last["config_hash"]
        assert first["redundancy"] is None
        assert last["redundancy"] == pytest.approx(2.0)
        assert last["pointer_entropy"] == pytest.approx(1.0)
        assert result.profiles[1] is not None
        assert len(result.profiles[1].rows) == 2
        path = write_rows_csv(result.rows, tmp_path / "sweep.csv")
        assert len(list(csv.DictReader(path.open()))) == 2

    def test_library_sweeps_load(self) -> None:
        assert {load_sweep(p).name for p in SWEEPS.glob("*.yaml")} >= {"exp1_baseline_decoherence"}


@pytest.mark.analytic
def test_experiment_1_matches_closed_forms_everywhere() -> None:
    """Phase 1 exit criterion: the Experiment 1 curves equal the closed forms."""
    result = run_sweep(load_sweep(SWEEPS / "exp1_baseline_decoherence.yaml"))
    assert len(result.rows) >= 50
    for row in result.rows:
        n = int(row["environment.n_qubits"])  # type: ignore[call-overload]
        c = math.cos(float(row["interaction.uniform_theta"]) / 2)  # type: ignore[arg-type]
        assert row["pointer_coherence"] == pytest.approx(abs(c**n) / 2, abs=TOL)
        assert row["purity"] == pytest.approx((1 + c ** (2 * n)) / 2, abs=TOL)
        assert row["entropy"] == pytest.approx(binary_entropy((1 + c**n) / 2), abs=TOL)


@pytest.mark.unit
class TestReviewHardening:
    def test_rejects_points_invalid_only_in_combination(self) -> None:
        # Each value is valid against the base alone; only (2 system qubits, uniform_theta)
        # together is invalid.
        data = {
            "name": "s",
            "base": {**base(), "interaction": {}},
            "grid": {"system.n_qubits": [1, 2], "interaction.uniform_theta": [0.5]},
        }
        with pytest.raises(ValidationError, match="uniform_theta"):
            SweepSpec.model_validate(data)

    def test_rejects_points_over_the_density_cap(self) -> None:
        data = {
            "name": "s",
            "base": {
                **base(),
                "noise": {"channels": [{"kind": "dephasing", "p": 0.1, "qubits": ["S0"]}]},
            },
            "grid": {"environment.n_qubits": [1, 13]},
        }
        with pytest.raises(ValidationError, match="density"):
            SweepSpec.model_validate(data)

    def test_list_index_paths_address_list_elements(self) -> None:
        cfg = ExperimentConfig.model_validate(
            {**base(), "observers": [{"name": "A", "fragment": ["E0"]}]}
        )
        changed = with_parameter(cfg, "observers.0.basis_angle", 0.5)
        assert changed.observers[0].basis_angle == 0.5
        assert cfg.observers[0].basis_angle == 0.0

    def test_list_index_out_of_range_is_unknown(self) -> None:
        cfg = ExperimentConfig.model_validate(base())
        with pytest.raises(ValueError, match="unknown parameter path"):
            with_parameter(cfg, "observers.0.basis_angle", 1.0)


@pytest.mark.analytic
def test_experiment_2_shows_plateau_and_full_redundancy_for_ideal_copies() -> None:
    spec = load_sweep(SWEEPS / "exp2_redundant_records.yaml")
    assert spec.plot == "information_profile"
    result = run_sweep(spec)
    ideal = result.profiles[-1]
    assert ideal is not None
    assert [r.accessible_lower for r in ideal.rows] == pytest.approx([1.0] * 8, abs=TOL)
    assert result.rows[-1]["redundancy"] == pytest.approx(8.0)
    weakest = result.rows[0]["redundancy"]
    assert weakest is None  # theta = pi/8 never reaches 0.9 bits even with all 8 qubits


@pytest.mark.analytic
def test_experiment_3_observer_access_loses_knowledge_towards_x() -> None:
    spec = load_sweep(SWEEPS / "exp3_observer_access.yaml")
    assert spec.plot == "consensus"
    rows = run_sweep(spec).rows
    ideal = [r for r in rows if r["observers.0.readout_error"] == 0.0]
    knowledge = [r["knowledge"] for r in sorted(ideal, key=lambda r: r["observers.0.basis_angle"])]
    assert knowledge[0] == pytest.approx(1.0, abs=1e-10)
    assert knowledge[-1] == pytest.approx(0.5, abs=1e-10)
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(knowledge))
    assert all(r["agreement"] is None for r in rows)


@pytest.mark.analytic
def test_experiment_8_sweep_reaches_informed_consensus_only_for_strong_coupling() -> None:
    spec = load_sweep(SWEEPS / "exp8_consensus_sweep.yaml")
    rows = run_sweep(spec).rows
    first, last = rows[0], rows[-1]
    assert first["informed_consensus"] == pytest.approx(0.0, abs=1e-10)
    assert first["agreement"] == pytest.approx(1.0, abs=1e-10)  # consensus in ignorance
    assert last["informed_consensus"] == pytest.approx(1.0, abs=1e-10)
    assert last["redundancy"] == pytest.approx(6.0)


@pytest.mark.unit
def test_rows_without_observers_have_empty_observer_columns() -> None:
    spec = SweepSpec.model_validate(
        {"name": "s", "base": base(), "grid": {"interaction.uniform_theta": [1.0]}}
    )
    (row,) = run_sweep(spec).rows
    assert row["knowledge"] is None
    assert row["informed_consensus"] is None


@pytest.mark.analytic
def test_experiment_6_closed_loop_beats_open_loop_by_map_accuracy() -> None:
    import math

    rows = run_sweep(load_sweep(SWEEPS / "exp6_feedback_sweep.yaml")).rows
    assert len(rows) == 18
    for row in rows:
        theta = row["interaction.uniform_theta"]
        expected = 0.5 if row["feedback.mode"] == "open" else 1 - 0.5 * math.cos(theta / 2) ** 4
        assert row["feedback_success"] == pytest.approx(expected, abs=1e-10)


@pytest.mark.unit
def test_rows_without_feedback_have_empty_feedback_columns() -> None:
    spec = SweepSpec.model_validate(
        {"name": "s", "base": base(), "grid": {"interaction.uniform_theta": [1.0]}}
    )
    (row,) = run_sweep(spec).rows
    assert row["feedback_success"] is None
