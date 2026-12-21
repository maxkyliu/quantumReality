"""Tests for the stepwise runner, RunResult and its exports."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from qreality.config import ExperimentConfig, config_hash, load_config
from qreality.experiments import RunResult, run_experiment
from qreality.export import (
    write_profile_csv,
    write_result_json,
    write_rows_csv,
    write_steps_csv,
)

LIBRARY = Path(__file__).parents[2] / "src" / "qreality" / "experiments" / "library"
TOL = 1e-10


def baseline(n_env: int = 3, theta: str | float = "pi/2", **extra: object) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "b",
            "seed": 7,
            "environment": {"n_qubits": n_env},
            "interaction": {"uniform_theta": theta},
            **extra,
        }
    )


@pytest.mark.unit
class TestRunExperiment:
    def test_one_step_per_coupling_plus_initial(self) -> None:
        result = run_experiment(baseline(n_env=3))
        assert [s.index for s in result.physical.steps] == [0, 1, 2, 3]
        assert result.physical.steps[0].label == "initial"
        assert "S0->E2" in result.physical.steps[3].label
        assert result.physical.representation == "statevector"

    def test_stepwise_coherence_follows_closed_form(self) -> None:
        theta = math.pi / 2
        result = run_experiment(baseline(n_env=4, theta=theta))
        c = math.cos(theta / 2)
        for k, step in enumerate(result.physical.steps):
            assert step.system.pointer_coherence == pytest.approx(c**k / 2, abs=TOL)

    def test_noisy_config_uses_density_path_and_logs_channels(self) -> None:
        result = run_experiment(load_config(LIBRARY / "mvp_3_partial_noisy.yaml"))
        assert result.physical.representation == "density_matrix"
        assert result.physical.steps[-1].label.startswith("dephasing")
        assert len(result.physical.steps) == 1 + 6 + 1

    def test_final_is_last_step(self) -> None:
        result = run_experiment(baseline())
        assert result.physical.final == result.physical.steps[-1]

    def test_two_system_qubits_report_no_pointer_coherence(self) -> None:
        cfg = ExperimentConfig.model_validate(
            {
                "name": "two",
                "seed": 0,
                "system": {"n_qubits": 2},
                "environment": {"n_qubits": 1},
                "interaction": {"couplings": [{"control": "S0", "target": "E0", "theta": "pi"}]},
            }
        )
        final = run_experiment(cfg).physical.final.system
        assert final.pointer_coherence is None
        assert final.entropy == pytest.approx(1.0, abs=TOL)
        assert len(final.rho_real) == 4

    def test_provenance_records_hash_seed_and_versions(self) -> None:
        cfg = baseline()
        prov = run_experiment(cfg).provenance
        assert prov.config_hash == config_hash(cfg)
        assert prov.seed == 7
        assert prov.qreality_version
        assert prov.numpy_version

    def test_records_section_is_filled_and_observer_stays_empty(self) -> None:
        result = run_experiment(baseline(n_env=3, theta="pi"))
        assert result.records is not None
        assert result.records.headline_redundancy == pytest.approx(3.0)
        assert [row.m for row in result.records.profile.rows] == [1, 2, 3]
        assert result.observer is None

    def test_records_can_be_skipped(self) -> None:
        assert run_experiment(baseline(), analyse_records=False).records is None

    def test_no_environment_means_no_records(self) -> None:
        cfg = ExperimentConfig.model_validate(
            {"name": "e", "seed": 0, "environment": {"n_qubits": 0}}
        )
        assert run_experiment(cfg).records is None

    def test_reruns_are_identical(self) -> None:
        cfg = load_config(LIBRARY / "mvp_3_partial_noisy.yaml")
        assert run_experiment(cfg).to_dict() == run_experiment(cfg).to_dict()

    def test_result_is_immutable(self) -> None:
        result = run_experiment(baseline())
        with pytest.raises(AttributeError):
            result.physical = result.physical  # type: ignore[misc]


@pytest.mark.unit
class TestExports:
    def test_json_round_trip_keeps_sections_separate(self, tmp_path: Path) -> None:
        result = run_experiment(baseline())
        path = tmp_path / "out" / "result.json"
        write_result_json(result, path)
        data = json.loads(path.read_text())
        assert set(data) == {"config", "provenance", "physical", "records", "observer", "feedback"}
        assert data["feedback"] is None  # no feedback configured
        assert data["physical"]["steps"][0]["system"]["purity"] == pytest.approx(1.0)
        assert RunResult.from_dict(data) == result
        assert data["records"]["redundancy"]["0.1"] is None or isinstance(
            data["records"]["redundancy"]["0.1"], float
        )

    def test_profile_csv_has_one_row_per_fragment_size(self, tmp_path: Path) -> None:
        result = run_experiment(baseline(n_env=4))
        path = tmp_path / "records.csv"
        write_profile_csv(result, path)
        rows = list(csv.DictReader(path.open()))
        assert [int(r["m"]) for r in rows] == [1, 2, 3, 4]
        assert {"accessible_lower", "mutual_information", "holevo"} <= set(rows[0])

    def test_steps_csv_has_one_row_per_step(self, tmp_path: Path) -> None:
        result = run_experiment(baseline(n_env=2))
        path = tmp_path / "steps.csv"
        write_steps_csv(result, path)
        rows = list(csv.DictReader(path.open()))
        assert len(rows) == 3
        assert set(rows[0]) >= {"index", "label", "purity", "entropy", "pointer_coherence"}

    def test_rows_csv_rejects_inconsistent_columns(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="columns"):
            write_rows_csv([{"a": 1}, {"b": 2}], tmp_path / "x.csv")

    def test_rows_csv_rejects_empty_input(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no rows"):
            write_rows_csv([], tmp_path / "x.csv")
