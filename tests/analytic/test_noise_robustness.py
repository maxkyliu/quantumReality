"""Experiment 7: how redundancy and agreement survive noise (proposal §9).

Environmental noise is a physical channel on the record qubits; detector noise is the
observer's readout error. The two act on different layers, so they are checked apart:
- dephasing commutes with Z-basis records, so the records (and R_δ) survive any p;
- depolarising flips each record with probability p/2, a binary symmetric channel;
- readout error never touches the records (R_δ unchanged) but lowers what observers know.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from qreality.config import ExperimentConfig
from qreality.experiments import SweepSpec, load_sweep, run_experiment, run_sweep
from qreality.information import binary_entropy

LIBRARY = Path(__file__).parents[2] / "src" / "qreality" / "experiments" / "library"
TOL = 1e-9


def config(kind: str, p: float, n_env: int = 4, readout: float = 0.0) -> ExperimentConfig:
    qubits = [f"E{i}" for i in range(n_env)]
    return ExperimentConfig.model_validate(
        {
            "name": "exp7",
            "idealisation": "noisy",
            "seed": 7,
            "n_trials": 200,
            "environment": {"n_qubits": n_env},
            "interaction": {"uniform_theta": "pi"},
            "noise": {"channels": [{"kind": kind, "p": p, "qubits": qubits}]},
            "observers": [{"name": "A", "fragment": ["E0"], "readout_error": readout}],
        }
    )


def one_qubit_information(cfg: ExperimentConfig) -> float:
    records = run_experiment(cfg).records
    assert records is not None
    return records.profile.rows[0].accessible_lower


@pytest.mark.analytic
class TestEnvironmentalNoise:
    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 1.0])
    def test_dephasing_keeps_pointer_records_and_full_redundancy(self, p: float) -> None:
        records = run_experiment(config("dephasing", p)).records
        assert records is not None
        assert all(
            row.accessible_lower == pytest.approx(1.0, abs=TOL) for row in records.profile.rows
        )
        assert records.headline_redundancy == pytest.approx(4.0)

    @pytest.mark.parametrize("p", [0.1, 0.3, 0.6])
    def test_depolarising_is_a_binary_symmetric_channel_on_each_record(self, p: float) -> None:
        expected = 1.0 - binary_entropy(p / 2)
        assert one_qubit_information(config("depolarising", p)) == pytest.approx(expected, abs=TOL)

    def test_full_depolarising_erases_every_record(self) -> None:
        records = run_experiment(config("depolarising", 1.0)).records
        assert records is not None
        assert records.profile.rows[-1].accessible_lower == pytest.approx(0.0, abs=TOL)
        assert records.headline_redundancy is None

    @pytest.mark.parametrize("p", [0.2, 0.5])
    def test_amplitude_damping_is_a_z_channel_on_each_record(self, p: float) -> None:
        # record 1 decays to 0 with probability p; record 0 is untouched (a Z-channel)
        q0 = 0.5 * (1 + p)  # P(reading 0)
        expected = binary_entropy(q0) - 0.5 * binary_entropy(p)
        assert one_qubit_information(config("amplitude_damping", p)) == pytest.approx(
            expected, abs=TOL
        )


@pytest.mark.analytic
class TestDetectorNoiseIsSeparate:
    @pytest.mark.parametrize("readout", [0.05, 0.2])
    def test_readout_error_leaves_the_records_untouched(self, readout: float) -> None:
        clean = run_experiment(config("depolarising", 0.2)).records
        noisy = run_experiment(config("depolarising", 0.2, readout=readout)).records
        assert clean is not None
        assert noisy is not None
        assert noisy.profile == clean.profile
        assert noisy.headline_redundancy == clean.headline_redundancy

    @pytest.mark.parametrize(("p", "readout"), [(0.0, 0.1), (0.2, 0.0), (0.2, 0.15)])
    def test_knowledge_follows_the_combined_flip_probability(
        self, p: float, readout: float
    ) -> None:
        # one record bit through BSC(p/2) then readout BSC(eps): flip q = a + e − 2ae;
        # with a uniform prior the posterior on the truth is 1 − q or q, so K = (1−q)² + q²
        a = p / 2
        q = a + readout - 2 * a * readout
        observer = run_experiment(config("depolarising", p, readout=readout)).observer
        assert observer is not None
        assert observer.exact is not None
        assert observer.exact.knowledge == pytest.approx((1 - q) ** 2 + q**2, abs=TOL)


def linked_spec(**overrides: object) -> SweepSpec:
    data: dict[str, object] = {
        "name": "linked",
        "base": {
            "name": "b",
            "seed": 1,
            "environment": {"n_qubits": 2},
            "interaction": {"uniform_theta": "pi"},
            "observers": [
                {"name": "A", "fragment": ["E0"]},
                {"name": "B", "fragment": ["E1"]},
            ],
        },
        "grid": {"observers.0.readout_error": [0.0, 0.1]},
        "linked": {"observers.0.readout_error": ["observers.1.readout_error"]},
    }
    data.update(overrides)
    return SweepSpec.model_validate(data)


@pytest.mark.unit
class TestLinkedPaths:
    def test_followers_take_the_leader_value(self) -> None:
        spec = linked_spec()
        configs = [spec.config_at(point) for point in spec.points()]
        assert [c.observers[1].readout_error for c in configs] == [0.0, 0.1]

    def test_rows_show_the_leader_only(self) -> None:
        rows = run_sweep(linked_spec()).rows
        assert "observers.1.readout_error" not in rows[0]
        assert [row["observers.0.readout_error"] for row in rows] == [0.0, 0.1]

    def test_leader_must_be_a_grid_path(self) -> None:
        with pytest.raises(ValidationError, match="not a grid path"):
            linked_spec(linked={"seed": ["observers.1.readout_error"]})

    def test_follower_cannot_also_be_swept(self) -> None:
        with pytest.raises(ValidationError, match="also a grid path"):
            linked_spec(
                grid={"observers.0.readout_error": [0.0], "observers.1.readout_error": [0.0]},
                linked={"observers.0.readout_error": ["observers.1.readout_error"]},
            )

    def test_leader_cannot_follow_itself(self) -> None:
        with pytest.raises(ValidationError, match="lists itself"):
            linked_spec(linked={"observers.0.readout_error": ["observers.0.readout_error"]})

    def test_follower_path_must_exist(self) -> None:
        with pytest.raises(ValidationError, match="unknown parameter path"):
            linked_spec(linked={"observers.0.readout_error": ["observers.5.readout_error"]})

    def test_follower_cannot_follow_two_leaders(self) -> None:
        with pytest.raises(ValidationError, match="follows more than one"):
            linked_spec(
                grid={"observers.0.readout_error": [0.0], "observers.0.basis_angle": [0.0]},
                linked={
                    "observers.0.readout_error": ["observers.1.readout_error"],
                    "observers.0.basis_angle": ["observers.1.readout_error"],
                },
            )


@pytest.fixture(scope="module")
def rows() -> tuple[dict[str, object], ...]:
    spec = load_sweep(LIBRARY / "sweeps" / "exp7_noise_robustness.yaml")
    return run_sweep(spec).rows


@pytest.mark.analytic
class TestExperiment7Library:
    @staticmethod
    def pick(
        rows: tuple[dict[str, object], ...], kind: str, p: float, eps: float
    ) -> dict[str, object]:
        (row,) = [
            r
            for r in rows
            if r["noise.channels.0.kind"] == kind
            and math.isclose(float(r["noise.channels.0.p"]), p)  # type: ignore[arg-type]
            and math.isclose(float(r["observers.0.readout_error"]), eps)  # type: ignore[arg-type]
        ]
        return row

    def test_dephasing_never_lowers_redundancy(self, rows: tuple[dict[str, object], ...]) -> None:
        for row in rows:
            if row["noise.channels.0.kind"] == "dephasing":
                assert row["redundancy"] == pytest.approx(6.0)

    def test_depolarising_destroys_redundancy_and_informed_consensus(
        self, rows: tuple[dict[str, object], ...]
    ) -> None:
        clean = self.pick(rows, "depolarising", 0.0, 0.0)
        erased = self.pick(rows, "depolarising", 1.0, 0.0)
        assert clean["redundancy"] == pytest.approx(6.0)
        assert erased["redundancy"] is None
        # consensus in ignorance: everyone agrees (uniform posteriors) and no one knows
        assert erased["agreement"] == pytest.approx(1.0)
        assert erased["knowledge"] == pytest.approx(0.5)
        assert erased["informed_consensus"] == pytest.approx(0.0)

    def test_readout_error_lowers_consensus_but_not_redundancy(
        self, rows: tuple[dict[str, object], ...]
    ) -> None:
        clean = self.pick(rows, "dephasing", 0.0, 0.0)
        noisy = self.pick(rows, "dephasing", 0.0, 0.1)
        assert noisy["redundancy"] == clean["redundancy"]
        assert noisy["informed_consensus"] < clean["informed_consensus"]  # type: ignore[operator]

    def test_redundancy_never_rises_with_depolarising_strength(
        self, rows: tuple[dict[str, object], ...]
    ) -> None:
        series = sorted(
            (float(r["noise.channels.0.p"]), r["redundancy"] or 0.0)  # type: ignore[arg-type]
            for r in rows
            if r["noise.channels.0.kind"] == "depolarising" and r["observers.0.readout_error"] == 0
        )
        values = [value for _, value in series]
        assert values == sorted(values, reverse=True)


@pytest.mark.analytic
def test_observers_cannot_tell_environmental_from_detector_noise(
    rows: tuple[dict[str, object], ...],
) -> None:
    # depolarising p flips each Z record with probability p/2, exactly like readout error
    # ε = p/2: every observer statistic agrees, but only one world keeps redundant records
    world = TestExperiment7Library.pick(rows, "depolarising", 0.1, 0.0)
    detector = TestExperiment7Library.pick(rows, "dephasing", 0.0, 0.05)
    for metric in ("knowledge", "agreement", "informed_consensus", "jsd", "map_agreement"):
        assert world[metric] == pytest.approx(detector[metric], abs=TOL)
    assert world["redundancy"] == pytest.approx(2.0)
    assert detector["redundancy"] == pytest.approx(6.0)


@pytest.mark.analytic
def test_noise_on_the_environment_never_touches_the_system_state(
    rows: tuple[dict[str, object], ...],
) -> None:
    # channels act on E after the couplings; ρ_S = Tr_E ρ is unchanged by any CPTP map on E
    clean = TestExperiment7Library.pick(rows, "dephasing", 0.0, 0.0)
    for row in rows:
        for metric in ("purity", "entropy", "pointer_coherence"):
            assert row[metric] == pytest.approx(clean[metric], abs=TOL)
