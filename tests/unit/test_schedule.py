"""Experiment 4, delayed access: record time against delivery time."""

from __future__ import annotations

import json

import pytest

from qreality.config import ExperimentConfig
from qreality.experiments import RunResult, run_experiment

TOL = 1e-10


def cfg(delays: tuple[int, int, int], **extra: object) -> ExperimentConfig:
    data: dict[str, object] = {
        "name": "delay",
        "seed": 4,
        "n_trials": 50,
        "environment": {"n_qubits": 6},
        "interaction": {"uniform_theta": "pi"},
        "observers": [
            {"name": n, "fragment": [f"E{2 * i}", f"E{2 * i + 1}"], "delivery_delay": d}
            for i, (n, d) in enumerate(zip("ABC", delays, strict=True))
        ],
    }
    return ExperimentConfig.model_validate({**data, **extra})


def timeline(config: ExperimentConfig):  # type: ignore[no-untyped-def]
    result = run_experiment(config)
    assert result.observer is not None
    return result.observer


@pytest.mark.analytic
class TestDelayedAccess:
    def test_record_and_delivery_times(self) -> None:
        section = timeline(cfg((0, 2, 4)))
        assert [o.record_time for o in section.schedule] == [2, 4, 6]
        assert [o.delivery_time for o in section.schedule] == [2, 6, 10]
        assert [p.t for p in section.timeline] == list(range(11))

    def test_available_information_follows_the_physics(self) -> None:
        points = timeline(cfg((0, 2, 4))).timeline
        # one CNOT copy is enough at theta = pi: A at step 1, B at step 3, C at step 5
        first = {
            name: next(p.t for p in points if p.available[i] > 1 - TOL)
            for i, name in enumerate("ABC")
        }
        assert first == {"A": 1, "B": 3, "C": 5}
        assert all(p.available[2] == pytest.approx(0.5, abs=TOL) for p in points[:5])

    def test_beliefs_change_only_at_delivery(self) -> None:
        points = timeline(cfg((0, 2, 4))).timeline
        for p in points:
            expected = [1.0 if p.t >= d else 0.5 for d in (2, 6, 10)]
            assert list(p.belief) == pytest.approx(expected, abs=TOL)
            assert list(p.delivered) == [p.t >= d for d in (2, 6, 10)]

    def test_delays_alone_reproduce_the_consensus_stages(self) -> None:
        points = timeline(cfg((0, 2, 4))).timeline
        by_t = {p.t: p for p in points}
        for t, (agreement, knowledge, consensus) in {
            0: (1.0, 0.5, 0.0),
            2: (2 / 3, 2 / 3, 0.0),
            6: (2 / 3, 5 / 6, 0.0),
            10: (1.0, 1.0, 1.0),
        }.items():
            assert by_t[t].agreement == pytest.approx(agreement, abs=TOL)
            assert by_t[t].knowledge == pytest.approx(knowledge, abs=TOL)
            assert by_t[t].informed_consensus == pytest.approx(consensus, abs=TOL)

    def test_delay_changes_timing_but_not_final_beliefs_or_physics(self) -> None:
        late = run_experiment(cfg((3, 3, 3)))
        prompt = run_experiment(cfg((0, 0, 0)))
        assert late.observer is not None
        assert prompt.observer is not None
        assert late.observer.exact == prompt.observer.exact
        assert late.physical == prompt.physical
        assert late.observer.timeline[-1].informed_consensus == pytest.approx(1.0, abs=TOL)

    def test_undelivered_belief_is_the_prior_expectation(self) -> None:
        config = cfg((5, 0, 0))
        data = config.model_dump(mode="json")
        data["observers"][0]["prior"] = [0.7, 0.3]
        section = timeline(ExperimentConfig.model_validate(data))
        # before delivery: E[prior(x)] = 0.5 * 0.7 + 0.5 * 0.3
        assert section.timeline[0].belief[0] == pytest.approx(0.5, abs=TOL)
        assert section.timeline[6].belief[0] == pytest.approx(0.5, abs=TOL)
        assert section.timeline[7].belief[0] == pytest.approx(1.0, abs=TOL)

    def test_timeline_round_trips(self) -> None:
        result = run_experiment(cfg((0, 1, 2)))
        again = RunResult.from_dict(json.loads(json.dumps(result.to_dict())))
        assert again.observer == result.observer

    def test_negative_delay_is_rejected(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            cfg((0, -1, 0))


@pytest.mark.unit
class TestReviewHardening:
    def test_available_is_about_the_pointer_now_and_belief_about_the_final_pointer(self) -> None:
        # damping S after the record completes: the record was perfect about S *then*,
        # but S's final value no longer matches it, so delivered belief is lower
        config = cfg(
            (0, 0, 0),
            noise={"channels": [{"kind": "amplitude_damping", "p": 0.5, "qubits": ["S0"]}]},
        )
        section = timeline(config)
        a_record = section.schedule[0].record_time
        assert section.timeline[a_record].available[0] == pytest.approx(1.0, abs=TOL)
        assert section.timeline[-1].belief[0] < 0.9

    def test_sweeps_and_consensus_skip_the_timeline(self) -> None:
        result = run_experiment(cfg((0, 1, 2)), analyse_timeline=False)
        assert result.observer is not None
        assert result.observer.timeline == ()
        assert result.observer.schedule  # record and delivery times are still reported

    def test_results_without_sprint_5_sections_still_load(self) -> None:
        data = run_experiment(cfg((0, 0, 0))).to_dict()
        for key in ("schedule", "timeline", "filters"):
            del data["observer"][key]
        again = RunResult.from_dict(json.loads(json.dumps(data)))
        assert again.observer is not None
        assert again.observer.timeline == ()
