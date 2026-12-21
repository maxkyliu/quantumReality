"""Unit tests for the observer layer: joint sampling, inference, metrics and controls."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from qreality.config import ExperimentConfig
from qreality.experiments import RunResult, run_experiment
from qreality.information import global_state
from qreality.observers import (
    joint_distribution,
    likelihoods,
    observation_steps,
    observer_section,
    posterior_table,
)

TOL = 1e-10


def cfg(observers: list[dict[str, object]], **data: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "obs",
        "seed": 5,
        "environment": {"n_qubits": 6},
        "interaction": {"uniform_theta": "pi"},
        "observers": observers,
    }
    return ExperimentConfig.model_validate({**base, **data})


def three(**extra: object) -> list[dict[str, object]]:
    return [
        {"name": n, "fragment": [f"E{2 * i}", f"E{2 * i + 1}"], **extra}
        for i, n in enumerate("ABC")
    ]


@pytest.mark.unit
class TestJointDistribution:
    def test_table_is_normalised_with_one_axis_per_observer(self) -> None:
        config = cfg(three())
        table = joint_distribution(global_state(config), config)
        assert table.probs.shape == (2, 4, 4, 4)
        assert table.probs.sum() == pytest.approx(1.0, abs=TOL)
        assert (table.probs >= 0).all()

    def test_ideal_copies_only_produce_matching_records(self) -> None:
        config = cfg(three())
        probs = joint_distribution(global_state(config), config).probs
        assert probs[0, 0, 0, 0] == pytest.approx(0.5, abs=TOL)
        assert probs[1, 3, 3, 3] == pytest.approx(0.5, abs=TOL)

    def test_observers_do_not_modify_the_physical_state(self) -> None:
        config = cfg(three(basis_angle=0.7, readout_error=0.1))
        state = global_state(config)
        before = hashlib.sha256(state.state.tobytes()).hexdigest()
        observer_section(config, state=state)
        assert hashlib.sha256(state.state.tobytes()).hexdigest() == before

    def test_density_route_matches_pure_route(self) -> None:
        config = cfg(three(basis_angle=0.4, readout_error=0.05), interaction={"uniform_theta": 2})
        pure = observer_section(config)
        mixed = observer_section(config, state=global_state(config, force_density=True))
        assert pure is not None
        assert mixed is not None
        assert pure.exact is not None
        assert mixed.exact is not None
        assert mixed.exact.knowledge == pytest.approx(pure.exact.knowledge, abs=TOL)
        assert mixed.exact.agreement == pytest.approx(pure.exact.agreement, abs=TOL)


@pytest.mark.unit
class TestInference:
    def test_posterior_is_prior_times_likelihood(self) -> None:
        prior = np.array([0.8, 0.2])
        likelihood = np.array([[0.9, 0.1], [0.3, 0.7]])  # rows x, columns record
        post = posterior_table(prior, likelihood)
        assert post[0] == pytest.approx([0.72 / 0.78, 0.06 / 0.78])
        assert post[1] == pytest.approx([0.08 / 0.22, 0.14 / 0.22])

    def test_impossible_pointer_values_get_uninformative_likelihoods(self) -> None:
        config = cfg([{"name": "A", "fragment": ["E0"]}], system={"initial_state": "zero"})
        table = joint_distribution(global_state(config), config)
        (likelihood,) = likelihoods(table)
        assert likelihood[1] == pytest.approx([0.5, 0.5])
        assert not np.isnan(likelihood).any()

    def test_non_uniform_prior_shifts_posterior(self) -> None:
        config = cfg([{"name": "A", "fragment": ["E0"], "readout_error": 0.2, "prior": [0.9, 0.1]}])
        section = observer_section(config)
        assert section is not None
        for trial in section.trials[:50]:
            (obs,) = trial.observations
            lik = [0.8, 0.2] if obs.record == "0" else [0.2, 0.8]  # P(record | x = 0, 1)
            norm = 0.9 * lik[0] + 0.1 * lik[1]
            assert obs.posterior == pytest.approx((0.9 * lik[0] / norm, 0.1 * lik[1] / norm))

    def test_two_system_qubits_give_posteriors_over_four_values(self) -> None:
        config = ExperimentConfig.model_validate(
            {
                "name": "two",
                "seed": 1,
                "system": {"n_qubits": 2},
                "environment": {"n_qubits": 2},
                "interaction": {
                    "couplings": [
                        {"control": "S0", "target": "E0", "theta": "pi"},
                        {"control": "S1", "target": "E1", "theta": "pi"},
                    ]
                },
                "observers": [
                    {"name": "both", "fragment": ["E0", "E1"]},
                    {"name": "half", "fragment": []},
                ],
            }
        )
        section = observer_section(config)
        assert section is not None
        assert section.observers[0].knowledge == pytest.approx(1.0, abs=TOL)
        assert section.observers[1].knowledge == pytest.approx(0.25, abs=TOL)
        assert len(section.trials[0].observations[0].posterior) == 4


@pytest.mark.unit
class TestNegativeControls:
    def test_observer_without_fragment_keeps_prior_whatever_others_learn(self) -> None:
        observers = [*three(), {"name": "blind", "fragment": [], "prior": [0.7, 0.3]}]
        section = observer_section(cfg(observers, environment={"n_qubits": 7}))
        assert section is not None
        for trial in section.trials:
            assert trial.observations[3].posterior == pytest.approx((0.7, 0.3))
        assert section.observers[0].status == "Knows state"
        assert section.observers[3].status == "Uncertain"

    def test_uncorrelated_fragment_keeps_prior(self) -> None:
        config = cfg(
            [{"name": "A", "fragment": ["E0"]}, {"name": "far", "fragment": ["E2"]}],
            environment={"n_qubits": 3},
            interaction={"couplings": [{"control": "S0", "target": "E0", "theta": "pi"}]},
        )
        section = observer_section(config)
        assert section is not None
        assert all(t.observations[1].posterior == pytest.approx((0.5, 0.5)) for t in section.trials)

    def test_x_basis_observers_learn_nothing_from_cnot_records(self) -> None:
        section = observer_section(cfg(three(basis_angle="pi/2")))
        assert section is not None
        assert section.exact is not None
        assert section.exact.knowledge == pytest.approx(0.5, abs=TOL)
        assert section.exact.informed_consensus == pytest.approx(0.0, abs=TOL)
        assert section.exact.agreement == pytest.approx(1.0, abs=TOL)  # consensus in ignorance
        for trial in section.trials:
            for obs in trial.observations:
                assert obs.posterior == pytest.approx((0.5, 0.5))

    def test_readout_error_one_half_erases_records(self) -> None:
        section = observer_section(cfg(three(readout_error=0.5)))
        assert section is not None
        assert section.exact is not None
        assert section.exact.knowledge == pytest.approx(0.5, abs=TOL)


@pytest.mark.unit
class TestMetricsAndTrials:
    def test_ideal_copies_give_informed_consensus(self) -> None:
        section = observer_section(cfg(three()))
        assert section is not None
        assert section.exact is not None
        exact = section.exact
        assert (exact.agreement, exact.knowledge, exact.informed_consensus) == pytest.approx(
            (1.0, 1.0, 1.0), abs=TOL
        )
        assert exact.jsd == pytest.approx(0.0, abs=TOL)
        assert exact.map_agreement == pytest.approx(1.0, abs=TOL)
        assert [o.status for o in section.observers] == ["Knows state"] * 3

    def test_single_observer_has_no_pairwise_metrics(self) -> None:
        section = observer_section(cfg([{"name": "A", "fragment": ["E0"]}]))
        assert section is not None
        assert section.exact is not None
        assert section.exact.agreement is None
        assert section.exact.jsd is None
        assert section.exact.map_agreement is None
        assert "agreement" not in section.sampled

    def test_no_observers_gives_no_section(self) -> None:
        assert observer_section(cfg([])) is None

    def test_trials_are_reproducible_and_seeded(self) -> None:
        a = observer_section(cfg(three(readout_error=0.1)))
        b = observer_section(cfg(three(readout_error=0.1)))
        c = observer_section(cfg(three(readout_error=0.1), seed=6))
        assert a is not None
        assert b is not None
        assert c is not None
        assert a.trials == b.trials
        assert a.trials != c.trials
        assert len(a.trials) == 1000

    def test_sampled_estimates_bracket_exact_values(self) -> None:
        section = observer_section(
            cfg(three(readout_error=0.1), interaction={"uniform_theta": 2.2}, n_trials=4000)
        )
        assert section is not None
        assert section.exact is not None
        for name in ("agreement", "knowledge", "informed_consensus", "jsd"):
            est = section.sampled[name]
            assert est.ci_low <= getattr(section.exact, name) <= est.ci_high
            assert est.ci_low <= est.mean <= est.ci_high

    def test_true_value_frequencies_follow_born_rule(self) -> None:
        section = observer_section(cfg(three(), n_trials=4000))
        assert section is not None
        ones = sum(t.true_value for t in section.trials) / len(section.trials)
        assert ones == pytest.approx(0.5, abs=0.03)

    def test_exact_metrics_are_skipped_when_the_table_is_too_large(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import qreality.observers.section as section_module

        monkeypatch.setattr(section_module, "MAX_EXACT_OUTCOMES", 16)
        section = observer_section(cfg(three()))
        assert section is not None
        assert section.exact is None
        assert section.sampled["informed_consensus"].mean == pytest.approx(1.0)
        assert [o.status for o in section.observers] == ["Knows state"] * 3

    def test_evidence_log_names_qubits_step_and_record(self) -> None:
        section = observer_section(cfg(three()))
        assert section is not None
        obs = section.trials[0].observations[1]
        assert obs.observer == "B"
        assert obs.qubits == ("E2", "E3")
        assert obs.step == 4  # B's record is complete after step 4
        assert obs.record in {"00", "11"}


@pytest.mark.unit
class TestObservationTime:
    def test_default_is_when_the_record_is_complete(self) -> None:
        # E0,E1 are coupled at steps 1-2, E2,E3 at 3-4, E4,E5 at 5-6
        assert observation_steps(cfg(three())) == (2, 4, 6)

    def test_untouched_fragment_is_read_at_the_start(self) -> None:
        config = cfg(
            [{"name": "A", "fragment": ["E2"]}],
            environment={"n_qubits": 3},
            interaction={"couplings": [{"control": "S0", "target": "E0", "theta": "pi"}]},
        )
        assert observation_steps(config) == (0,)

    def test_reading_after_the_fragment_stops_changing_is_allowed(self) -> None:
        observers = three()
        observers[0]["observe_at_step"] = 2  # E0, E1 are coupled at steps 1 and 2
        assert observation_steps(cfg(observers))[0] == 2

    def test_reading_a_fragment_that_changes_later_is_rejected(self) -> None:
        observers = three()
        observers[2]["observe_at_step"] = 3  # E4, E5 are coupled at steps 5 and 6
        with pytest.raises(ValueError, match="Experiment 4"):
            observation_steps(cfg(observers))

    def test_reading_beyond_the_last_step_is_rejected(self) -> None:
        observers = three()
        observers[0]["observe_at_step"] = 9
        with pytest.raises(ValueError, match="only 6"):
            observation_steps(cfg(observers))

    def test_noise_on_a_fragment_counts_as_a_change(self) -> None:
        observers = three()
        observers[0]["observe_at_step"] = 2
        config = cfg(
            observers, noise={"channels": [{"kind": "dephasing", "p": 0.1, "qubits": ["E1"]}]}
        )
        with pytest.raises(ValueError, match="dephasing"):
            observation_steps(config)


@pytest.mark.unit
class TestRunnerIntegration:
    def test_run_result_round_trips_with_observers(self) -> None:
        result = run_experiment(cfg(three(readout_error=0.05), n_trials=50))
        assert result.observer is not None
        again = RunResult.from_dict(json.loads(json.dumps(result.to_dict())))
        assert again.observer == result.observer

    def test_runner_can_skip_observers(self) -> None:
        result = run_experiment(cfg(three()), analyse_observers=False)
        assert result.observer is None

    def test_probabilities_are_not_nan_for_pure_pointer(self) -> None:
        section = observer_section(cfg(three(), system={"initial_state": "one"}))
        assert section is not None
        assert section.exact is not None
        assert math.isfinite(section.exact.knowledge)


@pytest.mark.unit
class TestReviewHardening:
    def test_basis_angle_sign_reads_plus_and_minus_correctly(self) -> None:
        config = cfg(
            [{"name": "A", "fragment": ["E0", "E1"], "basis_angle": "pi/2"}],
            environment={"n_qubits": 2, "initial_state": ["plus", "minus"]},
            interaction={},
        )
        probs = joint_distribution(global_state(config), config).probs
        # E0 = |+> reads 0 along +X, E1 = |-> reads 1: record "01" = index 1 every time
        assert probs[:, 1].sum() == pytest.approx(1.0, abs=TOL)

    def test_out_of_order_interleaved_fragments_match_brute_force(self) -> None:
        config = cfg(
            [
                {"name": "A", "fragment": ["E2", "E0"], "basis_angle": 0.6, "readout_error": 0.1},
                {"name": "B", "fragment": ["E1"], "basis_angle": 1.1},
            ],
            environment={"n_qubits": 4},
            interaction={"uniform_theta": 1.7},
        )
        gs = global_state(config)
        table = joint_distribution(gs, config).probs
        # brute force: rotate, square, marginalise, flip — all with einsum on named axes
        from qreality.physics import ry
        from qreality.physics.gates import apply_single

        psi = gs.state
        for q, a in ((3, 0.6), (1, 0.6), (2, 1.1)):
            psi = apply_single(psi, ry(-a), q, 5)
        p = (np.abs(psi) ** 2).reshape([2] * 5)  # axes s, e0, e1, e2, e3
        flip = np.array([[0.9, 0.1], [0.1, 0.9]])
        expected = np.einsum("sabcd,Cc,Aa->sCAb", p, flip, flip).reshape(2, 4, 2)
        assert np.allclose(table, expected, atol=1e-12)

    def test_n_trials_is_capped(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            cfg(three(), n_trials=10**6)

    def test_evidence_log_is_truncated_but_metrics_use_every_trial(self) -> None:
        from qreality.observers.trials import MAX_LOGGED_TRIALS

        section = observer_section(cfg(three(readout_error=0.1), n_trials=MAX_LOGGED_TRIALS + 500))
        assert section is not None
        assert len(section.trials) == MAX_LOGGED_TRIALS
        assert section.n_trials == MAX_LOGGED_TRIALS + 500
        assert section.sampled["knowledge"].n == MAX_LOGGED_TRIALS + 500

    def test_tied_posteriors_count_as_map_agreement(self) -> None:
        from qreality.observers.metrics import per_outcome

        tied = np.array([[0.5, 0.5]])
        nudged = np.array([[0.5 - 1e-15, 0.5 + 1e-15]])
        values = per_outcome([tied, nudged], np.array([0]), delta=0.1)
        assert values["map_agreement"][0] == 1.0

    def test_roundoff_probabilities_are_cleaned_from_the_table(self) -> None:
        config = cfg([{"name": "A", "fragment": ["E0"]}], system={"initial_state": "zero"})
        mixed = global_state(config, force_density=True)
        noisy = type(mixed)(
            state=mixed.state + 1e-15 * np.diag(np.arange(mixed.state.shape[0]) % 3),
            is_pure=False,
            n_system=mixed.n_system,
            n_env=mixed.n_env,
        )
        (likelihood,) = likelihoods(joint_distribution(noisy, config))
        assert likelihood[1] == pytest.approx([0.5, 0.5])  # x = 1 is impossible
