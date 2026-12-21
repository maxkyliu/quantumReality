"""Feedback mode (FR-09): an observer's record selects an explicit, logged channel on S."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from qreality.config import ExperimentConfig
from qreality.experiments import RunResult, run_experiment
from qreality.physics.actions import ACTIONS, action_kraus

TOL = 1e-10


def cfg(
    theta: float = math.pi,
    m: int = 2,
    feedback: dict[str, Any] | None = None,
    readout: float = 0.0,
    angle: float = 0.0,
    **extra: Any,
) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "fb",
        "seed": 3,
        "n_trials": 200,
        "environment": {"n_qubits": m + 1},
        "interaction": {"uniform_theta": theta},
        "observers": [
            {
                "name": "A",
                "fragment": [f"E{i}" for i in range(m)],
                "readout_error": readout,
                "basis_angle": angle,
            }
        ],
        "feedback": {"observer": "A", "rules": {0: "identity", 1: "flip"}, "goal": 0}
        if feedback is None
        else feedback,
        **extra,
    }
    return ExperimentConfig.model_validate(data)


def section(config: ExperimentConfig):  # type: ignore[no-untyped-def]
    result = run_experiment(config, analyse_records=False)
    assert result.feedback is not None
    return result.feedback


@pytest.mark.unit
class TestActions:
    @pytest.mark.parametrize("name", sorted(ACTIONS))
    def test_every_action_is_trace_preserving(self, name: str) -> None:
        total = sum(k.conj().T @ k for k in action_kraus(name))
        assert np.allclose(total, np.eye(2))

    def test_unknown_action(self) -> None:
        with pytest.raises(ValueError, match="unknown action"):
            action_kraus("teleport")


@pytest.mark.unit
class TestConfig:
    def test_observer_must_exist(self) -> None:
        with pytest.raises(ValidationError, match="feedback observer 'Z'"):
            cfg(feedback={"observer": "Z", "rules": {0: "identity"}})

    def test_rule_values_must_be_pointer_values(self) -> None:
        with pytest.raises(ValidationError, match="pointer value 2"):
            cfg(feedback={"observer": "A", "rules": {2: "flip"}})

    def test_target_must_be_a_system_qubit(self) -> None:
        with pytest.raises(ValidationError, match="system qubit"):
            cfg(feedback={"observer": "A", "rules": {}, "target": "E0"})

    def test_unknown_action_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            cfg(feedback={"observer": "A", "rules": {1: "teleport"}})

    def test_no_feedback_means_no_section(self) -> None:
        config = cfg().model_copy(update={"feedback": None})
        assert run_experiment(config, analyse_records=False).feedback is None


@pytest.mark.unit
class TestLog:
    def test_one_branch_per_possible_record_with_separate_layers(self) -> None:
        fb = section(cfg(theta=math.pi))
        assert [b.record for b in fb.branches] == ["00", "11"]
        zero, one = fb.branches
        assert zero.probability == pytest.approx(0.5)
        assert zero.belief == pytest.approx((1.0, 0.0))
        assert zero.decision.action == "identity"
        assert one.decision.action == "flip"
        assert "MAP" in one.decision.trigger
        assert one.intervention.channel == "flip on S0"
        assert one.intervention.rho_before != one.intervention.rho_after
        assert zero.intervention.rho_before == zero.intervention.rho_after
        assert fb.t == len(run_experiment(cfg(), analyse_records=False).physical.steps)

    def test_open_loop_ignores_the_record(self) -> None:
        fb = section(
            cfg(
                feedback={
                    "observer": "A",
                    "mode": "open",
                    "open_action": "flip",
                    "rules": {},
                    "goal": 0,
                }
            )
        )
        assert {b.decision.action for b in fb.branches} == {"flip"}
        assert all(b.decision.trigger == "open loop" for b in fb.branches)

    def test_unconfident_observer_uses_the_default_action(self) -> None:
        fb = section(
            cfg(
                theta=math.pi / 3,
                m=1,
                feedback={
                    "observer": "A",
                    "rules": {0: "identity", 1: "flip"},
                    "confident_only": True,
                    "default_action": "reset_plus",
                },
            )
        )
        zero = next(b for b in fb.branches if b.record == "0")
        assert zero.decision.action == "reset_plus"
        assert "< 0.9" in zero.decision.trigger

    def test_map_ties_pick_the_lowest_value_and_say_so(self) -> None:
        fb = section(cfg(theta=0.0, m=1))
        (only,) = fb.branches
        assert only.decision.action == "identity"
        assert "tie" in only.decision.trigger

    def test_round_trips_through_json(self) -> None:
        result = run_experiment(cfg(theta=2.0, readout=0.1), analyse_records=False)
        again = RunResult.from_dict(json.loads(json.dumps(result.to_dict())))
        assert again.feedback == result.feedback


@pytest.mark.unit
class TestInvariants:
    """Probabilities change only when an explicit, logged channel acts (FR-09)."""

    @settings(max_examples=25, deadline=None)
    @given(
        theta=st.floats(0, math.pi),
        m=st.integers(1, 3),
        readout=st.floats(0, 0.5),
        angle=st.floats(0, math.pi),
        dephase=st.floats(0, 1),
    )
    def test_identity_policy_leaves_the_system_exactly_alone(
        self, theta: float, m: int, readout: float, angle: float, dephase: float
    ) -> None:
        config = cfg(
            theta,
            m,
            feedback={"observer": "A", "rules": {0: "identity", 1: "identity"}},
            readout=readout,
            angle=angle,
            noise={"channels": [{"kind": "dephasing", "p": dephase, "qubits": ["E0"]}]},
        )
        fb = section(config)
        assert np.allclose(fb.rho_after_real, fb.rho_before_real, atol=TOL)
        assert np.allclose(fb.rho_after_imag, fb.rho_before_imag, atol=TOL)
        assert all(b.intervention.rho_before == b.intervention.rho_after for b in fb.branches)

    def test_before_state_is_the_physical_final_state(self) -> None:
        result = run_experiment(cfg(theta=2.1, readout=0.2), analyse_records=False)
        assert result.feedback is not None
        final = result.physical.steps[-1].system
        assert np.allclose(result.feedback.rho_before_real, final.rho_real, atol=TOL)

    def test_feedback_never_changes_earlier_layers(self) -> None:
        with_fb = run_experiment(cfg(theta=2.0))
        without = run_experiment(with_fb.config.model_copy(update={"feedback": None}))
        assert with_fb.physical == without.physical
        assert with_fb.records == without.records
        assert with_fb.observer == without.observer

    def test_change_happens_only_on_branches_with_a_non_identity_action(self) -> None:
        fb = section(cfg(theta=math.pi))
        for branch in fb.branches:
            changed = branch.intervention.rho_before != branch.intervention.rho_after
            assert changed == (branch.decision.action != "identity")


@pytest.mark.analytic
class TestOracle:
    """Closed-form feedback results for the ideal CRy model with S in |+>.

    A Z-basis observer of m qubits sees a 1 only if x = 1, so its MAP guess is wrong only
    when x = 1 and every bit reads 0: P = ½ cos^{2m}(θ/2). Correcting with X toward goal 0
    therefore succeeds with probability 1 − ½ cos^{2m}(θ/2); doing nothing succeeds with ½.
    """

    @pytest.mark.parametrize("theta", [0.0, math.pi / 4, math.pi / 2, 2.0, math.pi])
    @pytest.mark.parametrize("m", [1, 2, 3])
    def test_closed_loop_success_matches_map_accuracy(self, theta: float, m: int) -> None:
        fb = section(cfg(theta, m))
        assert fb.success == pytest.approx(1 - 0.5 * math.cos(theta / 2) ** (2 * m), abs=1e-10)

    @pytest.mark.parametrize("action", ["identity", "flip", "phase_flip"])
    def test_open_loop_unitary_cannot_beat_a_coin(self, action: str) -> None:
        fb = section(
            cfg(
                2.0,
                2,
                feedback={
                    "observer": "A",
                    "mode": "open",
                    "open_action": action,
                    "rules": {},
                    "goal": 0,
                },
            )
        )
        assert fb.success == pytest.approx(0.5, abs=1e-10)

    def test_reset_needs_no_information(self) -> None:
        fb = section(
            cfg(
                0.0,
                1,
                feedback={
                    "observer": "A",
                    "mode": "open",
                    "open_action": "reset_zero",
                    "rules": {},
                    "goal": 0,
                },
            )
        )
        assert fb.success == pytest.approx(1.0, abs=1e-12)
        assert fb.coherence_after == pytest.approx(0.0, abs=1e-12)

    def test_readout_noise_lowers_closed_loop_success(self) -> None:
        # m = 1, θ = π: the record is the pointer value flipped with probability ε
        for eps in (0.0, 0.1, 0.3):
            assert section(cfg(math.pi, 1, readout=eps)).success == pytest.approx(
                1 - eps, abs=1e-10
            )


@pytest.mark.unit
class TestReviewHardening:
    @pytest.mark.parametrize("pure", [True, False])
    def test_pure_and_mixed_routes_give_the_same_branches(self, pure: bool) -> None:
        noise = (
            {}
            if pure
            else {"noise": {"channels": [{"kind": "dephasing", "p": 0.0, "qubits": ["E0"]}]}}
        )
        fb = section(cfg(2.0, 3, readout=0.07, angle=0.4, **noise))
        reference = section(cfg(2.0, 3, readout=0.07, angle=0.4))
        assert np.allclose(fb.rho_after_real, reference.rho_after_real, atol=1e-12)
        assert [b.record for b in fb.branches] == [b.record for b in reference.branches]

    def test_large_fragments_cap_the_log_but_keep_the_physics_exact(self) -> None:
        from qreality.observers.feedback import MAX_LOGGED_BRANCHES

        fb = section(cfg(2.0, 9, readout=0.1))
        assert len(fb.branches) == MAX_LOGGED_BRANCHES < 2**9
        logged = sum(b.probability for b in fb.branches)
        assert logged + fb.omitted_probability == pytest.approx(1.0, abs=1e-12)
        assert fb.omitted_branches == 2**9 - MAX_LOGGED_BRANCHES
        kept = min(b.probability for b in fb.branches)  # the most probable are kept
        assert fb.omitted_probability <= fb.omitted_branches * kept + 1e-15
        assert fb.success == pytest.approx(section(cfg(2.0, 9, readout=0.1)).success)

    def test_configs_without_feedback_keep_their_earlier_hash(self) -> None:
        from qreality.config import config_hash

        config = cfg().model_copy(update={"feedback": None})
        data = config.model_dump(mode="json")
        assert "feedback" in data
        import hashlib

        data.pop("feedback")
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        assert config_hash(config) == hashlib.sha256(canonical.encode("ascii")).hexdigest()
