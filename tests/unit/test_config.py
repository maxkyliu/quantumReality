"""Tests for the experiment configuration schema and its I/O."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from qreality.config import (
    ExperimentConfig,
    check_ui_limits,
    config_hash,
    dump_config,
    load_config,
    parse_angle,
)
from qreality.config.schema import QubitRef

LIBRARY = Path(__file__).parents[2] / "src" / "qreality" / "experiments" / "library"


def minimal(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": "t",
        "seed": 1,
        "system": {"n_qubits": 1},
        "environment": {"n_qubits": 4},
        "interaction": {"uniform_theta": "pi"},
        "observers": [{"name": "A", "fragment": ["E0", "E1"]}],
    }
    return {**base, **overrides}


@pytest.mark.unit
class TestParseAngle:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("pi", math.pi),
            ("pi/2", math.pi / 2),
            ("3pi/4", 3 * math.pi / 4),
            ("0.5*pi", 0.5 * math.pi),
            ("2 * pi / 3", 2 * math.pi / 3),
            ("0.25", 0.25),
            (1.5, 1.5),
            (0, 0.0),
        ],
    )
    def test_accepts_numbers_and_pi_expressions(self, text: str | float, expected: float) -> None:
        assert parse_angle(text) == pytest.approx(expected)

    @pytest.mark.parametrize("text", ["__import__('os')", "pi pi", "tau", "", "pi/0"])
    def test_rejects_anything_else(self, text: str) -> None:
        with pytest.raises(ValueError, match="angle"):
            parse_angle(text)


@pytest.mark.unit
class TestQubitRef:
    def test_parses_register_and_index(self) -> None:
        ref = QubitRef.parse("E12")
        assert (ref.register, ref.index) == ("E", 12)
        assert str(ref) == "E12"

    @pytest.mark.parametrize("text", ["X0", "E", "e1", "E-1", "S1.5"])
    def test_rejects_malformed(self, text: str) -> None:
        with pytest.raises(ValueError, match="qubit"):
            QubitRef.parse(text)


@pytest.mark.unit
class TestExperimentConfig:
    def test_minimal_config_gets_documented_defaults(self) -> None:
        cfg = ExperimentConfig.model_validate(minimal())
        assert cfg.analysis.delta == 0.1
        assert cfg.system.initial_state == "plus"
        assert cfg.environment.initial_state == "zero"
        assert cfg.interaction.uniform_theta == pytest.approx(math.pi)
        assert cfg.prior_for(cfg.observers[0]) == (0.5, 0.5)
        assert cfg.n_total_qubits == 5

    def test_is_immutable(self) -> None:
        cfg = ExperimentConfig.model_validate(minimal())
        with pytest.raises(ValidationError):
            cfg.seed = 2  # type: ignore[misc]

    @pytest.mark.parametrize("delta", [0.01, 0.05, 0.1, 0.2])
    def test_accepts_allowed_deltas(self, delta: float) -> None:
        cfg = ExperimentConfig.model_validate(minimal(analysis={"delta": delta}))
        assert cfg.analysis.delta == delta

    def test_rejects_other_deltas(self) -> None:
        with pytest.raises(ValidationError, match="delta"):
            ExperimentConfig.model_validate(minimal(analysis={"delta": 0.3}))

    def test_rejects_qubit_outside_environment(self) -> None:
        with pytest.raises(ValidationError, match="E4"):
            ExperimentConfig.model_validate(minimal(observers=[{"name": "A", "fragment": ["E4"]}]))

    def test_rejects_system_qubit_in_observer_fragment(self) -> None:
        with pytest.raises(ValidationError, match="environment"):
            ExperimentConfig.model_validate(minimal(observers=[{"name": "A", "fragment": ["S0"]}]))

    def test_rejects_overlapping_observer_fragments(self) -> None:
        observers = [
            {"name": "A", "fragment": ["E0", "E1"]},
            {"name": "B", "fragment": ["E1", "E2"]},
        ]
        with pytest.raises(ValidationError, match="overlap"):
            ExperimentConfig.model_validate(minimal(observers=observers))

    def test_rejects_duplicate_observer_names(self) -> None:
        observers = [{"name": "A", "fragment": ["E0"]}, {"name": "A", "fragment": ["E1"]}]
        with pytest.raises(ValidationError, match="unique"):
            ExperimentConfig.model_validate(minimal(observers=observers))

    def test_rejects_prior_with_wrong_length_for_system_size(self) -> None:
        cfg = minimal(
            system={"n_qubits": 2},
            observers=[{"name": "A", "fragment": ["E0"], "prior": [0.5, 0.5]}],
        )
        with pytest.raises(ValidationError, match="prior"):
            ExperimentConfig.model_validate(cfg)

    def test_rejects_prior_that_does_not_sum_to_one(self) -> None:
        cfg = minimal(observers=[{"name": "A", "fragment": ["E0"], "prior": [0.5, 0.6]}])
        with pytest.raises(ValidationError, match="sum"):
            ExperimentConfig.model_validate(cfg)

    def test_multi_qubit_system_gets_uniform_prior_by_default(self) -> None:
        cfg = ExperimentConfig.model_validate(
            minimal(
                system={"n_qubits": 2},
                interaction={},
                observers=[{"name": "A", "fragment": ["E0"]}],
            )
        )
        assert cfg.prior_for(cfg.observers[0]) == pytest.approx((0.25,) * 4)

    def test_rejects_coupling_to_missing_qubit(self) -> None:
        interaction = {"couplings": [{"control": "S0", "target": "E9", "theta": 1.0}]}
        with pytest.raises(ValidationError, match="E9"):
            ExperimentConfig.model_validate(minimal(interaction=interaction))

    def test_rejects_coupling_qubit_to_itself(self) -> None:
        interaction = {"couplings": [{"control": "E1", "target": "E1", "theta": 1.0}]}
        with pytest.raises(ValidationError, match="itself"):
            ExperimentConfig.model_validate(minimal(interaction=interaction))

    def test_uniform_theta_requires_single_system_qubit_control(self) -> None:
        with pytest.raises(ValidationError, match="uniform_theta"):
            ExperimentConfig.model_validate(minimal(system={"n_qubits": 2}))

    def test_rejects_theta_out_of_range(self) -> None:
        with pytest.raises(ValidationError, match="theta"):
            ExperimentConfig.model_validate(minimal(interaction={"uniform_theta": 4.0}))

    def test_rejects_register_above_hard_memory_cap(self) -> None:
        with pytest.raises(ValidationError, match="qubits"):
            ExperimentConfig.model_validate(minimal(environment={"n_qubits": 30}))

    def test_rejects_noise_on_missing_qubit(self) -> None:
        noise = {"channels": [{"kind": "dephasing", "p": 0.1, "qubits": ["E7"]}]}
        with pytest.raises(ValidationError, match="E7"):
            ExperimentConfig.model_validate(minimal(noise=noise))

    def test_resolved_couplings_expand_uniform_theta_then_explicit(self) -> None:
        cfg = ExperimentConfig.model_validate(
            minimal(
                interaction={
                    "uniform_theta": "pi/2",
                    "couplings": [{"control": "E0", "target": "E1", "theta": "pi"}],
                }
            )
        )
        resolved = cfg.resolved_couplings()
        assert [(str(c.control), str(c.target)) for c in resolved] == [
            ("S0", "E0"),
            ("S0", "E1"),
            ("S0", "E2"),
            ("S0", "E3"),
            ("E0", "E1"),
        ]
        assert resolved[0].theta == pytest.approx(math.pi / 2)

    def test_global_index_puts_system_first(self) -> None:
        cfg = ExperimentConfig.model_validate(minimal(system={"n_qubits": 2}, interaction={}))
        assert cfg.global_index(QubitRef.parse("S1")) == 1
        assert cfg.global_index(QubitRef.parse("E0")) == 2


@pytest.mark.unit
class TestUiLimits:
    def test_mvp_scenarios_are_within_ui_limits(self) -> None:
        for path in sorted(LIBRARY.glob("*.yaml")):
            assert check_ui_limits(load_config(path)) == []

    def test_reports_two_system_qubits_and_too_many_observers(self) -> None:
        observers = [{"name": n, "fragment": [f"E{i}"]} for i, n in enumerate("ABCD")]
        cfg = ExperimentConfig.model_validate(
            minimal(system={"n_qubits": 2}, interaction={}, observers=observers)
        )
        problems = check_ui_limits(cfg)
        assert any("system" in p for p in problems)
        assert any("observers" in p for p in problems)


@pytest.mark.unit
class TestIo:
    @pytest.mark.parametrize("suffix", [".yaml", ".json"])
    def test_round_trip_preserves_config_and_hash(self, tmp_path: Path, suffix: str) -> None:
        cfg = load_config(LIBRARY / "mvp_3_partial_noisy.yaml")
        out = tmp_path / f"cfg{suffix}"
        dump_config(cfg, out)
        again = load_config(out)
        assert again == cfg
        assert config_hash(again) == config_hash(cfg)

    def test_hash_changes_when_any_field_changes(self) -> None:
        cfg = ExperimentConfig.model_validate(minimal())
        other = cfg.model_copy(update={"seed": 2})
        assert config_hash(cfg) != config_hash(other)
        assert len(config_hash(cfg)) == 64

    def test_all_library_scenarios_load(self) -> None:
        names = {load_config(p).name for p in LIBRARY.glob("*.yaml")}
        assert names >= {"mvp_1_no_interaction", "mvp_2_ideal_records", "mvp_3_partial_noisy"}

    def test_rejects_unknown_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "cfg.toml"
        path.write_text("x = 1")
        with pytest.raises(ValueError, match="extension"):
            load_config(path)

    def test_rejects_non_mapping_document(self, tmp_path: Path) -> None:
        path = tmp_path / "cfg.yaml"
        path.write_text("- 1\n- 2\n")
        with pytest.raises(ValueError, match="mapping"):
            load_config(path)


@pytest.mark.unit
class TestReviewHardening:
    """Regression tests for gaps found in the sprint 1 code review."""

    @pytest.mark.parametrize("bad", [None, [1], {"a": 1}, 10**400, math.inf, math.nan, True])
    def test_bad_angle_types_raise_validation_error(self, bad: object) -> None:
        interaction = {"couplings": [{"control": "S0", "target": "E0", "theta": bad}]}
        with pytest.raises(ValidationError):
            ExperimentConfig.model_validate(minimal(interaction=interaction))

    def test_negative_zero_angle_hashes_like_zero(self) -> None:
        a = ExperimentConfig.model_validate(minimal(interaction={"uniform_theta": "0"}))
        b = ExperimentConfig.model_validate(minimal(interaction={"uniform_theta": "-0"}))
        assert config_hash(a) == config_hash(b)

    @pytest.mark.parametrize("text", ["S0\n", "E٣", "S007", "E01"])
    def test_qubit_ref_must_be_canonical(self, text: str) -> None:
        with pytest.raises(ValueError, match="qubit"):
            QubitRef.parse(text)

    @pytest.mark.parametrize(("register", "index"), [("X", 0), ("S", -1)])
    def test_qubit_ref_constructor_validates(self, register: str, index: int) -> None:
        with pytest.raises(ValueError, match="qubit"):
            QubitRef(register, index)  # type: ignore[arg-type]

    def test_rejects_duplicate_noise_channel_qubits(self) -> None:
        noise = {"channels": [{"kind": "dephasing", "p": 0.1, "qubits": ["E0", "E0"]}]}
        with pytest.raises(ValidationError, match="twice"):
            ExperimentConfig.model_validate(minimal(noise=noise))

    @pytest.mark.parametrize(
        "overrides",
        [{"seed": True}, {"system": {"n_qubits": True}}, {"n_trials": "5"}],
    )
    def test_integer_fields_are_strict(self, overrides: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            ExperimentConfig.model_validate(minimal(**overrides))


@pytest.mark.unit
class TestPerQubitInitialStates:
    def test_accepts_one_label_per_environment_qubit(self) -> None:
        cfg = ExperimentConfig.model_validate(
            minimal(
                environment={"n_qubits": 2, "initial_state": ["plus", "zero"]},
                observers=[{"name": "A", "fragment": ["E0"]}],
            )
        )
        assert cfg.environment_labels() == ("plus", "zero")

    def test_single_label_expands_to_every_qubit(self) -> None:
        cfg = ExperimentConfig.model_validate(minimal())
        assert cfg.environment_labels() == ("zero",) * 4

    def test_rejects_label_list_of_wrong_length(self) -> None:
        with pytest.raises(ValidationError, match="initial_state"):
            ExperimentConfig.model_validate(
                minimal(environment={"n_qubits": 4, "initial_state": ["plus", "zero"]})
            )
