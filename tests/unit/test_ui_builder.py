"""The MVP builder form: the four knobs of the §15 success statement, round-tripped."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from qreality.config import config_hash
from qreality.ui.builder import (
    BuilderForm,
    ObserverForm,
    config_from_form,
    config_from_yaml,
    config_to_yaml,
    form_from_config,
)
from qreality.ui.scenarios import SCENARIOS, load_scenario


@pytest.mark.unit
class TestBuilder:
    def test_default_form_is_the_ideal_redundant_model(self) -> None:
        config = config_from_form(BuilderForm())
        assert config.interaction.uniform_theta == pytest.approx(math.pi)
        assert config.environment.n_qubits == 6
        assert [str(q) for q in config.observers[1].fragment] == ["E2", "E3"]
        assert config.idealisation == "ideal"

    def test_noise_targets_selected_environment_qubits(self) -> None:
        form = BuilderForm(noise_kind="dephasing", noise_p=0.2, noise_qubits=(4, 5))
        config = config_from_form(form)
        (channel,) = config.noise.channels
        assert channel.kind == "dephasing"
        assert [str(q) for q in channel.qubits] == ["E4", "E5"]
        assert config.idealisation == "noisy"

    def test_partial_coupling_is_labelled_partial(self) -> None:
        assert config_from_form(BuilderForm(theta=1.0)).idealisation == "partial"

    def test_observer_outside_the_environment_is_rejected(self) -> None:
        form = BuilderForm(n_env=3)
        with pytest.raises(ValueError, match="environment has 3"):
            config_from_form(form)

    def test_ui_limits_apply(self) -> None:
        with pytest.raises(ValueError, match="MVP UI allows 12"):
            config_from_form(BuilderForm(n_env=13, observers=()))

    def test_noise_beyond_the_density_cap_is_explained(self) -> None:
        form = BuilderForm(n_env=12, noise_kind="dephasing", noise_p=0.1, noise_qubits=(0,))
        with pytest.raises(ValueError, match="11 environment qubits"):
            config_from_form(form)

    def test_invalid_values_raise_validation_errors(self) -> None:
        bad = BuilderForm(observers=(ObserverForm("A", 0, 2, readout_error=0.7),))
        with pytest.raises(ValidationError):
            config_from_form(bad)

    @pytest.mark.parametrize(
        "key", ["mvp_1_no_interaction", "mvp_2_ideal_records", "mvp_3_partial_noisy"]
    )
    def test_simple_scenarios_round_trip_through_the_form(self, key: str) -> None:
        config = load_scenario(key)
        form = form_from_config(config)
        assert form is not None
        rebuilt = config_from_form(form)
        assert config_hash(rebuilt) == config_hash(config)

    def test_staged_couplings_are_not_form_editable(self) -> None:
        assert form_from_config(load_scenario("mvp_4_consensus")) is None

    def test_feedback_configs_are_yaml_only(self) -> None:
        assert form_from_config(load_scenario("exp6_feedback")) is None

    def test_yaml_round_trip(self) -> None:
        config = load_scenario("mvp_3_partial_noisy")
        assert config_from_yaml(config_to_yaml(config)) == config

    def test_yaml_errors_are_value_errors(self) -> None:
        with pytest.raises(ValueError, match="mapping"):
            config_from_yaml("- just\n- a list\n")

    def test_four_ready_made_scenarios(self) -> None:
        assert [s.key for s in SCENARIOS] == [
            "mvp_1_no_interaction",
            "mvp_2_ideal_records",
            "mvp_3_partial_noisy",
            "mvp_4_consensus",
            "exp6_feedback",
        ]
        for scenario in SCENARIOS:
            assert load_scenario(scenario.key).name == scenario.key


@pytest.mark.unit
def test_ui_command_binds_localhost_and_points_at_the_app() -> None:
    from qreality.cli import _ui_command

    command = _ui_command(8600)
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert command[4].endswith("ui/app.py")
    assert command[-4:] == ["--server.address", "127.0.0.1", "--server.port", "8600"]


def _variant(**changes: object) -> object:
    data = load_scenario("mvp_2_ideal_records").model_dump(mode="json")
    for path, value in changes.items():
        node = data
        *parts, last = path.split("__")
        for part in parts:
            node = node[int(part)] if part.isdigit() else node[part]
        node[int(last) if last.isdigit() else last] = value
    from qreality.config import ExperimentConfig

    return ExperimentConfig.model_validate(data)


@pytest.mark.unit
class TestFormNeverDropsSettings:
    @pytest.mark.parametrize(
        "changes",
        [
            {"observers__0__delivery_delay": 100},  # beyond the delay widget
            {"interaction__uniform_theta": 1.0},  # θ = 1 rad labelled "ideal": label mismatch
            {"observers__0__name": "X"},  # names other than A, B, C in order
            {"analysis__fragment_sample_cap": 50},
        ],
    )
    def test_configs_the_widgets_cannot_hold_are_yaml_only(self, changes: dict) -> None:
        assert form_from_config(_variant(**changes)) is None  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "changes",
        [
            {"observers__0__delivery_delay": 7},
            {"observers__1__basis_angle": math.pi / 2},
            {"interaction__uniform_theta": math.pi / 4, "idealisation": "partial"},
            {"observers__2__readout_error": 0.05},
        ],
    )
    def test_editable_configs_round_trip_exactly(self, changes: dict) -> None:
        config = _variant(**changes)
        form = form_from_config(config)  # type: ignore[arg-type]
        assert form is not None
        assert config_from_form(form) == config

    def test_markdown_table_cells_are_escaped(self) -> None:
        from qreality.ui.report import md_cell

        assert md_cell("a|b`c") == "a\\|b\\`c"
