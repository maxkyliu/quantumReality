"""End-to-end smoke tests of the Streamlit app with AppTest (Phase 4 exit criterion)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[2] / "src" / "qreality" / "ui" / "app.py"
PAGES = (
    "Builder",
    "Physical",
    "Records",
    "Observers",
    "Feedback",
    "Consensus",
    "Export",
    "Explain",
)
TIMEOUT = 120


def started() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    return at


def load_and_run(at: AppTest, scenario: str) -> AppTest:
    at.sidebar.selectbox(key="scenario").set_value(scenario)
    at.sidebar.button(key="load").click().run()
    at.sidebar.button(key="run").click().run()
    assert not at.exception
    return at


def page(at: AppTest, name: str) -> AppTest:
    at.sidebar.radio(key="page").set_value(name).run()
    assert not at.exception, f"{name}: {at.exception}"
    return at


def metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


@pytest.mark.e2e
@pytest.mark.parametrize(
    ("scenario", "redundancy", "consensus"),
    [
        ("mvp_1_no_interaction", "—", "0"),
        ("mvp_2_ideal_records", "6", "1"),
        ("mvp_3_partial_noisy", "3", None),
        ("mvp_4_consensus", "6", "1"),
    ],
)
def test_every_scenario_runs_on_every_page(
    scenario: str, redundancy: str, consensus: str | None
) -> None:
    at = load_and_run(started(), scenario)
    for name in PAGES:
        if name == "Consensus":
            continue  # has its own test; runs a sweep
        page(at, name)
    page(at, "Records")
    assert metric(at, "R_0.1") == redundancy
    page(at, "Observers")
    if consensus is not None:
        assert metric(at, "C* (informed consensus)") == consensus
    badges = " ".join(b.proto.body for b in at.markdown if hasattr(b, "proto"))
    assert "Observer inference" in badges


@pytest.mark.e2e
def test_success_statement_changing_knobs_updates_results() -> None:
    """§15: change θ, N, observer access and noise, rerun, see the results move."""
    at = load_and_run(started(), "mvp_2_ideal_records")
    page(at, "Physical")
    before = metric(at, "|ρ₀₁| (final)")
    page(at, "Builder")
    at.number_input(key="theta_over_pi").set_value(0.25)
    at.number_input(key="n_env").set_value(8)
    at.selectbox(key="noise_kind").set_value("dephasing")
    at.number_input(key="noise_p").set_value(0.2)
    at.number_input(key="obs_A_size").set_value(1)
    at.button(key="apply").click().run()
    assert not at.exception
    at.sidebar.button(key="run").click().run()
    page(at, "Physical")
    assert metric(at, "|ρ₀₁| (final)") != before
    page(at, "Records")
    assert metric(at, "R_0.1") == "—"
    page(at, "Observers")
    assert metric(at, "C* (informed consensus)") != "1"


@pytest.mark.e2e
def test_yaml_import_in_the_builder() -> None:
    at = started()
    page(at, "Builder")
    yaml_text = (APP.parents[1] / "experiments" / "library" / "mvp_4_consensus.yaml").read_text()
    at.text_area(key="yaml").set_value(yaml_text)
    at.button(key="import_yaml").click().run()
    assert not at.exception
    assert at.session_state["config"].name == "mvp_4_consensus"


@pytest.mark.e2e
def test_consensus_page_shows_stage_table_and_redundancy_link() -> None:
    at = page(started(), "Consensus")
    at.button(key="run_consensus").click().run()
    assert not at.exception
    table = at.dataframe[0].value
    assert list(table["Reading"]) == [
        "Consensus in ignorance",
        "Private knowledge",
        "Partial consensus",
        "Informed consensus",
    ]
    assert len(at.get("plotly_chart")) >= 2


@pytest.mark.e2e
def test_export_writes_files(tmp_path: Path) -> None:
    at = load_and_run(started(), "mvp_3_partial_noisy")
    page(at, "Export")
    at.text_input(key="export_folder").set_value(str(tmp_path / "out"))
    at.button(key="write_files").click().run()
    assert not at.exception
    for name in ("result.json", "report.md", "report.html", "trials.csv"):
        assert (tmp_path / "out" / name).exists()


@pytest.mark.e2e
def test_run_applies_pending_form_edits() -> None:
    at = load_and_run(started(), "mvp_2_ideal_records")
    page(at, "Builder")
    at.number_input(key="theta_over_pi").set_value(0.5).run()
    assert any("not applied" in w.value for w in at.sidebar.warning)
    at.sidebar.button(key="run").click().run()
    assert not at.exception
    assert at.session_state["result"].config.interaction.uniform_theta == pytest.approx(1.5707963)


@pytest.mark.e2e
def test_bad_yaml_shows_an_error_not_a_traceback() -> None:
    at = page(started(), "Builder")
    at.text_area(key="yaml").set_value("name: x\nseed: -1\n")
    at.button(key="import_yaml").click().run()
    assert not at.exception
    assert any("Not imported" in e.value for e in at.error)


@pytest.mark.e2e
def test_export_refuses_a_non_empty_folder_without_overwrite(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("mine")
    at = load_and_run(started(), "mvp_2_ideal_records")
    page(at, "Export")
    at.text_input(key="export_folder").set_value(str(tmp_path))
    at.button(key="write_files").click().run()
    assert any("not empty" in e.value for e in at.error)
    assert not (tmp_path / "result.json").exists()
    at.checkbox(key="export_overwrite").check()
    at.button(key="write_files").click().run()
    assert (tmp_path / "result.json").exists()
    assert (tmp_path / "keep.txt").read_text() == "mine"


@pytest.mark.e2e
def test_consensus_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import qreality.ui.view_observers as views

    def broken() -> None:
        raise ValueError("boom")

    monkeypatch.setattr(views, "_compute", broken)
    at = page(started(), "Consensus")
    at.button(key="run_consensus").click().run()
    assert not at.exception
    assert any("boom" in e.value for e in at.error)


@pytest.mark.e2e
def test_untouched_angles_keep_full_precision() -> None:
    import math

    import yaml

    at = page(started(), "Builder")
    data = yaml.safe_load(at.session_state["yaml"])
    data["observers"][0]["basis_angle"] = math.pi / 3
    at.text_area(key="yaml").set_value(yaml.safe_dump(data))
    at.button(key="import_yaml").click().run()
    assert at.session_state["form_editable"]
    at.number_input(key="n_trials").set_value(500)  # edit something else
    at.button(key="apply").click().run()
    assert not at.exception
    config = at.session_state["config"]
    assert config.observers[0].basis_angle == math.pi / 3
    assert config.n_trials == 500


@pytest.mark.e2e
def test_feedback_page_shows_success_and_separate_logs() -> None:
    at = load_and_run(started(), "exp6_feedback")
    page(at, "Feedback")
    assert metric(at, "P(x = 0) after") == "0.935"
    assert metric(at, "P(x = 0) before") == "0.5"
    columns = set(at.dataframe[0].value.columns)
    assert {"Belief P(x=0)", "Decision", "Action", "Channel", "ρ_S before", "ρ_S after"} <= columns


@pytest.mark.e2e
def test_feedback_page_without_feedback_explains_how_to_add_it() -> None:
    at = load_and_run(started(), "mvp_2_ideal_records")
    page(at, "Feedback")
    assert any("no feedback" in i.value for i in at.info)
