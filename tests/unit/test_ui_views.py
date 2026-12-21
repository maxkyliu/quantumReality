"""Chart builders and the reproducibility report read only from RunResult."""

from __future__ import annotations

import pytest

from qreality.experiments import ConsensusParams, run_consensus, run_experiment
from qreality.export import write_run_bundle
from qreality.ui import charts
from qreality.ui.report import report_html, report_markdown
from qreality.ui.scenarios import load_scenario


@pytest.fixture(scope="module")
def ideal():  # type: ignore[no-untyped-def]
    return run_experiment(load_scenario("mvp_2_ideal_records"))


@pytest.fixture(scope="module")
def noisy():  # type: ignore[no-untyped-def]
    return run_experiment(load_scenario("mvp_3_partial_noisy"))


@pytest.mark.unit
class TestCharts:
    def test_physical_panels(self, ideal) -> None:  # type: ignore[no-untyped-def]
        fig = charts.physical_steps(ideal)
        names = {trace.name for trace in fig.data}
        assert names == {"|ρ₀₁|", "Purity", "H(S)"}
        assert list(fig.data[0].x) == list(range(7))

    def test_density_heatmap_shows_the_chosen_step(self, ideal) -> None:  # type: ignore[no-untyped-def]
        start = charts.density_heatmap(ideal, step=0)
        end = charts.density_heatmap(ideal, step=6)
        assert start.data[0].z[0][1] == pytest.approx(0.5)
        assert end.data[0].z[0][1] == pytest.approx(0.0, abs=1e-12)

    def test_bloch_components(self, ideal) -> None:  # type: ignore[no-untyped-def]
        fig = charts.bloch_components(ideal)
        assert fig is not None
        x = next(t for t in fig.data if t.name == "x")
        assert x.y[0] == pytest.approx(1.0)
        assert x.y[-1] == pytest.approx(0.0, abs=1e-12)

    def test_records_profile_with_bracket_and_threshold(self, noisy) -> None:  # type: ignore[no-untyped-def]
        fig = charts.records_profile(noisy)
        assert fig is not None
        names = [t.name for t in fig.data]
        assert "I_acc lower bound" in names
        assert "I(S:F)" in names
        assert any("threshold" in (s.name or "") for s in fig.data)

    def test_observer_charts(self, noisy) -> None:  # type: ignore[no-untyped-def]
        assert charts.observer_knowledge(noisy) is not None
        fig = charts.posterior_spread(noisy)
        assert fig is not None
        assert {t.name for t in fig.data} == {"A", "B", "C"}
        assert charts.timeline(noisy) is not None

    def test_missing_sections_give_no_chart(self) -> None:
        bare = run_experiment(load_scenario("mvp_2_ideal_records"), analyse_observers=False)
        assert charts.observer_knowledge(bare) is None
        assert charts.posterior_spread(bare) is None
        assert charts.timeline(bare) is None

    def test_consensus_charts(self) -> None:
        result = run_consensus(ConsensusParams())
        fig = charts.consensus_stages(result)
        assert len(fig.data) == 3
        points = [(1.5, 0.0), (3.0, 0.4), (6.0, 1.0), (None, 0.0)]
        scatter = charts.consensus_vs_redundancy(points, n_observers=3)
        assert list(scatter.data[0].x) == [1.5, 3.0, 6.0]


@pytest.mark.unit
class TestReport:
    def test_markdown_report_has_provenance_and_headline_numbers(self, ideal) -> None:  # type: ignore[no-untyped-def]
        text = report_markdown(ideal)
        assert ideal.provenance.config_hash in text
        assert f"seed: {ideal.config.seed}" in text
        assert "R_0.1 = 6" in text
        assert "C* = 1" in text
        assert "Physical model" in text
        assert "Observer inference" in text

    def test_html_report_escapes_text(self, ideal) -> None:  # type: ignore[no-untyped-def]
        html = report_html(ideal)
        assert html.startswith("<!DOCTYPE html>")
        assert "<table>" in html
        assert "<script" not in html

    def test_bundle_writes_data_and_reports(self, noisy, tmp_path) -> None:  # type: ignore[no-untyped-def]
        written = write_run_bundle(noisy, tmp_path, extra={"report.md": report_markdown(noisy)})
        names = {p.name for p in written}
        assert {
            "result.json",
            "steps.csv",
            "records.csv",
            "observers.csv",
            "trials.csv",
            "timeline.csv",
            "report.md",
        } <= names
        assert all(p.exists() for p in written)


@pytest.mark.unit
def test_report_has_a_feedback_section_only_when_feedback_ran(ideal) -> None:  # type: ignore[no-untyped-def]
    assert "## Feedback" not in report_markdown(ideal)
    text = report_markdown(run_experiment(load_scenario("exp6_feedback")))
    assert "## Feedback" in text
    assert "0.5 → 0.935" in text
    assert charts.feedback_pointer(ideal) is None
