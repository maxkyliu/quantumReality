"""Tests for the command-line interface and the decoherence plots."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from qreality.cli import main
from qreality.experiments import load_sweep, run_sweep
from qreality.viz import plot_information_profiles, plot_sweep, series_label

LIBRARY = Path(__file__).parents[2] / "src" / "qreality" / "experiments" / "library"

SMALL_SWEEP = """
kind: sweep
name: small
base:
  name: small
  seed: 1
  environment: {n_qubits: 1}
  interaction: {uniform_theta: 0.0}
grid:
  environment.n_qubits: [1, 2]
  interaction.uniform_theta: [0, pi/2, pi]
"""


@pytest.fixture
def small_sweep(tmp_path: Path) -> Path:
    path = tmp_path / "small.yaml"
    path.write_text(SMALL_SWEEP)
    return path


@pytest.mark.unit
class TestCli:
    def test_run_writes_json_and_csv(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = main(["run", str(LIBRARY / "mvp_2_ideal_records.yaml"), "--out", str(tmp_path)])
        assert code == 0
        data = json.loads((tmp_path / "result.json").read_text())
        assert data["physical"]["steps"][-1]["system"]["entropy"] == pytest.approx(1.0)
        assert (tmp_path / "steps.csv").exists()
        assert (tmp_path / "records.csv").exists()
        assert data["records"]["headline_redundancy"] == pytest.approx(6.0)
        assert "mvp_2_ideal_records" in capsys.readouterr().out

    def test_sweep_writes_table_and_plots(self, tmp_path: Path, small_sweep: Path) -> None:
        out = tmp_path / "out"
        assert main(["sweep", str(small_sweep), "--out", str(out), "--plot"]) == 0
        assert (out / "sweep.csv").read_text().count("\n") == 7
        assert json.loads((out / "sweep.json").read_text())["spec"]["name"] == "small"
        assert (out / "sweep.png").stat().st_size > 0
        assert (out / "sweep.svg").stat().st_size > 0

    def test_invalid_config_reports_error_and_exit_code_2(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text("name: x\nseed: 1\nenvironment: {n_qubits: 2}\nanalysis: {delta: 0.3}\n")
        assert main(["run", str(bad), "--out", str(tmp_path)]) == 2
        assert "delta" in capsys.readouterr().err

    def test_missing_file_reports_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["run", str(tmp_path / "nope.yaml")]) == 2
        assert "nope.yaml" in capsys.readouterr().err

    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
        assert "qreality" in capsys.readouterr().out


@pytest.mark.unit
class TestPlotSweep:
    def test_writes_png_and_svg(self, tmp_path: Path, small_sweep: Path) -> None:
        rows = run_sweep(load_sweep(small_sweep)).rows
        paths = plot_sweep(rows, tmp_path / "fig")
        assert sorted(p.suffix for p in paths) == [".png", ".svg"]
        assert all(p.stat().st_size > 0 for p in paths)

    def test_rejects_rows_without_required_columns(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="column"):
            plot_sweep([{"purity": 1.0}], tmp_path / "fig")

    def test_rejects_empty_rows(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no rows"):
            plot_sweep([], tmp_path / "fig")


@pytest.mark.unit
class TestReviewHardening:
    def test_yaml_syntax_error_is_reported_not_raised(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text("name: [unclosed\n")
        assert main(["run", str(bad), "--out", str(tmp_path / "o")]) == 2
        assert "error" in capsys.readouterr().err

    def test_failed_plot_leaves_no_partial_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        spec_path = tmp_path / "s.yaml"
        spec_path.write_text(SMALL_SWEEP.replace("environment.n_qubits: [1, 2]\n  ", ""))
        out = tmp_path / "out"
        assert main(["sweep", str(spec_path), "--out", str(out), "--plot"]) == 2
        assert not out.exists() or not any(out.iterdir())
        assert "environment.n_qubits" in capsys.readouterr().err

    def test_missing_matplotlib_gives_install_hint(
        self,
        tmp_path: Path,
        small_sweep: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def fake_import(name: str, *args: object, **kwargs: object) -> object:
            if name.startswith("qreality.viz"):
                raise ImportError("No module named 'matplotlib'")
            return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert main(["sweep", str(small_sweep), "--out", str(tmp_path / "o"), "--plot"]) == 2
        assert "plot" in capsys.readouterr().err

    def test_plot_rejects_missing_metric_values(self, tmp_path: Path) -> None:
        rows = [
            {
                "interaction.uniform_theta": 0.0,
                "environment.n_qubits": 1,
                "pointer_coherence": None,
                "purity": 1.0,
                "entropy": 0.0,
            }
        ]
        with pytest.raises(ValueError, match="pointer_coherence"):
            plot_sweep(rows, tmp_path / "fig")
        assert not (tmp_path / "fig.png").exists()

    def test_plot_rejects_too_many_series_before_drawing(self, tmp_path: Path) -> None:
        rows = [
            {
                "interaction.uniform_theta": 0.0,
                "environment.n_qubits": n,
                "pointer_coherence": 0.5,
                "purity": 1.0,
                "entropy": 0.0,
            }
            for n in range(1, 8)
        ]
        with pytest.raises(ValueError, match="series"):
            plot_sweep(rows, tmp_path / "fig")


PROFILE_SWEEP = """
kind: sweep
name: profiles
plot: information_profile
base:
  name: profiles
  seed: 1
  environment: {n_qubits: 3}
  interaction: {uniform_theta: pi}
grid:
  interaction.uniform_theta: [pi/4, pi]
"""


@pytest.mark.unit
class TestInformationPlot:
    def test_cli_draws_information_profile_figure(self, tmp_path: Path) -> None:
        spec = tmp_path / "p.yaml"
        spec.write_text(PROFILE_SWEEP)
        out = tmp_path / "out"
        assert main(["sweep", str(spec), "--out", str(out), "--plot"]) == 0
        assert (out / "sweep.png").stat().st_size > 0
        data = json.loads((out / "sweep.json").read_text())
        assert len(data["profiles"]) == 2
        assert len(data["profiles"][0]["rows"]) == 3
        svg = (out / "sweep.svg").read_text()
        assert "0.25π" in svg
        assert "pi/4" not in svg

    def test_rejects_missing_profiles(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="profile"):
            plot_information_profiles([("a", None)], tmp_path / "f", delta=0.1)

    def test_rejects_empty_input(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no profiles"):
            plot_information_profiles([], tmp_path / "f", delta=0.1)

    def test_series_labels_format_angles_in_units_of_pi(self) -> None:
        assert series_label({"interaction.uniform_theta": math.pi / 4}) == "θ = 0.25π"
        assert series_label({"environment.n_qubits": 4}) == "n_qubits = 4"
        assert series_label({"interaction.uniform_theta": math.pi}) == "θ = π"


@pytest.mark.unit
class TestReviewHardeningViz:
    def test_labels_use_full_paths_when_leaf_names_collide(self) -> None:
        label = series_label({"system.initial_state": "plus", "environment.initial_state": "zero"})
        assert "system.initial_state" in label
        assert "environment.initial_state" in label

    def test_information_plot_rejects_varying_threshold_inputs(self) -> None:
        from pydantic import ValidationError

        from qreality.experiments import SweepSpec

        with pytest.raises(ValidationError, match="threshold"):
            SweepSpec.model_validate(
                {
                    "name": "s",
                    "plot": "information_profile",
                    "base": {"name": "b", "seed": 0, "environment": {"n_qubits": 2}},
                    "grid": {"analysis.delta": [0.1, 0.2]},
                }
            )

    def test_run_message_separates_undefined_from_not_redundant(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        zero = tmp_path / "z.yaml"
        zero.write_text(
            "name: z\nseed: 0\nsystem: {n_qubits: 1, initial_state: zero}\n"
            "environment: {n_qubits: 2}\ninteraction: {uniform_theta: pi}\n"
        )
        weak = tmp_path / "w.yaml"
        weak.write_text(
            "name: w\nseed: 0\nenvironment: {n_qubits: 2}\ninteraction: {uniform_theta: 0.1}\n"
        )
        main(["run", str(zero), "--out", str(tmp_path / "a")])
        out = capsys.readouterr().out
        assert "undefined" in out
        assert "not redundant" not in out
        main(["run", str(weak), "--out", str(tmp_path / "b")])
        out = capsys.readouterr().out
        assert "not redundant" in out
        assert "undefined" not in out


@pytest.mark.unit
class TestObserverOutputs:
    def test_run_writes_observer_tables_and_prints_consensus(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = tmp_path / "o"
        assert main(["run", str(LIBRARY / "mvp_4_consensus.yaml"), "--out", str(out)]) == 0
        printed = capsys.readouterr().out
        assert "C* = 1" in printed
        assert (out / "observers.csv").read_text().startswith("name,")
        trials = (out / "trials.csv").read_text().splitlines()
        assert trials[0].startswith("trial,true_value,observer")
        assert len(trials) == 1 + 1000 * 3

    def test_consensus_command_writes_stage_table_and_figure(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = tmp_path / "c"
        args = [
            "consensus",
            str(LIBRARY / "consensus" / "exp8_consensus.yaml"),
            "--out",
            str(out),
            "--plot",
        ]
        assert main(args) == 0
        for name in ("consensus.csv", "consensus.json", "consensus.md", "consensus.png"):
            assert (out / name).exists()
        table = (out / "consensus.md").read_text()
        assert "| Information distributed | Knows state | Knows state | Knows state |" in table
        assert "Informed consensus" in capsys.readouterr().out

    def test_consensus_sweep_plot(self, tmp_path: Path) -> None:
        out = tmp_path / "s"
        spec = LIBRARY / "sweeps" / "exp3_observer_access.yaml"
        assert main(["sweep", str(spec), "--out", str(out), "--plot"]) == 0
        svg = (out / "sweep.svg").read_text()
        assert "Mean posterior on the true value" in svg
        assert "Pairwise agreement" not in svg  # one observer: no agreement panel

    def test_consensus_stage_plot_rejects_empty_rows(self, tmp_path: Path) -> None:
        from qreality.viz import plot_consensus_stages

        with pytest.raises(ValueError, match="no stages"):
            plot_consensus_stages([], tmp_path / "x")


@pytest.mark.unit
def test_end_labels_are_spread_apart_in_input_order() -> None:
    from qreality.viz.consensus import LABEL_GAP, spread_labels

    placed = spread_labels([1.0, 1.0, 0.2])
    assert placed[2] == pytest.approx(0.2)
    assert abs(placed[0] - placed[1]) >= LABEL_GAP - 1e-12
    assert max(placed[:2]) == pytest.approx(1.0)


@pytest.mark.unit
class TestSprint5Outputs:
    def test_run_writes_timeline_filters_and_plot(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = tmp_path / "r"
        args = ["run", str(LIBRARY / "exp5_filtering.yaml"), "--out", str(out), "--plot"]
        assert main(args) == 0
        printed = capsys.readouterr().out
        assert "selection rate" in printed
        assert "excluded" in printed
        assert (out / "filters.csv").read_text().startswith("name,")
        assert (out / "timeline.csv").read_text().startswith("t,")
        assert (out / "timeline.png").exists()

    def test_experiments_3_to_5_reproduce_with_fixed_seeds(self, tmp_path: Path) -> None:
        for name in ("exp4_delayed_access.yaml", "exp5_filtering.yaml"):
            a, b = tmp_path / f"{name}-a", tmp_path / f"{name}-b"
            main(["run", str(LIBRARY / name), "--out", str(a)])
            main(["run", str(LIBRARY / name), "--out", str(b)])
            tables = sorted(p.name for p in a.glob("*.csv"))
            assert {"trials.csv", "timeline.csv"} <= set(tables)
            for table in tables:
                assert (a / table).read_text() == (b / table).read_text()
        spec = LIBRARY / "sweeps" / "exp3_observer_access.yaml"
        main(["sweep", str(spec), "--out", str(tmp_path / "s1")])
        main(["sweep", str(spec), "--out", str(tmp_path / "s2")])
        first = (tmp_path / "s1" / "sweep.csv").read_text()
        assert first == (tmp_path / "s2" / "sweep.csv").read_text()

    def test_plot_without_observers_is_rejected_clearly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bare = tmp_path / "bare.yaml"
        bare.write_text("name: b\nseed: 0\nenvironment: {n_qubits: 2}\n")
        assert main(["run", str(bare), "--out", str(tmp_path / "o"), "--plot"]) == 2
        assert "observers" in capsys.readouterr().err


@pytest.mark.unit
class TestFeedbackOutputs:
    def test_run_writes_feedback_log_and_prints_success(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = tmp_path / "fb"
        assert main(["run", str(LIBRARY / "exp6_feedback.yaml"), "--out", str(out)]) == 0
        text = capsys.readouterr().out
        assert "feedback (closed loop by A" in text
        assert "P(x = 0) 0.5 -> " in text
        rows = list(csv.DictReader((out / "feedback.csv").open()))
        assert {r["action"] for r in rows} == {"identity", "flip"}
        assert {"record", "probability", "trigger", "rho_before", "rho_after"} <= set(rows[0])

    def test_feedback_sweep_plot_has_one_line_per_mode(self, tmp_path: Path) -> None:
        out = tmp_path / "s"
        spec = LIBRARY / "sweeps" / "exp6_feedback_sweep.yaml"
        assert main(["sweep", str(spec), "--out", str(out), "--plot"]) == 0
        svg = (out / "sweep.svg").read_text()
        assert "Control success" in svg
        assert "mode = closed" in svg
        assert "Purity of S after feedback" in svg


@pytest.mark.unit
class TestRobustnessPlot:
    def test_cli_draws_one_row_per_noise_kind(self, tmp_path: Path) -> None:
        out = tmp_path / "exp7"
        spec = LIBRARY / "sweeps" / "exp7_noise_robustness.yaml"
        assert main(["sweep", str(spec), "--out", str(out), "--plot"]) == 0
        svg = (out / "sweep.svg").read_text()
        for title in ("dephasing", "depolarising", "amplitude damping", "informed consensus C*"):
            assert title in svg
        assert "readout_error = 0.1" in svg

    def test_not_redundant_points_are_drawn_at_zero_with_a_note(self, tmp_path: Path) -> None:
        from qreality.viz import plot_robustness

        rows = [
            {
                "kind": "depolarising",
                "p": p,
                "eps": 0.0,
                "redundancy": r,
                "knowledge": k,
                "informed_consensus": c,
            }
            for p, r, k, c in ((0.0, 6.0, 1.0, 1.0), (1.0, None, 0.5, 0.0))
        ]
        paths = plot_robustness(rows, tmp_path / "r", "kind", "p", "eps", n_env=6)
        assert "not redundant" in paths[1].read_text()

    def test_rejects_rows_without_observer_metrics(self, tmp_path: Path) -> None:
        from qreality.viz import plot_robustness

        rows = [
            {
                "kind": "dephasing",
                "p": 0.0,
                "redundancy": 1.0,
                "knowledge": None,
                "informed_consensus": None,
            }
        ]
        with pytest.raises(ValueError, match="observers"):
            plot_robustness(rows, tmp_path / "r", "kind", "p", None, n_env=1)

    def test_sweep_needs_two_varying_paths(self, tmp_path: Path) -> None:
        spec = tmp_path / "s.yaml"
        spec.write_text(
            "kind: sweep\nname: s\nplot: robustness\nbase:\n  name: s\n  seed: 1\n"
            "  environment: {n_qubits: 1}\n  interaction: {uniform_theta: pi}\n"
            "  observers: [{name: A, fragment: [E0]}]\n"
            "grid:\n  interaction.uniform_theta: [0, pi]\n"
        )
        assert main(["sweep", str(spec), "--out", str(tmp_path / "o"), "--plot"]) == 2

    def test_spec_rejects_four_varying_paths_before_running(self) -> None:
        from pydantic import ValidationError

        from qreality.experiments import SweepSpec

        grid = {
            "noise.channels.0.kind": ["dephasing", "depolarising"],
            "noise.channels.0.p": [0, 1],
            "observers.0.readout_error": [0, 0.1],
            "seed": [1, 2],
        }
        base = {
            "name": "b",
            "seed": 1,
            "environment": {"n_qubits": 1},
            "noise": {"channels": [{"kind": "dephasing", "p": 0, "qubits": ["E0"]}]},
            "observers": [{"name": "A", "fragment": ["E0"]}],
        }
        with pytest.raises(ValidationError, match="two or three varying"):
            SweepSpec.model_validate(
                {"name": "s", "plot": "robustness", "base": base, "grid": grid}
            )
