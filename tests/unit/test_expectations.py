"""Expected-result checks for the experiment library (``qreality verify``)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from qreality.cli import main
from qreality.experiments.expectations import (
    DEFAULT_EXPECTATIONS,
    LIBRARY_DIR,
    Check,
    load_expectations,
    lookup,
    verify_library,
)


@pytest.mark.unit
class TestLookup:
    def test_walks_keys_and_negative_indices(self) -> None:
        data = {"steps": [{"x": 1}, {"x": 2}], "name": "n"}
        assert lookup(data, "steps.-1.x") == 2
        assert lookup(data, "steps.0.x") == 1

    def test_unknown_path_raises_with_the_path(self) -> None:
        with pytest.raises(ValueError, match=r"steps\.5\.x"):
            lookup({"steps": [{"x": 1}]}, "steps.5.x")


@pytest.mark.unit
class TestCheck:
    def test_number_within_tolerance_passes(self) -> None:
        check = Check(value="a", expect=0.5, tol=1e-3, source="oracle")
        assert check.passes(0.5004)
        assert not check.passes(0.502)

    def test_null_expects_null(self) -> None:
        check = Check(value="a", expect=None, source="oracle")
        assert check.passes(None)
        assert not check.passes(0.0)

    def test_numpy_numbers_count_as_numbers(self) -> None:
        import numpy as np

        assert Check(value="a", expect=2.0, source="oracle").passes(np.int64(2))

    def test_number_never_matches_null_or_text(self) -> None:
        check = Check(value="a", expect=1.0, source="oracle")
        assert not check.passes(None)
        assert not check.passes("1.0")

    def test_text_must_match_exactly(self) -> None:
        check = Check(value="a", expect="Informed consensus", source="regression")
        assert check.passes("Informed consensus")
        assert not check.passes("informed consensus")

    def test_source_is_oracle_or_regression(self) -> None:
        with pytest.raises(ValidationError):
            Check.model_validate({"value": "a", "expect": 1.0, "source": "guess"})


@pytest.mark.unit
class TestLibraryFile:
    def test_every_library_experiment_has_checks(self) -> None:
        listed = {entry.file for entry in load_expectations(DEFAULT_EXPECTATIONS).entries}
        on_disk = {str(p.relative_to(LIBRARY_DIR)) for p in LIBRARY_DIR.rglob("*.yaml")}
        assert listed == on_disk

    def test_every_entry_has_an_oracle_or_says_why_not(self) -> None:
        for entry in load_expectations(DEFAULT_EXPECTATIONS).entries:
            assert entry.checks, entry.file
            for check in entry.checks:
                assert check.note, f"{entry.file}: {check.value} needs a note"

    def test_unknown_file_is_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "expected.yaml"
        bad.write_text(
            "entries:\n  - file: nope.yaml\n    kind: run\n    checks:\n"
            "      - {value: records.headline_redundancy, expect: 1, source: oracle, note: x}\n"
        )
        with pytest.raises(ValueError, match=r"nope\.yaml"):
            verify_library(bad)


@pytest.mark.analytic
class TestLibraryReproduces:
    def test_every_expected_result_holds(self) -> None:
        outcomes = verify_library()
        failed = [o for o in outcomes if not o.passed]
        assert not failed, "\n".join(o.describe() for o in failed)
        assert len(outcomes) >= 40
        assert {o.source for o in outcomes} == {"oracle", "regression"}

    def test_only_filters_by_file_stem(self) -> None:
        outcomes = verify_library(only="exp6_feedback")
        assert {o.file for o in outcomes} == {"exp6_feedback.yaml"}


@pytest.mark.unit
class TestVerifyCommand:
    def test_passes_and_prints_a_summary(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["verify", "--only", "mvp_1_no_interaction"]) == 0
        out = capsys.readouterr().out
        assert "mvp_1_no_interaction.yaml" in out
        assert "passed" in out

    def test_failing_check_exits_1_and_names_it(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad = tmp_path / "expected.yaml"
        bad.write_text(
            "entries:\n  - file: mvp_2_ideal_records.yaml\n    kind: run\n    checks:\n"
            "      - {value: records.headline_redundancy, expect: 5, source: oracle, note: x}\n"
        )
        assert main(["verify", "--expectations", str(bad)]) == 1
        out = capsys.readouterr().out
        assert "FAIL" in out
        assert "records.headline_redundancy" in out

    def test_only_with_no_match_is_a_user_error(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["verify", "--only", "exp99"]) == 2
        assert "exp99" in capsys.readouterr().err


@pytest.mark.unit
class TestReproducibility:
    """Success criterion (e): a fixed seed and config give bitwise-identical results."""

    def test_every_library_run_repeats_exactly(self) -> None:
        from qreality.config import load_config
        from qreality.experiments import run_experiment

        for entry in load_expectations().entries:
            if entry.kind == "run":
                config = load_config(LIBRARY_DIR / entry.file)
                assert run_experiment(config).to_dict() == run_experiment(config).to_dict()

    def test_separate_processes_write_identical_results(self, tmp_path: Path) -> None:
        import subprocess
        import sys

        config = LIBRARY_DIR / "mvp_3_partial_noisy.yaml"  # noisy, with seeded trials
        outputs = []
        for name in ("a", "b"):
            out = tmp_path / name
            subprocess.run(
                [sys.executable, "-m", "qreality.cli", "run", str(config), "--out", str(out)],
                check=True,
                capture_output=True,
            )
            outputs.append((out / "result.json").read_bytes())
        assert outputs[0] == outputs[1]
