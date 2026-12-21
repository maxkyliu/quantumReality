"""Experiment 5, filtering and post-selection with selection-rate reporting."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from qreality.config import ExperimentConfig
from qreality.observers import observer_section

TOL = 1e-10


def cfg(filters: list[dict[str, object]], **extra: object) -> ExperimentConfig:
    data: dict[str, object] = {
        "name": "filter",
        "seed": 8,
        "n_trials": 4000,
        "environment": {"n_qubits": 4},
        "interaction": {"uniform_theta": "pi"},
        "observers": [
            {"name": "A", "fragment": ["E0", "E1"], "readout_error": 0.1},
            {"name": "B", "fragment": ["E2", "E3"]},
        ],
        "filters": filters,
    }
    return ExperimentConfig.model_validate({**data, **extra})


def reports(filters: list[dict[str, object]]):  # type: ignore[no-untyped-def]
    section = observer_section(cfg(filters))
    assert section is not None
    return section


@pytest.mark.analytic
class TestFilterReports:
    def test_record_filter_reports_rate_counts_and_conditional_distribution(self) -> None:
        section = reports([{"name": "A saw 11", "observer": "A", "kind": "record", "value": "11"}])
        (report,) = section.filters
        assert report.selection_rate == pytest.approx(0.5 * 0.01 + 0.5 * 0.81, abs=TOL)
        assert report.n_selected + report.n_excluded == 4000
        assert report.n_selected / 4000 == pytest.approx(0.41, abs=0.03)
        assert report.full_pointer == pytest.approx((0.5, 0.5), abs=TOL)
        assert report.conditional_pointer == pytest.approx((0.005 / 0.41, 0.405 / 0.41), abs=TOL)

    def test_confidence_filter_keeps_only_decisive_records(self) -> None:
        section = reports([{"name": "A confident", "observer": "A", "kind": "confident"}])
        (report,) = section.filters
        assert report.selection_rate == pytest.approx(0.82, abs=TOL)
        assert report.conditional_pointer == pytest.approx((0.5, 0.5), abs=TOL)
        assert report.conditional is not None
        assert report.conditional.knowledge > report.full.knowledge

    def test_map_filter_selects_one_pointer_value(self) -> None:
        section = reports([{"name": "B says 1", "observer": "B", "kind": "map", "value": 1}])
        (report,) = section.filters
        assert report.selection_rate == pytest.approx(0.5, abs=TOL)
        assert report.conditional_pointer == pytest.approx((0.0, 1.0), abs=TOL)

    def test_impossible_selection_reports_zero_and_no_conditional(self) -> None:
        section = reports([{"name": "B saw 01", "observer": "B", "kind": "record", "value": "01"}])
        (report,) = section.filters
        assert report.selection_rate == pytest.approx(0.0, abs=TOL)
        assert report.n_selected == 0
        assert report.n_excluded == 4000
        assert report.conditional is None
        assert report.conditional_pointer is None

    def test_filters_never_change_the_unfiltered_results(self) -> None:
        plain = reports([])
        filtered = reports([{"name": "A saw 11", "observer": "A", "kind": "record", "value": "11"}])
        assert filtered.exact == plain.exact
        assert filtered.sampled == plain.sampled
        assert filtered.trials == plain.trials
        assert plain.filters == ()


@pytest.mark.unit
class TestFilterValidation:
    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            ({"name": "f", "observer": "Z", "kind": "confident"}, "unknown observer"),
            ({"name": "f", "observer": "A", "kind": "record", "value": "1"}, "2 bits"),
            ({"name": "f", "observer": "A", "kind": "record", "value": "1x"}, "0 and 1"),
            ({"name": "f", "observer": "A", "kind": "map", "value": 2}, "pointer value"),
            ({"name": "f", "observer": "A", "kind": "confident", "value": 1}, "no value"),
            ({"name": "f", "observer": "A", "kind": "record"}, "needs a value"),
        ],
    )
    def test_bad_filters_are_rejected(self, bad: dict[str, object], match: str) -> None:
        with pytest.raises(ValidationError, match=match):
            cfg([bad])

    def test_filter_names_must_be_unique(self) -> None:
        f = {"name": "f", "observer": "A", "kind": "confident"}
        with pytest.raises(ValidationError, match="unique"):
            cfg([f, f])


@pytest.mark.analytic
class TestReviewHardening:
    def test_record_bits_are_in_fragment_order(self) -> None:
        config = ExperimentConfig.model_validate(
            {
                "name": "order",
                "seed": 1,
                "n_trials": 200,
                "environment": {"n_qubits": 2},
                "interaction": {"couplings": [{"control": "S0", "target": "E0", "theta": "pi"}]},
                "observers": [{"name": "A", "fragment": ["E0", "E1"]}],
                "filters": [
                    {"name": "10", "observer": "A", "kind": "record", "value": "10"},
                    {"name": "01", "observer": "A", "kind": "record", "value": "01"},
                ],
            }
        )
        section = observer_section(config)
        assert section is not None
        first, second = section.filters
        assert first.selection_rate == pytest.approx(0.5, abs=TOL)  # E0 = x, E1 = 0
        assert first.conditional_pointer == pytest.approx((0.0, 1.0), abs=TOL)
        assert second.selection_rate == pytest.approx(0.0, abs=TOL)
        assert first.n_selected + second.n_selected == sum(
            t.observations[0].record == "10" for t in section.trials
        )

    def test_map_filters_count_tied_values_for_both(self) -> None:
        section = observer_section(
            cfg(
                [
                    {"name": "A0", "observer": "A", "kind": "map", "value": 0},
                    {"name": "A1", "observer": "A", "kind": "map", "value": 1},
                ],
                observers=[
                    {"name": "A", "fragment": ["E0", "E1"], "basis_angle": "pi/2"},
                    {"name": "B", "fragment": ["E2", "E3"]},
                ],
            )
        )
        assert section is not None
        a0, a1 = section.filters
        # X-basis reader: every posterior is a 50/50 tie, so both values are MAP values
        assert a0.selection_rate == pytest.approx(1.0, abs=TOL)
        assert a1.selection_rate == pytest.approx(1.0, abs=TOL)
