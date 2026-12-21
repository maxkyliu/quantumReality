"""Unit tests for fragment selection, profiles on non-baseline models, and redundancy."""

from __future__ import annotations

import math
from itertools import combinations

import pytest

from qreality.config import ExperimentConfig
from qreality.information import (
    choose_fragments,
    fragment_record,
    global_state,
    information_profile,
    is_permutation_symmetric,
    records_section,
    redundancy,
)

TOL = 1e-9


def cfg(**data: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "t",
        "seed": 11,
        "environment": {"n_qubits": 4},
        "interaction": {"uniform_theta": "pi/2"},
    }
    return ExperimentConfig.model_validate({**base, **data})


def uneven_couplings(n_env: int) -> dict[str, object]:
    return {
        "environment": {"n_qubits": n_env},
        "interaction": {
            "couplings": [
                {"control": "S0", "target": f"E{i}", "theta": 0.3 + 0.4 * i} for i in range(n_env)
            ]
        },
    }


@pytest.mark.unit
class TestSymmetry:
    def test_uniform_noiseless_model_is_symmetric(self) -> None:
        assert is_permutation_symmetric(cfg())

    def test_explicit_couplings_break_symmetry(self) -> None:
        assert not is_permutation_symmetric(cfg(**uneven_couplings(3)))

    def test_noise_on_some_environment_qubits_breaks_symmetry(self) -> None:
        noise = {"channels": [{"kind": "dephasing", "p": 0.1, "qubits": ["E0"]}]}
        assert not is_permutation_symmetric(cfg(noise=noise))

    def test_noise_on_all_environment_qubits_or_system_keeps_symmetry(self) -> None:
        noise = {
            "channels": [
                {"kind": "dephasing", "p": 0.1, "qubits": ["E0", "E1", "E2", "E3"]},
                {"kind": "depolarising", "p": 0.2, "qubits": ["S0"]},
            ]
        }
        assert is_permutation_symmetric(cfg(noise=noise))

    def test_symmetric_shortcut_equals_full_average(self) -> None:
        config = cfg(interaction={"uniform_theta": 1.1})
        state = global_state(config)
        shortcut = information_profile(config)
        for row in shortcut.rows:
            full = [fragment_record(state, f) for f in combinations(range(4), row.m)]
            mean = sum(r.mutual_information for r in full) / len(full)
            assert row.mutual_information == pytest.approx(mean, abs=TOL)


@pytest.mark.unit
class TestChooseFragments:
    def test_symmetric_uses_one_representative(self) -> None:
        fragments, exact = choose_fragments(6, 3, symmetric=True, cap=500, seed=1)
        assert fragments == [(0, 1, 2)]
        assert exact

    def test_small_counts_enumerate_everything(self) -> None:
        fragments, exact = choose_fragments(5, 2, symmetric=False, cap=500, seed=1)
        assert len(fragments) == 10
        assert exact

    def test_large_counts_sample_without_replacement_reproducibly(self) -> None:
        a, exact = choose_fragments(12, 6, symmetric=False, cap=50, seed=7)
        b, _ = choose_fragments(12, 6, symmetric=False, cap=50, seed=7)
        c, _ = choose_fragments(12, 6, symmetric=False, cap=50, seed=8)
        assert not exact
        assert a == b
        assert a != c
        assert len(set(a)) == 50
        assert all(len(f) == 6 and list(f) == sorted(f) for f in a)


@pytest.mark.unit
class TestProfiles:
    def test_asymmetric_profile_averages_all_subsets(self) -> None:
        config = cfg(**uneven_couplings(4))
        state = global_state(config)
        profile = information_profile(config)
        row2 = profile.rows[1]
        full = [fragment_record(state, f) for f in combinations(range(4), 2)]
        assert row2.n_fragments == 6
        assert row2.accessible_lower == pytest.approx(
            sum(r.accessible_lower for r in full) / 6, abs=TOL
        )
        assert row2.exact_average
        assert row2.accessible_lower_se == 0.0  # no sampling error when every subset is used
        assert row2.accessible_lower_sd > 0  # but fragments do differ

    def test_sampled_profile_reports_standard_error(self) -> None:
        config = cfg(**uneven_couplings(6), analysis={"fragment_sample_cap": 5})
        profile = information_profile(config)
        row3 = profile.rows[2]
        assert row3.n_fragments == 5
        assert not row3.exact_average
        assert row3.accessible_lower_se > 0

    def test_parity_encoding_hides_record_from_every_proper_fragment(self) -> None:
        n_env = 4
        couplings = [{"control": f"E{i}", "target": "E3", "theta": "pi"} for i in range(3)]
        config = ExperimentConfig.model_validate(
            {
                "name": "parity",
                "seed": 0,
                "environment": {
                    "n_qubits": n_env,
                    "initial_state": ["plus", "plus", "plus", "zero"],
                },
                "interaction": {
                    "couplings": [
                        *couplings,
                        {"control": "S0", "target": "E3", "theta": "pi"},
                    ]
                },
            }
        )
        profile = information_profile(config)
        # E0..E2 hold random bits and E3 = parity(E0..E2) XOR S, so only all four reveal S.
        for row in profile.rows[:-1]:
            assert row.accessible_upper == pytest.approx(0.0, abs=TOL)
        assert profile.rows[-1].accessible_lower == pytest.approx(1.0, abs=TOL)
        assert redundancy(profile, delta=0.1) == pytest.approx(1.0)

    def test_zero_pointer_entropy_gives_undefined_redundancy(self) -> None:
        config = cfg(system={"n_qubits": 1, "initial_state": "zero"})
        profile = information_profile(config)
        assert profile.pointer_entropy == pytest.approx(0.0, abs=TOL)
        assert redundancy(profile, delta=0.1) is None

    def test_density_route_agrees_with_pure_route(self) -> None:
        config = cfg(**uneven_couplings(3))
        pure = information_profile(config)
        mixed = information_profile(config, force_density=True)
        for a, b in zip(pure.rows, mixed.rows, strict=True):
            assert a.mutual_information == pytest.approx(b.mutual_information, abs=TOL)
            assert a.holevo == pytest.approx(b.holevo, abs=TOL)
            assert b.accessible_lower <= a.accessible_lower + TOL
            assert a.accessible_lower <= b.accessible_upper + TOL

    def test_environment_dephasing_lowers_accessible_information_bracket(self) -> None:
        noise = {
            "channels": [{"kind": "depolarising", "p": 0.3, "qubits": ["E0", "E1", "E2", "E3"]}]
        }
        clean = information_profile(cfg(interaction={"uniform_theta": "pi"}))
        noisy = information_profile(cfg(interaction={"uniform_theta": "pi"}, noise=noise))
        for a, b in zip(clean.rows, noisy.rows, strict=True):
            assert b.accessible_upper < a.accessible_upper
            assert b.accessible_lower <= b.accessible_upper + TOL

    def test_two_system_qubits_report_a_bracket(self) -> None:
        config = ExperimentConfig.model_validate(
            {
                "name": "two",
                "seed": 0,
                "system": {"n_qubits": 2},
                "environment": {"n_qubits": 2},
                "interaction": {
                    "couplings": [
                        {"control": "S0", "target": "E0", "theta": "pi"},
                        {"control": "S1", "target": "E1", "theta": "pi"},
                    ]
                },
            }
        )
        profile = information_profile(config)
        assert profile.pointer_entropy == pytest.approx(2.0, abs=TOL)
        assert profile.rows[0].accessible_lower == pytest.approx(1.0, abs=TOL)
        assert profile.rows[1].accessible_lower == pytest.approx(2.0, abs=TOL)


@pytest.mark.unit
class TestRecordsSection:
    def test_reports_every_allowed_delta_and_headline(self) -> None:
        section = records_section(
            cfg(interaction={"uniform_theta": "3pi/4"}, analysis={"delta": 0.05})
        )
        assert set(section.redundancy) == {"0.01", "0.05", "0.1", "0.2"}
        assert section.headline_delta == 0.05
        assert section.headline_redundancy == section.redundancy["0.05"]
        assert section.symmetric

    def test_rejects_empty_environment(self) -> None:
        config = ExperimentConfig.model_validate(
            {"name": "e", "seed": 0, "environment": {"n_qubits": 0}}
        )
        assert records_section(config) is None


def brute_force_record(config: ExperimentConfig, fragment: tuple[int, ...]) -> tuple[float, float]:
    """Independent oracle via full density matrices: (I(S:F), χ) for one fragment."""
    import numpy as np

    from qreality.information import holevo_quantity, von_neumann_entropy
    from qreality.physics import build_density, partial_trace

    n_s, n = config.system.n_qubits, config.n_total_qubits
    rho = build_density(config)
    f = [n_s + q for q in fragment]
    h = lambda keep: von_neumann_entropy(partial_trace(rho, keep, n))  # noqa: E731
    mi = h([0]) + h(f) - h([0, *f])
    rho_sf = partial_trace(rho, [0, *f], n)
    d = 2 ** len(f)
    blocks = rho_sf.reshape(2, d, 2, d)
    priors = [float(np.trace(blocks[x, :, x, :]).real) for x in (0, 1)]
    states = [blocks[x, :, x, :] / priors[x] for x in (0, 1)]
    return mi, holevo_quantity(priors, states)


@pytest.mark.unit
class TestReviewHardening:
    def test_sampled_rows_are_never_marked_exact(self) -> None:
        config = cfg(**uneven_couplings(8), analysis={"fragment_sample_cap": 5})
        section = records_section(config)
        assert section is not None
        for row in section.profile.rows:
            if not row.exact_average:
                assert not row.accessible_exact
        assert not section.exact

    def test_fully_exact_profile_is_flagged_exact(self) -> None:
        section = records_section(cfg(interaction={"uniform_theta": "pi"}))
        assert section is not None
        assert section.exact

    def test_per_qubit_initial_states_break_symmetry(self) -> None:
        config = cfg(environment={"n_qubits": 3, "initial_state": ["zero", "plus", "zero"]})
        assert not is_permutation_symmetric(config)

    def test_symmetric_shortcut_matches_full_average_for_every_measure(self) -> None:
        config = cfg(interaction={"uniform_theta": 1.1})
        state = global_state(config)
        for row in information_profile(config).rows:
            full = [fragment_record(state, f) for f in combinations(range(4), row.m)]
            k = len(full)
            assert row.holevo == pytest.approx(sum(r.holevo for r in full) / k, abs=TOL)
            assert row.accessible_lower == pytest.approx(
                sum(r.accessible_lower for r in full) / k, abs=TOL
            )
            assert row.accessible_upper == pytest.approx(
                sum(r.accessible_upper for r in full) / k, abs=TOL
            )

    @pytest.mark.parametrize("fragment", [(0, 2), (1, 3), (0, 1, 3), (2,)])
    def test_non_adjacent_fragments_match_density_oracle(self, fragment: tuple[int, ...]) -> None:
        config = cfg(**uneven_couplings(4))
        record = fragment_record(global_state(config), fragment)
        mi, chi = brute_force_record(config, fragment)
        assert record.mutual_information == pytest.approx(mi, abs=TOL)
        assert record.holevo == pytest.approx(chi, abs=TOL)
        assert record.accessible_exact  # product records: pure branches
        assert record.accessible_lower <= chi + TOL

    def test_density_route_reaches_the_same_values_where_exact(self) -> None:
        config = cfg(**uneven_couplings(3))
        pure = information_profile(config)
        mixed = information_profile(config, force_density=True)
        for a, b in zip(pure.rows, mixed.rows, strict=True):
            assert b.accessible_upper == pytest.approx(a.holevo, abs=TOL)
            # Helstrom is optimal enough on these qubit-pair records to stay close
            assert b.accessible_lower == pytest.approx(a.accessible_lower, abs=0.05)

    def test_standard_error_uses_finite_population_correction(self) -> None:
        config = cfg(**uneven_couplings(6), analysis={"fragment_sample_cap": 19})
        row = information_profile(config).rows[2]  # C(6,3) = 20, 19 sampled
        assert not row.exact_average
        assert row.accessible_lower_se < row.accessible_lower_sd / math.sqrt(19) * 0.5
