# Validation

How each success criterion of the proposal (§5) and each validation rule (§12) is
demonstrated, and where the evidence lives. Everything here runs in CI on every push:
`pytest` (unit, analytic-oracle and UI end-to-end tests, at least 80% branch coverage) and
`qreality verify` (the whole experiment library against its expected results).

## Success criteria

| Criterion | Demonstrated by | Evidence |
|---|---|---|
| **(a)** Reproduce analytically expected results for ideal one- and few-qubit cases | Closed forms for coherence, purity, entropy, I(S:F), χ, I_acc and the observer posteriors, checked to 1e-9 or better | `tests/analytic/` (baseline decoherence for N ∈ {1, 2, 4, 8, 12} and 13 θ values; records profile; binomial observer oracle; noise channels); 62 `oracle` checks in `expected_results.yaml` |
| **(b)** Show coherence reduction as environment coupling increases | Experiment 1: \|ρ₀₁\| = ½cos^N(θ/2) falls monotonically in θ and N | `test_baseline_decoherence.py`, `test_coherence_never_increases_as_environment_grows`; figure in the [report](report/d8_report.md#1-decoherence) |
| **(c)** Separate fragments independently reveal the same pointer information in the ideal redundant-record model | Experiment 2 at θ = π: every single qubit carries the full bit, so the profile has a classical plateau and R₀.₁ = N | `test_ideal_copying_gives_classical_plateau_and_full_redundancy`; `exp2` and `mvp_2` checks; Experiment 8's final stage (three observers, each confident and correct alone) |
| **(d)** Restricted or noisy access causes observer uncertainty or disagreement | Experiment 3 (wrong basis: K = ½; readout error lowers K on the closed form), Experiment 4 (undelivered records), Experiment 7 (environmental and detector noise), Experiment 8 stages | `exp3`, `exp4`, `exp7` and `exp8` entries in `expected_results.yaml`; `test_noise_robustness.py` |
| **(e)** Reproduce results with fixed seeds and documented configuration | Configs are frozen and validated; the canonical-JSON SHA-256 is recorded with the seed and versions; one seeded generator per run | `test_every_library_run_repeats_exactly`, `test_separate_processes_write_identical_results` (byte-identical `result.json` from two processes), `test_round_trip_preserves_config_and_hash`, `test_configs_without_feedback_keep_their_earlier_hash` |
| **(f)** Clearly separate physical outputs from observer inference | `RunResult` keeps `physical`, `records`, `observer` and `feedback` apart; UI panels read one section each and carry a layer badge | `test_json_round_trip_keeps_sections_separate`, `test_feedback_never_changes_earlier_layers`, `test_filters_never_change_the_unfiltered_results`, UI tests in `test_ui_views.py` and `tests/e2e/test_app.py` |

## Negative controls (proposal §12)

| Control | Result | Evidence |
|---|---|---|
| An observer without access to a correlated fragment gains nothing because another observer has it | In Experiment 8 "After interaction" and Experiment 4 before delivery, B and C stay at posterior ½ while A knows | `exp8_consensus` check K = (1 + ½ + ½)/3; `exp4` timeline checks; `test_delays_alone_reproduce_the_consensus_stages` |
| Decoherence without redundancy does not give knowledge | Parity encoding: S fully decohered, no proper fragment holds information, observers agree in ignorance | `test_parity_encoding_hides_record_from_every_proper_fragment`, `test_h2_parity_records_decohere_without_consensus` |
| Redundancy read in the wrong basis gives nothing | X-basis observers on perfect Z records: K = ½, C* = 0, while R₀.₁ = 6 | `exp3` oracle checks at basis π/2 |
| A filter reports how many runs it excludes | Every filter reports its selection rate, selected and excluded counts, and full against conditional statistics | `exp5` checks; `test_filtering.py` |
| An observer action is traceable to an explicit control operation | Feedback applies one of five named Kraus channels per record branch and logs belief, decision and intervention separately, with ρ_S hashes | `test_feedback.py` (identity policy leaves ρ_S exactly unchanged; one branch per possible record; earlier layers untouched) |
| Probabilities change only through an explicit channel | The invariant test from Phase 5 | `TestInvariants` in `test_feedback.py` |
| Noise on the environment cannot change the system's state | Every Experiment 7 point has the same ρ_S metrics | `test_noise_on_the_environment_never_touches_the_system_state` |

## Basis and measure visibility (proposal §12)

- The pointer basis is shown with every record figure, and observers' measurement axes are
  part of their config and of the UI's Observers page.
- Mutual information I(S:F) is reported as the *secondary* measure. Redundancy and the
  headline numbers use accessible classical information I_acc about the pointer observable,
  with a Helstrom/Holevo bracket when conditional states are mixed
  ([definitions §6](spec/definitions.md)).

## Independent numerical checks

- **Exact against sampled:** observer metrics from the exact joint table are compared with
  seeded trial means and their bootstrap intervals (`test_sampled_estimates_bracket_exact_values`).
- **Pure against mixed paths:** the statevector and density-matrix routes give the same
  reduced states (`test_pure_and_mixed_routes_agree`; for feedback branches, `test_pure_and_mixed_routes_give_the_same_branches`).
- **Not yet done:** an independent cross-check against Qiskit Aer (an optional Phase 2 item).
  See [limitations](limitations.md).

## How to rerun

```bash
uv run pytest
uv run qreality verify
bash docs/report/make_figures.sh   # regenerate the report figures
```
