# Experiment library

All files live in `src/qreality/experiments/library/`. Every one of them has expected
results in `src/qreality/experiments/expected_results.yaml`, which `qreality verify` and CI
check on every push. A check is either a closed-form **oracle** or a **regression**: a value
pinned at the file's seed where no closed form exists.

The common model: S is one qubit in |+⟩, N environment qubits start in |0⟩, and CRy(θ)
couples S to each environment qubit (θ = π is a perfect CNOT copy). Observers own disjoint
fragments, measure them qubit by qubit along an axis in the X–Z plane, may suffer readout
error ε, and update a Bayesian posterior over the pointer value.

| # | Question | File | Command |
|---|---|---|---|
| 1 | How does S decohere as coupling and environment size grow? | `sweeps/exp1_baseline_decoherence.yaml` | `qreality sweep … --plot` |
| 2 | How many fragments carry the record (R_δ)? | `sweeps/exp2_redundant_records.yaml` | `qreality sweep … --plot` |
| 3 | What can an observer reach with a given basis and detector? | `sweeps/exp3_observer_access.yaml` | `qreality sweep … --plot` |
| 4 | Records exist before observers receive them: how do beliefs follow delivery? | `exp4_delayed_access.yaml` | `qreality run … --plot` |
| 5 | How does post-selection bias the statistics, and how much does it exclude? | `exp5_filtering.yaml` | `qreality run …` |
| 6 | Can an observer steer S with an explicit, logged intervention? | `exp6_feedback.yaml`, `sweeps/exp6_feedback_sweep.yaml` | `run`, `sweep … --plot` |
| 7 | Which noise destroys redundancy and consensus, and which does not? | `sweeps/exp7_noise_robustness.yaml` | `qreality sweep … --plot` |
| 8 | When does informed consensus emerge? | `consensus/exp8_consensus.yaml`, `sweeps/exp8_consensus_sweep.yaml` | `consensus`, `sweep … --plot` |
| MVP 1–4 | The ready-made UI scenarios | `mvp_1_no_interaction.yaml` … `mvp_4_consensus.yaml` | `qreality run …` or the UI |

## Protocol per experiment

The proposal (§12) asks every report to state the protocol. All experiments share: initial
state |+⟩ ⊗ |0⟩^N; circuit CRy(θ) from S to each E qubit in order, then noise channels;
environment partition into disjoint observer fragments; local projective measurement of each
fragment qubit along `basis_angle`; exact Bayes with a uniform prior.

| # | N | θ | Noise | Observers | Repetitions | Selection | Uncertainty |
|---|---|---|---|---|---|---|---|
| 1 | 1–12 | 0…π, 13 values | none | none | exact | none | exact |
| 2 | 8 | π/8…π | none | none | exact; fragment averages exact (≤ 500 subsets) | none | exact |
| 3 | 6 | π | readout ε ∈ {0, .05, .1, .2} | A: 2 qubits, axis 0…π/2 | exact table; 500 seeded trials | none | trials: percentile-bootstrap interval |
| 4 | 6 | π | none | A, B, C: 2 qubits, delays 0, 2, 4 | exact; 1000 trials | none | exact timeline |
| 5 | 6 | π/2 | readout ε = 0.1 on A | A, B, C | exact; 4000 trials | three declared filters; rates and exclusions reported | exact conditional tables |
| 6 | 4 / 2 | 3π/4; sweep 0…π | readout ε = 0.05 on A | A acts, B watches | exact branch log | none | exact |
| 7 | 6 | π | dephasing, depolarising, amplitude damping on every E, p ∈ 0…1; readout ε ∈ {0, .05, .1} on all | A, B, C: 2 qubits | exact; 500 trials | none | exact |
| 8 | 6 | π (stages); 0…π (sweep) | none | A, B, C: 2 qubits | exact | none | exact |

## What each experiment shows

1. **Baseline decoherence.** |ρ₀₁| = ½cos^N(θ/2): coherence falls with both θ and N, and
   H(S) reaches one bit at θ = π.
2. **Redundant records.** At θ = π every single qubit holds the full bit, so R₀.₁ = N = 8.
   Weaker coupling needs larger fragments: R₀.₁ = 4 at 3π/4, 1.6 at π/2, and no fragment
   reaches the threshold at π/8.
3. **Observer access.** Records read in the X basis give K = ½ however perfect they are.
   Readout error lowers K along the closed form for two noisy reads.
4. **Delayed access.** Beliefs move only when a record is delivered. The environment holds
   it earlier.
5. **Filtering.** Each filter reports its selection rate and excluded count. Conditioning
   changes the conditional statistics but never the full distribution.
6. **Feedback.** Closed-loop success is 1 − ½cos^{2m}(θ/2) against ½ for any blind action.
7. **Noise robustness.** Dephasing leaves Z records and R₀.₁ untouched at any strength.
   Depolarising and amplitude damping erode them, and full depolarising leaves consensus in
   ignorance. Readout error lowers C* but never R₀.₁.
8. **Consensus formation.** Informed consensus needs R₀.₁ ≥ the number of observers *and* a
   matched basis. Agreement alone cannot tell success from shared ignorance.

The figures and the reasoning are in the [research report](report/d8_report.md).
