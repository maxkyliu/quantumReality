# Research report (D8): records, redundancy and observer consensus

Date: 21 Dec 2026 · Code: qreality 0.1.0 · Every number below comes from the experiment
library at its fixed seed and is checked in CI by `qreality verify`.

This report keeps three kinds of statement apart, as the proposal (§11) asks:

- **Reproduced theory** (marked **T**): results with a known closed form that the
  simulator reproduces to 1e-9 or better. They validate the code; they are not discoveries.
- **Simulation observations** (marked **O**): patterns seen in these specific models with no
  closed form here. They hold for the configurations shown and are pinned as regressions.
- **Open questions** (last section): what the current model cannot settle.

## Summary

1. **T** Decoherence of a system qubit coupled to N environment qubits follows
   |ρ₀₁| = ½cos^N(θ/2) exactly, and perfect copying (θ = π) leaves one bit of entropy.
2. **T** With perfect copies every environment qubit holds the full pointer bit: the
   information profile has a classical plateau, and R₀.₁ = N.
3. **T** Records are only useful in the right basis. Observers measuring X on perfect Z
   records learn nothing (K = ½), however redundant the records are.
4. **O** Informed consensus needs redundancy *and* access. Agreement alone cannot tell
   shared knowledge from shared ignorance; it is U-shaped in coupling strength.
5. **T/O** Noise in the environment and noise in the detector act on different layers.
   Dephasing leaves Z records and R₀.₁ untouched at any strength (T). Depolarising erodes
   redundancy faster than it erodes observers' knowledge (O).
6. **T** An observer cannot tell from their own statistics whether noise is in the world or in
   their detector: depolarising p = 0.1 on the records and readout error 0.05 on perfect
   records give identical K, agreement and C*, while R₀.₁ is 2 in one case and 6 in the other.
7. **O** R₀.₁ does not by itself predict consensus under noise. At the same R₀.₁ = 2, C* is
   0.94 under amplitude damping and 0.74 under depolarising, because a one-sided channel
   leaves some readings conclusive.
8. **T** Feedback through an explicit channel steers the system with success
   1 − ½cos^{2m}(θ/2), against ½ for any action that ignores the record.

## Method

All experiments share one model. S is one qubit in |+⟩. N environment qubits start in |0⟩.
CRy(θ) couples S to each environment qubit in turn, then any noise channels act on the
environment. Observers own disjoint fragments, measure each qubit projectively along an axis
in the X–Z plane, may suffer a readout flip ε, and update a Bayesian posterior over the
pointer value with a uniform prior. Metrics are exact expectations over the full joint Born
distribution unless stated. Seeded trials are also drawn and agree within their bootstrap
intervals. The per-experiment protocol (state, circuit, partition, noise, measurement,
repetitions, selection, uncertainty) is in the [experiment library](../experiments.md#protocol-per-experiment),
and every quantity is defined in [definitions](../spec/definitions.md).

| Symbol | Meaning |
|---|---|
| \|ρ₀₁\| | pointer coherence of S |
| I_acc(F) | accessible classical information a fragment F holds about the pointer (bits) |
| R₀.₁ | N / m₀.₁, where m₀.₁ is the smallest fragment size with I_acc ≥ 0.9 H(Π_S) |
| Agreement | 1 − mean pairwise total-variation distance between posteriors |
| K | mean posterior on the true value: ½ ignorant, 1 certain and right |
| C* | probability that every observer is confident (≥ 1 − δ) in the true value |

## 1. Decoherence

![Experiment 1](figures/exp1_baseline_decoherence.png)

**T** Coherence falls as ½cos^N(θ/2) and purity as ½(1 + cos^{2N}(θ/2)). At θ = π/2,
|ρ₀₁| is 0.354 for N = 1, 0.125 for N = 4 and 0.0078 for N = 12. All 65 grid points match
the closed forms to 1e-10. At θ = π, H(S) = 1 bit for every N.

## 2. Redundant records

![Experiment 2](figures/exp2_redundant_records.png)

**T** At θ = π (N = 8) every single qubit carries the full bit. The profile is flat at
1 bit from m = 1, so R₀.₁ = 8 = N.

**O** Weaker coupling needs larger fragments: R₀.₁ = 4 at θ = 3π/4 and 1.6 at π/2. At
π/4 and π/8 even the whole environment stays below 0.9 bits, so the record is not
redundant. Decoherence is already strong at θ = π/2 (|ρ₀₁| = 0.031 for N = 8, against 0.5 uncoupled), so
**decoherence arrives well before redundancy does**.

## 3. Observer access

![Experiment 3](figures/exp3_observer_access.png)

**T** With a perfect detector in the pointer basis, K = 1. In the X basis, K = ½ at every
readout error. Two Z reads through a binary symmetric channel give
K = ((1−ε)⁴ + ε⁴)/((1−ε)² + ε²) + ε(1−ε), which is 0.8902 at ε = 0.1.

**O** K falls smoothly as the axis turns: 0.961 at π/8, 0.833 at π/4, 0.628 at 3π/8. C* is
a threshold quantity and drops to 0 already at 3π/8, while K is still 0.63.

## 4. Delayed access

![Experiment 4](figures/exp4_delayed_access.png)

**T** Beliefs follow delivery, not the physics. The records exist from the coupling step,
but K stays ½ until A's record arrives (t = 2), becomes 2/3 with only A informed, 5/6 once B
is informed (t = 6), and reaches 1 with C* = 1 only when C's record arrives (t = 10).
Observers without a delivered record gain nothing because another observer knows.

## 5. Filtering

**T** Declared filters report what they keep. "A recorded 00" keeps 53% of runs
(½·0.9² + ½·0.5²) and shifts the pointer distribution from (0.5, 0.5) to (0.764, 0.236).
"B says 1" keeps 37.5% and leaves the pointer certain, because a 1 reading occurs only when
x = 1.

**O** Post-selection inflates consensus. Filtering on "A is confident" keeps 13% of runs and
lifts C* from 0.07 to 0.54. The unfiltered distribution is unchanged by every filter. This
is why filters must report their exclusion counts.

## 6. Feedback

![Experiment 6](figures/exp6_feedback_sweep.png)

**T** Closed-loop control, where A flips S whenever its best guess is 1, succeeds with
probability 1 − ½cos^{2m}(θ/2): 0.875 at θ = π/2 and 1 at θ = π. Open loop stays at ½. The
library run (θ = 3π/4, ε = 0.05) reaches 0.935.

**O** Closed-loop purity of S dips at intermediate coupling and recovers to 1 as the record
improves. Open-loop purity decays to ½.

## 7. Noise robustness

![Experiment 7](figures/exp7_noise_robustness.png)

Six environment qubits hold perfect copies. A channel of strength p then acts on every
record qubit, and three observers read two qubits each with readout error ε. The table
shows ε = 0; the figure adds ε = 0.05 and 0.1.

| Channel | p | R₀.₁ | K | Agreement | C* |
|---|---:|---:|---:|---:|---:|
| none | 0 | 6 | 1.000 | 1.000 | 1.000 |
| dephasing | any | 6 | 1.000 | 1.000 | 1.000 |
| depolarising | 0.1 | 2 | 0.948 | 0.910 | 0.735 |
| depolarising | 0.3 | 1 | 0.829 | 0.791 | 0.377 |
| depolarising | 0.5 | not redundant | 0.700 | 0.756 | 0.178 |
| depolarising | 1 | not redundant | 0.500 | 1.000 | 0 |
| amplitude damping | 0.1 | 3 | 0.990 | 0.990 | 0.985 |
| amplitude damping | 0.3 | 2 | 0.917 | 0.925 | 0.877 |
| amplitude damping | 0.5 | 1 | 0.800 | 0.850 | 0.211 |

**T** Dephasing commutes with Z-basis records, so the records, R₀.₁ and every observer
statistic are untouched at any strength. This is einselection seen from the records' side.
Depolarising flips each record with probability p/2, so one qubit holds 1 − H₂(p/2) bits.
Amplitude damping is a Z-channel (1 → 0 with probability p). Full depolarising returns
consensus in ignorance: agreement 1, K ½, C* 0. No environmental channel changes ρ_S,
because the channels act on E after the couplings and any CPTP map on E leaves Tr_E unchanged.

**T** Detector noise never touches the records: R₀.₁ is the same with or without readout
error. And observers cannot tell the two noise sources apart. Depolarising p = 0.1 with a
perfect detector gives exactly the K, agreement and C* of perfect records with ε = 0.05,
because both flip each bit with probability 0.05. Yet R₀.₁ is 2 in the first world and 6 in
the second. **Redundancy is a property of the world; an observer's statistics alone cannot
reveal it.**

**O** Redundancy is the most fragile quantity. Depolarising p = 0.1 cuts R₀.₁ from 6 to 2,
while K only falls from 1 to 0.95. R₀.₁ asks for 0.9 bits from a fragment, which is a high
bar.

**O** At equal redundancy, the kind of noise matters. Amplitude damping is one-sided: a "1"
reading can only come from x = 1, so it stays conclusive. With a perfect detector, C*
therefore holds at 0.88 up to p = 0.3, against 0.38 for depolarising. Any readout error
removes that certainty. With ε = 0.05, C* under amplitude damping falls from 0.47 at p = 0.2
to 0.05 at p = 0.3. The cause is the "00" reading. Under damping, two zeros can also come from
a decayed 1, and the posterior on x = 0 after "00" slips from 0.945 to 0.898, just under
1 − δ = 0.9. From then on, runs with x = 0 can never count as known. The cliff is a feature
of C*'s threshold, not of the physics; K changes smoothly through it.

## 8. Consensus formation

![Experiment 8 stages](figures/exp8_consensus.png)

![Experiment 8 sweep](figures/exp8_consensus_sweep.png)

**T** In the staged run the stage table is exact. Agreement is 1 at the start (consensus in
ignorance), 2/3 while one or two observers know, and 1 again once all three know. K
rises 1/2 → 2/3 → 5/6 → 1, and C* is 0 until the last stage, then 1.

**O** In the coupling sweep, agreement is U-shaped (1 → 0.83 → 1) and C* rises steeply where
redundancy reaches the number of observers:

| θ | R₀.₁ | Agreement | K | C* |
|---|---:|---:|---:|---:|
| π/2 | 1.2 | 0.850 | 0.800 | 0.211 |
| 5π/8 | 2 | 0.921 | 0.913 | 0.870 |
| 3π/4 | 3 | 0.979 | 0.979 | 0.969 |
| π | 6 | 1.000 | 1.000 | 1.000 |

The step is softer than the noiseless spike suggested: C* is already 0.87 at R₀.₁ = 2.
Section 7 shows that under noise R₀.₁ alone does not fix C*.

## What this does and does not show

Reproduced theory: the decoherence closed forms, the ideal-copy plateau, the basis dependence
of accessible records, and the noise channels' action on records all agree with standard
results on decoherence and Quantum Darwinism. These include Zurek's Quantum Darwinism
(Nature Physics, 2009) and the spectrum-broadcast-structure work of Horodecki, Korbicz and
Horodecki (PRA, 2015). They validate the simulator; they are not new findings.

Simulation observations: the U-shaped agreement curve, post-selection inflating consensus,
redundancy being more fragile than knowledge, and the dependence of C* on the noise type at
fixed redundancy. These hold for the small, symmetric models here (N ≤ 8, observers
measuring qubit by qubit). They are worth testing at larger N and with optimal
measurements before being stated generally.

"Objective" in this report is operational: independent observers who are confident, correct
and in agreement. Nothing here suggests that observation creates the physical state. The
state was fixed before any observer looked, and observers who saw nothing still agreed.

## Open questions

1. **Does a C*–R threshold exist in general?** Hypothesis H1 puts informed consensus at
   R₀.₁ ≈ number of observers. The noiseless sweep supports a soft version. Experiment 7
   shows that the noise type shifts C* at fixed R₀.₁. A test needs N ∈ {3, 6, 9, 12} and
   several fragment sizes, which needs quantum trajectories beyond 12 noisy qubits.
2. **How much of the K gap is the observer's measurement?** Observers measure qubit by qubit.
   A Helstrom (collective) observer would separate "the fragment holds it" from "this
   measurement extracts it".
3. **Noise during record formation.** Channels here act after all couplings. Interleaving
   them with the couplings, or a master-equation model, may change which noise is benign.
4. **Is C* the right headline?** Its threshold makes it jump (section 7). A smooth measure,
   such as the expected minimum posterior on the truth, might track consensus more stably.
5. **Multi-observer feedback.** Only one observer acts, once. Sequential or competing
   interventions, and feedback that changes later records, are untested.
6. **Independent cross-check.** The results have not been reproduced with a second simulator
   such as Qiskit Aer.

## Reproduce

```bash
uv pip install -e ".[dev]"
uv run qreality verify                # every number above, against its expected value
bash docs/report/make_figures.sh      # every figure above
```
