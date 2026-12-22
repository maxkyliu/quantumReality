# Investigation: Does shared, apparently objective reality emerge from redundant, independently accessible information?

Date: 21 Dec 2026 · Status: pre-study (spike), to be repeated as Experiment 8 in the real codebase
Code: [`spikes/consensus_spike.py`](https://github.com/maxkyliu/quantumReality/blob/main/spikes/consensus_spike.py). The calculation is exact: there is no sampling, and expectations are taken over the full joint Born distribution.

## Short answer

**In this model, yes, in a precise operational sense and only under two conditions together.**

The observers reach *informed consensus* when information about the pointer observable is both:
1. **Redundant enough** that every observer's own fragment carries at least (1 − δ) of the accessible information. With equal fragments this means R_δ ≥ number of observers.
2. **Accessible** with the measurement each observer actually makes. Their basis must match the pointer basis the interaction selected.

Informed consensus means every observer, independently, is confident (≥ 0.9) about the same value, and that value is the true one.

Each condition alone fails:
- Decoherence without redundancy gives consensus in *ignorance*.
- Redundancy read in the wrong basis gives nothing.
- A plain agreement score cannot tell the success case from these failures.

## Setup

- S is one qubit in |+⟩. There are N = 6 environment qubits, each starting in |0⟩.
- The coupling is CRy(θ) from S to each environment qubit: θ = π is a perfect copy, θ = 0 is no coupling.
- Observers A, B and C each own 2 disjoint environment qubits. Each measures its qubits locally in a chosen basis, optionally with a readout flip probability ε, and updates a posterior by exact Bayes.

**Metrics.** The definitions below follow the decisions of 21 Dec 2026.

| Symbol | Meaning |
|---|---|
| Agreement | 1 − mean pairwise total variation distance between posteriors (the headline metric) |
| K | Mean posterior probability on the true pointer value. 0.5 means ignorant, 1 means certain and correct. |
| frac | Average fraction of observers that "know", meaning their posterior on the true value is ≥ 0.9 |
| C\* | Probability that *all* observers know: informed consensus |
| R₀.₁ | Redundancy from accessible information: N / m₀.₁, where m₀.₁ is the smallest fragment size giving ≥ 0.9 bits |

## Results

### 1. Observer Consensus Formation (θ = π, records spread A → B → C)

| Stage | A | B | C | Agreement | K | frac | C\* |
|---|---|---|---|---:|---:|---:|---:|
| Initial | ? | ? | ? | 1.000 | 0.500 | 0.000 | 0.000 |
| After interaction | ✓ | ? | ? | 0.667 | 0.667 | 0.333 | 0.000 |
| Information spreads | ✓ | ✓ | ? | 0.667 | 0.833 | 0.667 | 0.000 |
| Information distributed | ✓ | ✓ | ✓ | 1.000 | 1.000 | 1.000 | 1.000 |

The qualitative pattern in the target table (High → Low → Medium → High) holds only partly with the chosen metric. The agreement score is identical for "After interaction" and "Information spreads": in both stages 2 of the 3 observer pairs disagree with TV = 0.5. The "Initial" and "Information distributed" stages score the same 1.0 for opposite reasons. **The rise in knowledge is visible only in K, frac and C\*.**

### 2. Coupling sweep (Z readout, no noise)

| θ | \|ρ₀₁\| | R₀.₁ | Agreement | K | C\* |
|---|---:|---:|---:|---:|---:|
| 0 | 0.500 | <1 | 1.000 | 0.500 | 0.000 |
| π/8 | 0.445 | <1 | 0.964 | 0.519 | 0.000 |
| π/4 | 0.311 | <1 | 0.886 | 0.579 | 0.010 |
| π/2 | 0.063 | 1.2 | 0.850 | 0.800 | 0.211 |
| 3π/4 | 0.002 | 3.0 | 0.979 | 0.979 | 0.969 |
| π | 0.000 | 6.0 | 1.000 | 1.000 | 1.000 |

- Agreement is **U-shaped**: high when nobody knows anything and high when everybody knows, with its minimum in between.
- C\* behaves like a **threshold**. It is about 0.2 while R₀.₁ < 3 and jumps to 0.97 once R₀.₁ reaches 3, the number of observers. At that point each 2-qubit fragment is just enough to carry 0.9 bits (m₀.₁ = 2).
- Decoherence (|ρ₀₁| → 0) is already almost complete at θ = π/2, yet C\* there is only 0.21. **Decoherence comes before objectivity; it does not cause it.**

### 3. Negative control: decoherence without redundancy (parity encoding)

S is encoded in the parity of all 6 environment qubits.

| \|ρ₀₁\| | Agreement | K | C\* |
|---:|---:|---:|---:|
| 0.000 | 1.000 | 0.500 | 0.000 |

The system is fully decohered, but because the record exists only in the whole environment, no fragment carries any information. The observers "agree" perfectly while knowing nothing. **This rules out decoherence alone as the source of objectivity.**

### 4. Negative control: redundancy in the wrong basis (observers measure X)

At θ = π, R₀.₁ = 6 (maximal redundancy). Every observer still has K = 0.5 and C\* = 0. The records exist, but they cannot be accessed with that measurement. This is why the question needs the word *accessible* and not just *redundant*, and why the pointer basis matters (einselection).

At θ = π/2 the X and Z results coincide. This is expected rather than a bug: the conditional states |0⟩ and |+⟩ are symmetric under swapping Z and X.

### 5. Detector noise (Z readout, ε = 0.2)

At θ = π, C\* falls to 0.26. Readout noise reduces the redundancy observers can *effectively* use, even when the physical records are perfect. This is why the plan keeps environmental noise and detector noise separate.

### 6. Fragment size at weak coupling (θ = π/4)

| Qubits per observer | I_acc(F) | Agreement | K | C\* |
|---:|---:|---:|---:|---:|
| 1 | 0.108 | 0.933 | 0.540 | 0.002 |
| 2 | 0.206 | 0.886 | 0.579 | 0.010 |
| 3 | 0.293 | 0.855 | 0.617 | 0.027 |

Larger fragments raise knowledge, but the agreement score *falls*. Partial knowledge spreads the posteriors apart before it brings them together, so agreement alone points the wrong way here.

## Interpretation and limits

- These results agree with the Quantum Darwinism and spectrum-broadcast-structure literature. Starting references to check:
  - Zurek, *Quantum Darwinism*, Nature Physics (2009);
  - Horodecki, Korbicz & Horodecki, *Quantum origins of objectivity*, PRA (2015);
  - Brandão, Piani & Horodecki, *Generic emergence of classical features in quantum Darwinism*, Nature Communications (2015).

  The model *demonstrates* the mechanism; it does not discover it.
- "Objective" here is operational: independent, confident and correct inference that observers agree on. The model says nothing about whether reality is "created" by that consensus. The physical state was fixed before any observer looked, and observers who see nothing still agree perfectly (in ignorance).
- **Limits of the spike:**
  - It uses an idealised copying interaction, a symmetric environment and N = 6.
  - Observers measure qubit by qubit rather than with the optimal collective measurement, so K and C\* are lower bounds for weak coupling.
  - There is no environmental noise and no time dynamics.
  - The confidence threshold (0.9) is tied to δ = 0.1.

## Next steps (all in IMPLEMENTATION_PLAN.md §11)

1. Rebuild this as Experiment 8 in the tested codebase, with the ideal stage table as a 1e-10 regression oracle.
2. Formally test hypothesis H1: plot C\* against R₀.₁ for N ∈ {3, 6, 9, 12} and k ∈ {2, 3}, and check that the threshold sits at R₀.₁ ≈ k.
3. Add environmental dephasing, a C\* phase diagram over (θ, ε), and a continuous basis angle from Z to X.
4. Run an optimal-measurement variant, using the Helstrom measurement on each fragment, to separate "information is in the fragment" from "this observer's measurement extracts it".
