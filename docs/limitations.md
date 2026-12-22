# Limitations

## Model scope

- **Circuit models, not Hamiltonians.** Interactions are controlled rotations applied once
  per environment qubit. There is no continuous-time evolution, no environment
  self-Hamiltonian and no collision-model or master-equation variant yet.
- **Idealised environments.** Environment qubits start in a product of pure states. Most
  library experiments use a symmetric, uniform coupling. Explicit couplings, including
  environment-to-environment ones, are supported but little explored.
- **Noise is applied once, after all couplings.** Channels do not interleave with the
  dynamics, so noise during record formation is not modelled.
- **Size.** Statevectors are capped at 24 qubits and density matrices at 12. A noisy run
  therefore has at most 11 environment qubits. Quantum-trajectory sampling, the planned
  route past this, is not implemented.
- **One system qubit in the UI and most analyses.** The schema allows more system qubits;
  pointer-coherence metrics and the UI assume one.

## Observer model

- Observers measure **qubit by qubit** along one axis in the X–Z plane and update by exact
  Bayes. They do not use the optimal collective (Helstrom) measurement, so at weak coupling K
  and C* are lower bounds on what a fragment could reveal. The records layer reports the
  Helstrom/Holevo bracket separately.
- Inference is Bayesian only, with a known likelihood model. Mismatched or learned models are
  not covered.
- Fragments must be disjoint. Overlapping observers with different bases do not commute and
  are rejected.
- "Knows" means a posterior of at least 1 − δ on the true value (0.9 at the default δ), so
  the confidence threshold and the redundancy threshold share one parameter. C* is a threshold
  quantity and can jump sharply when a posterior crosses 0.9 (see the
  [report](report/d8_report.md#7-noise-robustness)).

## Measures

- R_δ is reported from accessible information about the pointer observable. With mixed
  conditional states the accessible information is a bracket, and R_δ uses the lower end.
- Fragment averages are exact up to 500 subsets per size and sampled beyond that, with a
  standard error.
- Agreement (1 − mean TV) is never sufficient on its own: shared ignorance scores 1. It is
  always shown next to K and C*.

## Validation gaps

- No independent cross-check against another simulator (Qiskit Aer) yet.
- No hardware runs. Hardware is a later validation extension, not a source of truth.
- Regression checks in `expected_results.yaml` pin values at one seed and have no closed
  form. They catch changes in behaviour; they cannot show that the behaviour is right.

## Claims the simulator cannot make

The simulator shows how information about a system is copied into an environment and what
observers can infer from it. It cannot establish that observation creates physical reality,
that the universe is a simulation, or that consciousness affects outcomes. In every run the
physical state is fixed before any observer looks, and the only way an observer changes it
is an explicit, logged feedback channel.
