# Research specification: definitions and conventions

Version 0.1, 21 Dec 2026. This document is deliverable D1 and the single source of truth for the equations the code implements. When code and this file disagree, the code is wrong until the spec is changed on purpose.

## 1. Conventions

| Item | Convention |
|---|---|
| Qubit order | Qubit 0 is the leftmost tensor factor (big-endian). A state of n qubits is a NumPy array that reshapes to `[2] * n`, with axis k belonging to qubit k. **Qiskit is little-endian**, so its cross-check backend must reverse the order. |
| Register layout | System qubits come first (indices `0 … n_s − 1`), then environment qubits (`n_s … n_s + N − 1`). |
| Computational basis | \|0⟩ = (1, 0)ᵀ, \|1⟩ = (0, 1)ᵀ |
| Pointer basis | The Z (computational) basis of the system qubits, unless an experiment says otherwise |
| Logarithms | Base 2. All information is in bits. |
| Rotation | Ry(θ) = [[cos θ/2, −sin θ/2], [sin θ/2, cos θ/2]] |
| Partial interaction | CRy(θ): control on a system qubit, target an environment qubit. θ = π acts as CNOT on a target in \|0⟩; θ = 0 is the identity. |
| Numerical tolerance | Analytic tests use an absolute tolerance of 1e-10. Eigenvalues below 1e-12 are treated as 0 when computing entropy. |

## 2. Layers

1. **Physical:** ρ_SE, or \|ψ_SE⟩ when the state is pure, and its dynamics.
2. **Records:** correlations between S and environment fragments F ⊆ E.
3. **Observer:** measurement records d, posteriors P(x \| d, O), and decisions.

Code in a lower-numbered layer never imports code from a higher-numbered one.

## 3. Quantities

| Quantity | Definition |
|---|---|
| Reduced state | ρ_S = Tr_E(ρ_SE) |
| Purity | γ(ρ) = Tr(ρ²), in the range [1/d, 1] |
| Von Neumann entropy | H(ρ) = −Tr(ρ log₂ ρ) = −Σ λᵢ log₂ λᵢ |
| Binary entropy | H₂(p) = −p log₂ p − (1 − p) log₂(1 − p), with H₂(0) = H₂(1) = 0 |
| Pointer coherence (qubit) | \|ρ₀₁\| |
| l1-coherence | C_l1(ρ) = Σ_{i≠j} \|ρ_ij\| (for a qubit, 2\|ρ₀₁\|) |
| Quantum mutual information | I(S:F) = H(ρ_S) + H(ρ_F) − H(ρ_SF) |
| Holevo quantity (pointer) | χ(Π_S : F) = H(Σ_x p_x ρ_F\|x) − Σ_x p_x H(ρ_F\|x) |
| Accessible information (primary) | I_acc(Π_S : F) = max over POVMs M on F of I(X : M) |
| Redundancy | m_δ = smallest fragment size m whose fragment-averaged I_acc ≥ (1 − δ) H(Π_S); R_δ = N / m_δ |
| Agreement score (headline) | 1 − mean over observer pairs of TV(P_a, P_b), where TV(P, Q) = ½ Σ \|P(x) − Q(x)\| |
| Agreement, secondary | Mean pairwise Jensen–Shannon divergence (base 2) |
| Knowledge K | E[P(x_true \| d, O)], averaged over observers |
| Informed consensus C\* | P(every observer has P(x_true \| d, O) ≥ 1 − δ) |

**Redundancy parameters.** The default δ is 0.1. The allowed values are {0.01, 0.05, 0.1, 0.2}, and the headline figure is R₀.₁. A fragment size of m = 0 is never counted. If no m ≤ N reaches the threshold, R_δ is reported as "< 1" (not redundant).

**Accessible information in practice.**
- When the two conditional fragment states are pure with overlap s = \|⟨φ₀\|φ₁⟩\| and equal priors, the optimum has a closed form: I_acc = 1 − H₂((1 + √(1 − s²)) / 2).
- When the two conditional states are pure but the priors are unequal, the optimum is still a projective measurement in the two-dimensional span of the states (Levitin 1995). The code finds it numerically and marks the value exact.
- Otherwise (mixed conditional states, or more than two pointer outcomes), the records layer reports a bracket [lower, upper]:
  - lower is the best of the Helstrom measurement (binary pointer and fragments of at most 8 qubits only) and a computational-basis measurement of the fragment;
  - upper is χ.

  When lower and upper agree to 1e-9, the value is exact. The observer layer (Phase 3) adds each observer's own measurement as a further lower bound.

## 4. Baseline model (the analytic oracle)

S starts in \|+⟩ and the N environment qubits start in \|0⟩. CRy(θ) is applied from S to each environment qubit. Let c = cos(θ/2) and h_k = H₂((1 + c^k) / 2), with h₀ = 0. For a fragment of m qubits:

| Quantity | Closed form |
|---|---|
| Pointer coherence | \|ρ₀₁\| = c^N / 2 |
| Purity | γ(ρ_S) = (1 + c^{2N}) / 2 |
| Entropy | H(ρ_S) = h_N |
| Fragment entropies | H(ρ_F) = h_m, H(ρ_SF) = h_{N−m} |
| Mutual information | I(S:F) = h_N + h_m − h_{N−m} |
| Holevo quantity | χ(Π_S : F) = h_m |
| Accessible information | I_acc(Π_S : F) = 1 − H₂((1 + √(1 − c^{2m})) / 2) |

Section 4 is derived from the fact that the global state is pure and that the conditional environment states are products with overlap c per qubit. The closed forms were checked numerically on 21 Dec 2026.

## 5. Noise channels (Kraus form)

| Channel | Kraus operators | Effect |
|---|---|---|
| Dephasing(p) | K₀ = √(1 − p) I, K₁ = √p Z | ρ₀₁ → (1 − 2p) ρ₀₁ |
| Depolarising(p) | ρ → (1 − p) ρ + p I/2 | |
| Amplitude damping(g) | K₀ = [[1, 0], [0, √(1 − g)]], K₁ = [[0, √g], [0, 0]] | |

Detector readout noise is **not** a quantum channel. It lives in the observer layer as a classical flip probability ε.

**Order of operations (v0.1).** The run starts from the initial product state, applies every coupling in `resolved_couplings()` order (the uniform couplings first, then the explicit ones), and then applies every noise channel in config order, each to its listed qubits in turn. Noisy runs use density matrices and are capped at 12 qubits in total. Noiseless runs stay as state vectors.

**Resource note.** One 12-qubit density matrix is 256 MiB. A gate or channel step briefly holds about three copies, so the peak is roughly 1 GiB. Only the current state is kept: the runner stores per-step metrics, not states.

**Reproducibility.** Equal configs give identical numbers. `result.json` also records the Python and NumPy versions, so the file is byte-identical only on the same software stack. Compare results numerically, not by file hash.

## 6. Fragments and redundancy (records layer)

- **Fragment.** A fragment is any non-empty subset F ⊆ E. The profile at size m is the mean of each quantity over fragments of size m, for m = 1 … N.
- **How the mean is taken.**
  - *Symmetric shortcut.* When the model is permutation-symmetric in E, one representative fragment (E0 … E_{m−1}) is exact. The model counts as symmetric when there are no explicit couplings, every environment qubit has the same uniform coupling, and every noise channel that touches any environment qubit touches all of them.
  - *Exact average.* Otherwise, all C(N, m) subsets are averaged when C(N, m) ≤ `fragment_sample_cap` (default 500).
  - *Sampled average.* Otherwise, `fragment_sample_cap` distinct subsets are drawn without replacement. The generator is seeded from `seed`, and m is folded into the seed. The standard error of the mean is reported.
- **Exactness and error.**
  - A profile row is *exact* only when the average is not a sample and every fragment's I_acc bracket is tight.
  - A sampled row reports its standard error with the finite-population correction √((M − n)/(M − 1)), where M = C(N, m).
  - R_δ from any non-exact row is marked as an estimate.
- **Pointer entropy.** H(Π_S) is the Shannon entropy of the pointer-outcome distribution p_x = Tr(⟨x\|ρ_S\|x⟩).
- **Redundancy.** m_δ is the smallest m whose mean **lower bound** of I_acc is at least (1 − δ) H(Π_S). The lower bound is used because it is conservative, and it equals I_acc wherever I_acc is exact. R_δ = N / m_δ.
  - If no m reaches the threshold, R_δ is None ("not redundant").
  - If H(Π_S) = 0 (for example, S starts in \|0⟩), R_δ is undefined (None), because there is no pointer information to spread.
- **Computing entropies.** For a pure global state, H(A) = H(complement of A), so each entropy is computed on the smaller side. Mixed global states have no such shortcut; they are limited to 12 qubits by the density-matrix cap.
