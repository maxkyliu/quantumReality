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

## 7. Observers (observer layer)

Code: `src/qreality/observers/`. Experiment 8 is in `experiments/consensus.py`.

- **Measurement.** Observer o measures each qubit of its fragment F_o along the axis at angle φ_o in the X–Z plane: φ = 0 is Z (the pointer basis) and φ = π/2 is X. Outcome 1 is the −axis direction. Each bit is then flipped independently with probability ε_o (readout error). The system register is measured in the pointer basis, which gives the true value x.
- **Joint sampling (D4).** Fragments are disjoint, so these readings are one joint measurement of the global state. The table P(x, d₁, …, d_k) comes from the Born rule: rotate each measured axis onto Z, take the diagonal, sum out unread qubits, then apply the bit flips. Each trial draws x and every record from this table together, seeded with `default_rng([seed, 101])`.
- **Observation time.** An observer may read at `observe_at_step` only if no later step acts on its fragment. A later coupling or noise channel touching any fragment qubit counts. Under that rule the local measurement commutes with every later operation, so the joint table of the final state is exact. Reading a fragment that is still changing is rejected, pending delayed-access scheduling (Experiment 4).
- **Likelihood (D5).** P(d | x) = P(x, d) / P(x) = Tr[M_d ρ_{F|x}], where M_d is the noisy measurement operator. When P(x) = 0 the likelihood is uniform over records, so an impossible pointer value carries no evidence.
- **Posterior.** P_o(x | d) ∝ prior_o(x) P(d | x). The prior is uniform unless the config gives one. A record that the observer's own prior rules out keeps the prior; such a record never occurs in expectations.
- **Metrics, per joint outcome.** Each is then averaged with weight P, exactly when the table has at most 2²⁰ entries:
  - Agreement: 1 − mean pairwise TV. This is the headline metric.
  - JSD: mean pairwise Jensen–Shannon divergence, in bits.
  - K: the mean over observers of P_o(x | d_o).
  - C*: 1 if every P_o(x | d_o) ≥ 1 − δ, else 0.
  - Knowing fraction: the share of observers with P_o(x | d_o) ≥ 1 − δ.
  - MAP agreement: 1 if every observer's most probable value is the same, else 0.

  The pairwise metrics need at least two observers; otherwise they are None. Trials report sample means with 95% percentile-bootstrap intervals: 1000 resamples, seeded with `[seed, 202]`.
- **Observer status.** For each observer, p_knows = P(P_o(x | d_o) ≥ 1 − δ). Each observer's (x, d_o) marginal is small, so this is always computed exactly. The observer **knows the state** when p_knows ≥ 1 − δ; otherwise it is **uncertain**.
- **Stage readings (Experiment 8).** Each stage gets one label:
  - Informed consensus: C* ≥ 1 − δ.
  - Consensus in ignorance: no observer knows, and agreement ≥ 1 − δ.
  - Ignorance: no observer knows, and agreement is below 1 − δ.
  - Private knowledge: exactly one observer knows.
  - Partial consensus: any other case.
- **Physical state.** Observer computations never modify the physical state. Every operation returns new arrays, and a test checks the state's hash.
- **Limits and numerics.**
  - A run may have at most 50 000 trials. Metrics use every trial, while the evidence log keeps only the first 1000.
  - The bootstrap is drawn in chunks of 100 resamples, so memory stays bounded.
  - Joint-table entries below 1e-13 are floating-point residue and are set to 0, so an impossible x cannot gain a likelihood from roundoff.
  - MAP sets include ties within 1e-12.
  - Experiment 8 is limited to 20 qubits, so its stage metrics stay exact.

## 8. Delayed access and filtering (Experiments 4 and 5)

Code: `observers/schedule.py`, `observers/filtering.py`, `config/filters.py`.

- **Record time.** An observer reads its fragment at its record time. By default this is the last step that acts on the fragment (0 if no step does). `observe_at_step` can move it later, but never before a later step that still acts on the fragment. From the record time on, the record exists and no longer changes.
- **Delivery time.** The delivery time is the record time plus `delivery_delay`, a classical latency measured in steps (at most 1000). The quantum state does not wait for delivery. Only the observer's knowledge does.
- **Timeline.** The timeline runs over t = 0 … max(last physical step, last delivery). Physical steps advance with t, and after the last one the state stays fixed. At each t:
  - **available_o(t):** the K that observer o would have if it read its fragment in the state after step min(t, last). The pointer value is measured at the same time, using o's own prior. This is what the physics offers.
  - **belief_o(t):** E[P_o(x | d_o)] once the record has been delivered. Before that it is E[prior_o(x)] = Σ_x P(x) prior_o(x), so the observer holds its prior.
  - **Group agreement, K and C\*:** computed exactly from the joint table, using each delivered observer's posterior and each undelivered observer's prior. When the table is too large to enumerate, these are None.
- **Filters.** A filter declares one condition on one observer:
  - `record`: the record equals a given bit string, in fragment order;
  - `map`: a given pointer value is in the observer's MAP set (ties within 1e-12 count);
  - `confident`: the observer's largest posterior is at least 1 − δ.

  Each filter reports:
  - the exact selection rate P(selected);
  - the kept and excluded counts over the run's trials (the excluded count is the proposal's negative control);
  - the full against the conditional pointer distribution;
  - the full against the conditional agreement, K and C\*. The conditional values are None when nothing is selected.
- **What filters leave unchanged.** A filter only selects. The physical state and every unfiltered result (exact metrics, trials, timeline) are identical with and without filters, and tests check this. When a conditional distribution differs from the full one, that is a selection effect, not a change in the process.
- **Two different truths in the timeline.**
  - `available` is K about the pointer value *at time t*, read from the fragment at t.
  - `belief` and the group measures are about the *final* pointer value, the same truth the trials use.

  The two differ when something acts on S after a record is complete. For example, amplitude damping on S makes `available` read 1 at the record time while the delivered belief stays below 1. That gap is real: the record is accurate about S as it was, not as it ends up. A fragment that no step ever touches has record time 0. Its record exists from the start but carries no information.
- **Cost.** Sweeps and Experiment 8 skip the timeline (`analyse_timeline=False`), because it costs one joint table per observer per step.

## 9. Feedback (Experiment 6, FR-09)

Feedback is the only path from the observer layer back to the physical state. It happens once, at t = (last step index) + 1, through `observers/feedback.py`.

- **Instrument.** The acting observer measures its fragment in its basis (Ry(−φ) on each qubit, then Z). For each true outcome d′ the fragment collapses (Π_d′); the detector reports d with P(d | d′) = Π_bits (1 − ε or ε).
- **Conditional system states.** σ_d = Σ_d′ P(d | d′) Tr_{S̄}[Π_d′ ρ Π_d′], computed exactly from ρ_{S∪F}. tr σ_d = P(d), and Σ_d σ_d = ρ_S: measuring F alone never changes ρ_S (no-signalling).
- **Policy.** The posterior P(x | d) uses the observer's prior and likelihood, as in §7.
  - *Closed loop:* x̂ is the MAP value; ties within 1e-12 take the lowest value, and the log says so. The action is `rules[x̂]`, or `default_action` when x̂ has no rule. With `confident_only`, records whose largest posterior is below 1 − δ also get `default_action`.
  - *Open loop:* `open_action` for every record, the control for Experiment 6.
- **Actions.** A fixed set of single-qubit channels on the target system qubit:
  - identity, flip (X) and phase_flip (Z);
  - reset_zero and reset_plus, with K_i = |ψ⟩⟨i| (re-preparation).
- **Result.** ρ_S′ = Σ_d 𝓔_{a(d)}(σ_d). Success is ⟨goal| ρ_S′ |goal⟩.
- **Log.** One row per record with P(d) > 10⁻¹³, keeping the layers separate:
  - *belief:* the posterior row;
  - *decision:* the trigger and the action;
  - *intervention:* the channel and SHA-256 fingerprints (12 hex digits, rounded to 10⁻¹⁰) of the normalised σ_d before and after.

  The fingerprints differ only where a non-identity channel changed the state.
- **Invariants (tested).**
  - An identity policy leaves ρ_S exactly unchanged, for any coupling, basis, readout noise and environmental noise.
  - The physical, records and observer sections are identical with and without feedback.
- **Oracle.** S in |+⟩, CRy(θ) couplings, and a Z-basis observer of m qubits with no readout noise. The MAP guess fails only when x = 1 and every bit reads 0, so the closed-loop correction {0: identity, 1: flip} succeeds with probability 1 − ½ cos^{2m}(θ/2). Because S starts in |+⟩ (both pointer values equally likely), any blind unitary (identity, X or Z) succeeds with ½. For other starting states a blind action succeeds with P(x = goal) or 1 − P(x = goal). A blind reset reaches its goal with probability 1, but discards the state.
- **Cost.** Pure states stay vectors: O(2ⁿ · 2^{n_s}) work for the instrument. Mixed states use ρ_{S∪F}, which the density cap already bounds. The log lists the 256 most probable records; the rest are still applied, and their count and total probability are reported.
- **Hashes.** An unset `feedback` block is left out of the canonical config, so configs without feedback keep the hash they had before sprint 7.
- **Scope.** The posterior-based analyses (records, observers, timeline, filters) describe the state *before* feedback.
