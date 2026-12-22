# Implementation Plan: Emergence of Reality Simulator

Source: `Emergence_of_Reality_Research_Project_Proposal.docx` (v1.0, 21 Dec 2026)
Plan version: 1.0, 21 Dec 2026
Target: the MVP described in §15 of the proposal, delivered through Phases 0–5 (§10).

---

## 1. What we are building

A local Python package plus a Streamlit app. It simulates a system qubit S coupled to N environment qubits, measures decoherence and redundant environmental records (Quantum Darwinism), runs observers that sample fragments and update Bayesian beliefs, and offers an optional closed loop where observer decisions trigger explicit, logged control operations.

The whole design rests on one rule from the proposal: **keep three layers apart**, everywhere from the code to the UI.

| Layer | What it holds | Code package |
|---|---|---|
| 1. Physical | state vectors and density matrices, dynamics | `qreality.physics` |
| 2. Records | correlations physically held in environment fragments | `qreality.information` |
| 3. Observer | measurement records, posteriors, decisions | `qreality.observers` |

Nothing in layer 3 may write to layer 1 except through `feedback.apply_action()`, which takes an explicit, logged channel.

### MVP scope (from §15)
- 1 system qubit and 1–12 environment qubits
- 3 configurable observers
- Ideal and partial controlled interactions, plus optional dephasing, depolarising and readout noise
- Fragment mutual-information profiles, Holevo χ, and a redundancy estimate
- Bayesian posteriors and agreement metrics
- Three built-in scenarios: (1) no interaction, (2) ideal redundant records, (3) partial or noisy records with observers on different fragments
- CSV/JSON/PNG/SVG export and a reproducibility report

### Out of scope for the MVP
Running on real hardware, continuous-variable models, master equations (QuTiP comes later), observer communication networks, and any claim about consciousness (proposal §4 and §13).

---

## 2. Key technical decisions

| # | Decision | Rationale |
|---|---|---|
| D1 | **Own NumPy core is the reference engine.** Qiskit Aer is an optional backend used only for cross-checks. | The proposal asks for small reference implementations that frameworks can be checked against (§7). At 13 qubits the statevector has 8192 amplitudes and the full density matrix is about 1 GB, so plain NumPy handles it, needs no heavy dependency, and keeps the math visible. |
| D2 | **Pure-state first, density matrix on demand.** Noiseless runs stay as statevectors, and reduced states come from reshaping and contracting. Noisy runs switch to density matrices. | This keeps the 12-environment-qubit MVP fast. The full 13-qubit density matrix is only built when noise needs it. |
| D3 | **The partial interaction is controlled-Ry(θ)** from S to each environment qubit, so θ=π is an ideal CNOT and θ=0 is no coupling. θ can be set per qubit. | One continuous "interaction strength" knob covers all three scenarios and gives analytic checks (§4). |
| D4 | **Observers sample jointly from the Born rule.** In each trial, every observer's fragment measurement and a final pointer-basis measurement of S are drawn from one joint distribution over the global state. | Observers then stay consistent with each other and with the "ground truth" outcome, with no hidden classical shortcut. In the MVP, observers' fragments must not overlap (validated). |
| D5 | **Likelihoods come from conditional fragment states** ρ_F\|x, worked out from the physical model and not hard-coded. | This puts the negative controls in the physics: an observer measuring X on CNOT records gets no information. |
| D6 | **Configuration uses Pydantic v2 models** serialised to YAML/JSON. The SHA-256 of the canonical JSON is the config hash. | Covers FR-10 and reproducibility, with validation at the system boundary. |
| D7 | **One `numpy.random.Generator` per run**, seeded from the config, with child streams spawned per observer and trial. | Runs are reproducible bit-for-bit. |
| D8 | **Logarithms are base 2** throughout, and information is reported in bits. | Matches proposal §8. |

### Decisions settled on 21 Dec 2026 (formerly the Phase 0 open questions)

| Parameter | Decision |
|---|---|
| Default δ | 0.1 |
| Allowed δ values | 0.01, 0.05, 0.1, 0.2 (the schema validates against this list) |
| Headline redundancy | R₀.₁ |
| Primary information measure | Accessible classical information about the pointer observable, I_acc(Π_S : F) |
| Secondary information measure | Quantum mutual information I(S:F) |
| Main agreement metric | Mean pairwise total variation distance (TV) between posteriors |
| Agreement score | 1 − mean TV |
| Secondary agreement metric | Jensen–Shannon divergence |
| MVP system size | 1 qubit |
| Future system size | Several system qubits |
| Architecture | Built for several system qubits; only the MVP UI limits it to 1 |

**Consequences for the code:**
- `SystemConfig.n_qubits` accepts any value ≥ 1. The pointer observable is a projective measurement over all system qubits jointly. Every function in `physics`, `information` and `observers` takes qubit index lists, never a hard-coded qubit 0. The value 1 is enforced only by a UI-level validator (`ui_limits.max_system_qubits = 1`).
- Tests include at least one 2-system-qubit case for the partial trace, I(S:F) and the posterior, so the multi-qubit path stays covered from the start.
- **Agreement must not be shown alone.** In the spike (see §10), 1 − mean TV scores observers who are all ignorant as perfect agreement. Every agreement figure therefore appears next to two knowledge measures:
  - **K**, the mean posterior probability on the true pointer value;
  - **C\***, informed consensus: the probability that every observer's posterior on the true value is at least 1 − δ.

  The headline metric stays as decided. K and C\* are companions that make it readable.

---

## 3. Repository layout

```
quantumReality/
├── pyproject.toml              # hatch/uv, Python ≥3.11, extras: [ui], [qiskit], [dev]
├── README.md
├── docs/
│   ├── spec/                   # D1 research specification (Phase 0)
│   │   ├── definitions.md      # equations, terminology, δ threshold, basis conventions
│   │   ├── experiments.md      # protocols for Exp 1–7
│   │   └── reference_results.md
│   ├── architecture.md
│   └── validation.md
├── src/qreality/
│   ├── config/                 # Layer 0: schema
│   │   ├── schema.py           # ExperimentConfig, SystemConfig, InteractionConfig, NoiseConfig, ObserverConfig, PolicyConfig
│   │   └── io.py               # load/save YAML/JSON, canonical hash
│   ├── physics/                # Layer 1
│   │   ├── states.py           # basis/product states, |+⟩, statevector↔density
│   │   ├── gates.py            # 1q rotations, CRy, CNOT, embedding into n qubits
│   │   ├── circuit.py          # stepwise circuit execution, time series
│   │   ├── channels.py         # Kraus: dephasing, depolarising, amplitude damping
│   │   ├── partial_trace.py    # pure & mixed partial trace, reduced states
│   │   └── backends/           # numpy (default), qiskit_aer (optional cross-check)
│   ├── information/            # Layer 2
│   │   ├── entropy.py          # von Neumann, binary entropy
│   │   ├── coherence.py        # purity, |ρ01|, l1-coherence
│   │   ├── mutual_info.py      # I(S:F), fragment profiles (exact / sampled subsets)
│   │   ├── holevo.py           # χ(Π_S : F) for pointer observable
│   │   └── redundancy.py       # m_δ, R_δ, plateau detection
│   ├── observers/              # Layer 3
│   │   ├── measurement.py      # basis rotations, joint Born sampling, readout noise
│   │   ├── likelihood.py       # P(d|x,O) from ρ_F|x
│   │   ├── inference.py        # Bayesian posterior updates, evidence log
│   │   ├── schedule.py         # delayed delivery (record time vs receipt time)
│   │   ├── agreement.py        # TVD, JSD, MAP agreement, accuracy
│   │   ├── filtering.py        # post-selection with selection-rate reporting
│   │   └── feedback.py         # policies → explicit channels, action log
│   ├── experiments/
│   │   ├── runner.py           # run(config) -> RunResult (physics/records/observer sections)
│   │   ├── sweeps.py           # parameter sweeps (θ, N, noise, access)
│   │   ├── library/            # exp1_decoherence.yaml … exp7_noise.yaml, mvp_scenario_{1,2,3}.yaml
│   │   └── report.py           # reproducibility report (Markdown/HTML)
│   ├── export/                 # CSV/JSON datasets, PNG/SVG figures
│   └── viz/                    # Plotly/Matplotlib figure builders (UI-agnostic)
├── app/
│   └── streamlit_app.py        # pages: Builder, Run, Physical, Records, Observers, Feedback, Export, Explain
└── tests/
    ├── unit/                   # per-module
    ├── analytic/               # closed-form reference checks (§4 below)
    ├── negative_controls/      # §12 negative controls
    ├── integration/            # config → run → export round trips
    └── crosscheck/             # numpy vs qiskit-aer (marked, optional)
```

`RunResult` has three separate sections, `physical`, `records` and `observer`, each with its own provenance (seed, config hash, package version). Every UI panel reads from exactly one section, which covers success criterion (f).

---

## 4. Analytic reference results (test oracle)

Model: S starts in |+⟩, N environment qubits start in |0⟩, and CRy(θ) is applied from S to each environment qubit. Let c = cos(θ/2) and h_k = H₂((1 + c^k)/2), with h₀ = 0. These formulas were checked numerically before this plan was written.

| Quantity | Closed form |
|---|---|
| Coherence | \|ρ₀₁\| = c^N / 2 |
| Purity | γ = (1 + c^{2N}) / 2 |
| Entropy | H(S) = h_N |
| Fragment of size m | H(F) = h_m, H(SF) = h_{N−m} (global state is pure) |
| Mutual information | I(S:F) = h_N + h_m − h_{N−m} |
| Holevo (pointer observable) | χ(Π_S : F) = h_m (conditional fragment states are pure) |
| Accessible information (primary measure) | I_acc(Π_S : F) = 1 − H₂((1 + √(1 − c^{2m}))/2): the optimal measurement for two equiprobable pure states with overlap c^m |
| Redundancy | m_δ is the smallest m with I_acc ≥ (1 − δ)·H(Π_S), and R_δ = N / m_δ |
| Ideal CNOT (θ=π) | I(S:F) = 1 bit for 1 ≤ m < N and 2 bits at m = N; χ = 1 bit for every m ≥ 1 (classical plateau) |
| No coupling (θ=0) | every information quantity is 0, γ = 1, \|ρ₀₁\| = ½ |

More oracles:
- The partial trace of a Bell state gives I/2. The entropy of a maximally mixed d-dimensional state is log₂ d.
- A dephasing channel with probability p scales ρ₀₁ by (1 − 2p).
- An observer measuring Z on k CNOT records with readout flip probability ε has the posterior from a binomial likelihood, so the MAP-correct probability has a closed form.
- An observer measuring X on ideal CNOT records gets a uniform posterior: P(d|0) = P(d|1).

---

## 5. Phased roadmap

Each phase works test-first, red then green then refactor, with at least 80% coverage per package, and finishes with a code review before moving on. Durations follow proposal §10.

### Phase 0: Scientific specification (1–2 weeks) → D1
- [ ] Write `docs/spec/definitions.md`: the formulas in §8 of the proposal, conventions (qubit order, endianness, log base, pointer basis = Z), the redundancy definition, and the default δ = 0.1.
- [ ] Choose the redundancy estimator: use the Holevo-based R_δ as the primary measure and report the MI-based one alongside it. The plan records the reason: MI counts quantum correlations that observers cannot access (proposal §13, metric risk).
- [x] Write `experiments.md` (done in sprint 8 as `docs/experiments.md`) with one protocol per experiment, covering every field listed in proposal §12: initial state, circuit, partition, noise, measurement, repetitions, metrics, selection, and uncertainty.
- [ ] Freeze the analytic oracles in §4 as `reference_results.md`, with numerical values for N ∈ {1, 4, 8, 12} and θ ∈ {0, π/4, π/2, π}.
- [ ] Draft the Pydantic schema and three example YAML scenarios.
- **Exit:** a reviewer signs off on the spec, and the schema validates the example configs.

### Phase 1: Quantum core (2–3 weeks) → D2, part 1
- [x] Project scaffolding: `pyproject.toml`, ruff, mypy (strict for `physics` and `information`), pytest, coverage, pre-commit, and GitHub Actions CI.
- [x] `physics`: states, gates (CRy, CNOT, rotations), stepwise circuit execution, statevector and density-matrix evolution, Kraus channels, pure and mixed partial trace.
- [x] `information.entropy` and `information.coherence`.
- [x] CLI: `qreality run config.yaml --out results/` writes JSON and CSV.
- [x] Experiment 1 (baseline decoherence): sweep θ and N, then plot \|ρ₀₁\|, γ and H(S).
- **Exit:** all §4 single-system oracles pass to 1e-10, and the Experiment 1 curves match the closed forms.
- **Status, 21 Dec 2026: Phase 1 complete.** The exit criterion is met. `tests/unit/test_sweeps.py` checks all 65 Experiment 1 points (N ∈ {1, 2, 4, 8, 12}, 13 θ values) against the closed forms to 1e-10. The run and sweep commands are `qreality run CONFIG` and `qreality sweep SPEC --plot`. Noise channels are applied after all couplings. Sweeps use dotted config paths (`interaction.uniform_theta`) and work for any parameter, so Experiments 3 and 7 can reuse them.
- **Open constraint: density-matrix cap.** The density-matrix path is capped at 12 qubits in total (`MAX_DENSITY_QUBITS`), so a noisy run can have at most 11 environment qubits, while the MVP UI allows 12. Either lower the UI limit for noisy configs, or add quantum-trajectory sampling (statevector plus random Kraus jumps) in Phase 5 as §7 already proposes.

### Phase 2: Quantum Darwinism analysis (2–3 weeks) → D2, part 2
- [x] Fragment partitioning: the exact average over all C(N,m) subsets when C(N,m) ≤ 500, otherwise a seeded random sample with a reported standard error. Exploit symmetry where the model is permutation-invariant.
- [x] `accessible_info.py` (the primary measure):
  - Exact value when the two conditional fragment states are pure.
  - For mixed conditional states (noise), report a bracket. The lower bound is the best of the Helstrom measurement and the observer's actual local measurement; the upper bound is the Holevo χ. Both ends of the bracket are shown in charts.
- [x] `mutual_info` (secondary measure), `holevo`, and `redundancy` (m_δ and R_δ for δ ∈ {0.01, 0.05, 0.1, 0.2}, headline R₀.₁, plateau detection).
- [x] Experiment 2 (redundant records): partial-information plots of I and χ against fragment fraction m/N for several θ values.
- [x] Export: CSV/JSON datasets and PNG/SVG figures through `export/`.
- [ ] Optional cross-check against Qiskit Aer (`tests/crosscheck`, skipped if Qiskit is not installed).
- **Exit:** I(S:F) and χ match §4 for all m, the ideal CNOT shows the 1-bit plateau with R_δ = N, and exports round-trip.
- **Status, 21 Dec 2026: Phase 2 complete except the optional Qiskit cross-check.** The exit criterion is met: I(S:F), χ and I_acc match the closed forms to 1e-9 for every m, for N ∈ {1, 4, 8} and six θ values. The ideal-copy plateau gives R₀.₁ = N, and results round-trip through JSON.
  - **Code layout.** The measures live in `information/classical.py`, `fragments.py` and `redundancy.py`, not separate `accessible_info.py`/`holevo.py` files.
  - **Bracket lower bound.** In the records layer the lower bound is the best of the Helstrom measurement (fragments of at most 8 qubits) and a computational-basis measurement. Observers' own measurements join in Phase 3.
  - **Plateau detection** is visible in the Experiment 2 figure but is not yet a separate metric.
  - **Schema addition.** `environment.initial_state` can now list one label per qubit. The parity negative control needs this, and so will Experiment 8.
  - **Cost.** Experiment 2 (N = 8, five couplings) runs in about 1 s through `qreality sweep …/exp2_redundant_records.yaml --plot`.

### Phase 3: Observer layer (2–3 weeks) → D3
- [x] `ObserverConfig`: fragment indices, measurement basis (Z, X, or an arbitrary Bloch angle), readout ε, observation time, prior, and inference method.
- [x] Joint Born-rule sampling across all observers plus the final S outcome (decision D4), with validation that fragments do not overlap.
- [x] Likelihoods from ρ_F\|x (decision D5), Bayesian posterior, and an evidence log that records which records were used and when.
- [x] Agreement: the headline score 1 − mean pairwise TV, mean pairwise JSD as the secondary metric, the knowledge measures K and C\*, and the MAP agreement rate. Exact expectations are used where the joint distribution can be enumerated; otherwise bootstrap confidence intervals over trials.
- [x] Experiment 8, Observer Consensus Formation (§11), including its staged-spreading circuit builder.
- [x] `schedule.py`: record creation time t_rec and delivery time t_rec + delay (Experiment 4). The belief timeline is plotted against both.
- [x] `filtering.py`: post-selection with selection rate and conditional against full distributions (Experiment 5).
- [x] Experiment 3 (observer access), Experiment 4 (delayed access), Experiment 5 (filtering).
- [x] **Negative-control tests (proposal §12):**
  - An observer with no fragments, or with uncorrelated ones, keeps posterior = prior, whatever other observers learn.
  - An X-basis observer on CNOT records gets a uniform posterior.
  - Every filter reports how many runs it excluded.
  - Observer computations never modify the physical state (checked by hashing state arrays before and after).
- **Exit:** the binomial posterior oracle passes, every negative control passes, and Experiments 3–5 reproduce with fixed seeds.
- **Status, 21 Dec 2026 (sprint 4).** Done:
  - **Observer layer:** joint Born-rule sampling, likelihoods taken from the physics, Bayesian posteriors, the evidence log, and every metric (exact, plus trials with bootstrap CIs).
  - **Checks:** the binomial posterior oracle passes to 1e-10, and all observer-side negative controls pass:
    - no fragment or an uncorrelated fragment keeps the prior;
    - an X-basis observer on CNOT records ends with a uniform posterior;
    - readout error ε = 1/2 erases the records;
    - the physical state's hash is unchanged.
  - **Experiment 8** reproduces the stage table exactly. H1 (C* is monotone in R₀.₁) and H2 (parity gives |ρ₀₁| = 0 with C* = 0) are tests.
  - **Experiment 3** is runnable as `qreality sweep …/exp3_observer_access.yaml --plot`.
  - **New CLI and data:** `qreality consensus`; `run` now writes `observers.csv` and `trials.csv`; sweeps can address list elements such as `observers.0.basis_angle`.
  - **Sprint 5:** `schedule.py` with Experiment 4, and `filtering.py` with Experiment 5 and its excluded-run control.
  - **Observation-time rule:** `observe_at_step` is accepted only when the fragment stops changing by then. Reading earlier needs scheduling.
- **Status, 21 Dec 2026 (sprint 5): Phase 3 complete.** The exit criterion is met:
  - The binomial posterior oracle passes.
  - Every negative control passes, including "every filter reports how many runs it excluded".
  - Experiments 3–5 produce byte-identical CSVs on reruns with fixed seeds.
  - **Experiment 4.** Each observer's record time (when its fragment stops changing) is kept apart from its delivery time (plus `delivery_delay`). With delays of 0, 2 and 4 steps, the delivered-belief timeline reproduces the Experiment 8 stage sequence from latency alone, while the physics is unchanged. `run --plot` draws the timeline.
  - **Experiment 5.** Declared filters (`record`, `map`, `confident`) report the exact selection rate, kept and excluded trials, and full against conditional distributions. In `exp5_filtering.yaml`, "B says 1" moves P(x) from 0.5/0.5 to 0/1 at a selection rate of 0.375, with the process unchanged.
  - **Change of default.** Observers now read when their record is complete, not at the final step. This is physically identical under the commutation rule.
  - **CI fix.** CI type-checked against newer numpy stubs on Python 3.11. The affected lines are now typed robustly and checked locally under 3.11.

### Phase 4: Visual research UI (2–3 weeks) → D4
- [x] The Streamlit app reads only from `RunResult`, with no physics inside the UI (`src/qreality/ui`; only `app`, `state` and the `view_*` modules import Streamlit).
- [x] Pages:
  - **Builder**: a form for the §15 knobs (θ, N, initial state, noise channel and qubits, up to three observers with block, basis, readout error and delivery delay), plus YAML import and export. Configs the form cannot express (staged couplings, priors, filters) open as YAML only, so no setting is dropped silently.
  - **Run**: seed and trials in the Builder; Run in the sidebar, with a warning when the shown result is stale.
  - **Physical**: \|ρ₀₁\|, purity and H per step, a density-matrix heat map at any step, the Bloch vector.
  - **Records**: the I_acc bracket, χ and I(S:F) against fragment size, the (1 − δ)·H threshold and R₀.₁.
  - **Observers**: per-observer K and P(knows), posterior spread, the evidence log, agreement, K and C*, the delayed-access timeline and filter reports.
  - **Export**: downloads, plus the full bundle written to a folder.
  - **Explain** (FR-11): equations and interpretation for each layer.
- [x] A visible layer badge on every panel ("Physical model", "Environmental records", "Observer inference"), with the idealisation (ideal, partial, noisy) shown next to the current config.
- [x] Load the four ready-made scenarios (the three MVP scenarios plus Experiment 8, Consensus Formation) with one click. A **Consensus** page shows the stage table, agreement and K together, and C* plotted against R₀.₁.
- [x] Reproducibility report: config, hash, seed, versions and metrics as Markdown/HTML. Figures come from each chart's PNG button and from `qreality run --plot`.
- [x] E2E smoke test with Streamlit `AppTest`: load each scenario, run it, check the key metrics and that the export files exist.
- **Exit:** met. `test_success_statement_changing_knobs_updates_results` changes θ, N, observer access and noise, reruns, and checks that decoherence, redundancy and consensus all move.

**Sprint 6 status (2026-12-21).** Phase 4 is complete. Launch with `qreality ui` (bound to 127.0.0.1). Deviations from the original wording: the Builder is a hand-made form for the success-statement knobs rather than one generated from the whole schema (generated forms for nested models were unreadable), with YAML as the escape hatch. Step-through is a step slider on the Physical page rather than a separate Run page. CI now installs the `ui` extra.

### Phase 5: Feedback, noise and validation (2–4 weeks) → D5–D8
- [x] `feedback.py`: a policy maps the posterior or record to an action from a fixed set, such as {I, X_S, Z_S, re-prepare S}. Each action is a Kraus channel, applied through a quantum instrument (the measured fragment collapses to the observed outcome before the action). Every step is logged as (t, observer, trigger, action, ρ before and after hashes).
- [x] Experiment 6: open loop against closed loop, with physical interventions, filtering and belief updates logged separately.
- [x] Experiment 7: dephasing, depolarising and readout noise, and how redundancy and agreement survive as noise increases. Environmental noise (a physical channel) is kept separate from detector noise (in the observer layer).
- [x] An invariant test that probabilities only change when an explicit channel is in the log.
- [x] Full experiment library (Experiments 1–7 as YAML) with expected-result checks in CI.
- [x] Documentation: architecture, installation, API (mkdocs plus mkdocstrings), equations, validation and limitations.
- [x] Research report D8, separating reproduced theory, simulation observations and open questions.
- **Exit:** all success criteria (a)–(f) from proposal §5 are demonstrated and traced in `docs/validation.md`.

**Sprint 7 status (2026-12-21).** Feedback mode (FR-09) and Experiment 6 are done; see `docs/spec/definitions.md` §9.
- **Instrument:** the fragment collapses per outcome, the detector adds readout flips, and the policy chooses one of five explicit channels on a system qubit.
- **Log:** one exact log row per possible record, keeping belief, decision and intervention apart, with hashes of ρ_S before and after.
- **Invariants:** a property test checks that an identity policy leaves ρ_S exactly unchanged, and a separate test checks that feedback never alters the earlier layers.
- **Oracle:** closed-loop success is 1 − ½cos^{2m}(θ/2), against ½ for any blind unitary.
- **Experiment 6:**
  - `exp6_feedback.yaml` takes P(x = 0) from 0.5 to 0.935.
  - `sweeps/exp6_feedback_sweep.yaml` plots open against closed loop. Closed-loop purity dips at intermediate coupling, then returns to 1 as A's record improves, while open-loop purity decays to ½.
  - The UI has a Feedback page and a fifth ready-made scenario.

**Sprint 8 status (2026-12-21). Phase 5 complete; the exit criterion is met.** Criteria (a)–(f) and the §12 negative controls are traced to named tests in `docs/validation.md`.
- **Experiment 7:** `sweeps/exp7_noise_robustness.yaml` crosses three environmental channels with p ∈ [0, 1] and readout error ε on all observers. Sweeps gained `linked` paths, so one value can drive several parameters, and a `robustness` figure.
  - Closed forms checked: dephasing leaves Z records intact; depolarising acts as BSC(p/2) on each record; amplitude damping acts as a Z-channel.
  - Readout error never changes R_δ. Environment noise never changes ρ_S.
  - Observers cannot tell depolarising p from readout error p/2: their statistics are identical, while R_δ differs (2 against 6).
- **Library checks:** `experiments/expected_results.yaml` holds 77 checks over all 14 library files: 62 closed-form oracles and 15 pinned regressions. `qreality verify` runs them, and CI runs both `pytest` and `qreality verify`.
- **Reproducibility:** every library run repeats exactly, and two processes write byte-identical `result.json`.
- **Docs:** an mkdocs site (Material and mkdocstrings) covers installation, architecture, the library with per-experiment protocols, equations, API, validation and limitations. CI builds it with `--strict`.
- **D8 report:** `docs/report/d8_report.md` labels every finding as reproduced theory (T) or simulation observation (O) and lists open questions. `docs/report/make_figures.sh` regenerates its figures.
- **Still open:** the Qiskit Aer cross-check, quantum trajectories for more than 11 noisy environment qubits, and the licence (§8).

**Overall:** about 11–18 weeks for one developer including Phase 0. The proposal's 8–13 weeks covers Phases 1–5.

---

## 6. Traceability: requirements → phase → verification

| Req | Phase | Verified by |
|---|---|---|
| FR-01 Model builder | 0, 4 | schema tests, UI AppTest |
| FR-02 Dynamics | 1, 5 | analytic oracles, channel tests |
| FR-03 State inspection | 1, 4 | unit tests, Physical page |
| FR-04 Fragments | 2 | MI and χ oracles, subset sampling tests |
| FR-05 Information metrics | 1, 2 | entropy, MI and Holevo oracles |
| FR-06 Observer profiles | 3 | config validation, sampling tests |
| FR-07 Belief tracking | 3 | binomial posterior oracle, evidence log tests |
| FR-08 Agreement | 3 | TVD/JSD unit tests, Experiment 3 |
| FR-09 Feedback | 5 | action-log invariant, Experiment 6 |
| FR-10 Experiment management | 1–4 | export round-trip, hash stability |
| FR-11 Explanations | 4 | Explain page content review |
| Success criterion (a) | 1–2 | `tests/analytic` |
| Success criterion (b) | 1 | Experiment 1 |
| Success criterion (c) | 2 | Experiment 2 plateau |
| Success criterion (d) | 3 | Experiments 3 and 7 |
| Success criterion (e) | all | seed and hash reruns are bitwise equal |
| Success criterion (f) | all | `RunResult` sections, UI layer badges |
| RQ7 Emergent objectivity | 2–3, 5 | Experiment 8, the C\*-against-R_δ threshold test, and the parity and basis negative controls |

---

## 7. Risks and mitigations specific to the implementation

| Risk | Mitigation |
|---|---|
| A 12-qubit environment with noise needs a density matrix of about 1 GB | Keep noiseless runs as statevectors. For noisy runs with N > 10, use quantum-trajectory sampling (statevector plus random Kraus), and warn in the UI when memory would exceed a set limit. |
| Too many fragment subsets (C(12,6) = 924 per size) | Exact average up to a cap, seeded sampling beyond it, and a symmetry shortcut for uniform θ. |
| Accessible information is hard in general | The MVP reports the Holevo bound for the pointer observable plus the classical mutual information for the observer's actual measurement. True accessible-information optimisation is deferred. |
| Overlapping observer fragments with different bases do not commute | The MVP rejects them in validation. A later version could support sequential measurement with explicit back-action. |
| Readers mistake belief change for physical change | Layer badges, separate panels, and the action-log invariant test. |
| Streamlit limits | Physics stays out of the UI layer, so the UI can be swapped later without changing the core (proposal §7). |

---

## 8. Open questions to settle in Phase 0
δ, the headline measures, the agreement metric and the system size were settled on 21 Dec 2026 (see §2). Still open:
1. Inference methods beyond exact Bayes: is a likelihood-ratio or threshold observer needed in the MVP?
2. Licence and publication target for the code and the D8 report.
3. The C\* confidence threshold: tie it to δ (1 − δ), or make it a separate parameter?

---

## 9. First sprint (week 1–2) checklist
- [x] `git init`, scaffolding, CI, pre-commit
- [x] `docs/spec/definitions.md` and `reference_results.md` (oracle values)
- [x] Pydantic schema plus the 3 MVP scenario YAMLs
- [x] Failing analytic tests for coherence, purity and H(S) (the red stage)
- [x] `states`, `gates`, `partial_trace`, `entropy`, `coherence` to make those tests pass (the green stage)

Status on 21 Dec 2026: all five items are done. 224 tests pass with 98% branch coverage, and ruff and mypy --strict are clean. Two additions beyond the checklist: `physics/builder.py`, which builds the state from a config, including environment-to-environment couplings for Experiment 8; and `config/ui_limits.py`, which keeps the MVP one-system-qubit limit out of the core. The pre-commit config exists, but its hooks are not installed (run `pre-commit install`).

---

## 10. Pre-study spike (21 Dec 2026)

`spikes/consensus_spike.py` is a throwaway exact statevector calculation for 1 system qubit, N = 6 environment qubits, and 3 observers with 2 qubits each. Its full results and the discussion are in [`docs/investigations/emergent_objectivity.md`](docs/investigations/emergent_objectivity.md). What it changes in this plan:

- **The agreement score needs companions.** 1 − mean TV goes 1.00 → 0.67 → 0.67 → 1.00 across the consensus stages, and gives 1.00 to observers who are all ignorant. K and C\* (§2) are added next to it everywhere.
- **The redundancy threshold is testable.** In the coupling sweep, C\* jumps from 0.21 at R₀.₁ = 1.2 to 0.97 at R₀.₁ = 3, which is the number of observers. Experiment 8 makes this a formal test.
- **Two more negative controls**, added to Phase 3:
  - Parity encoding: S fully decohered, R₀.₁ = 1, so C\* must be 0.
  - Basis mismatch: ideal records read in X, so C\* must be 0 and K must be 0.5.

---

## 11. New research question and Experiment 8: Observer Consensus Formation

**RQ7, emergent objectivity.** Does a shared, apparently objective reality emerge when information about the pointer observable becomes redundant enough, and independently accessible enough, to different observers?

**Operational definition.** A system property is *operationally objective* for observers O₁…O_k when each observer, using only its own disjoint fragment and its own measurement, independently reaches a posterior of at least 1 − δ on the same value, and that value is the true pointer outcome. The measure is C\*. "Objective" here is a claim about what observers can independently infer. It is not a claim about ontology (proposal §13).

**Hypotheses.**
- H1: C\* → 1 only when the information is both redundant and accessible. For equal disjoint fragments that partition E, the condition is R_δ ≥ k: each fragment alone must carry at least (1 − δ) of the accessible information.
- H2: Decoherence is necessary but not sufficient. |ρ₀₁| → 0 can happen while C\* = 0 (parity control).
- H3: Redundancy in the wrong basis gives no consensus. The observer's measurement basis has to match the einselected pointer basis.
- H4: The agreement score alone cannot tell consensus in ignorance from informed consensus.

**Protocol: the staged-spreading circuit.** Each observer owns a fixed fragment F_A, F_B or F_C. The stages are:

| Stage | Interactions applied (cumulative) |
|---|---|
| Initial | none |
| After interaction | S → F_A |
| Information spreads | S → F_A, then F_A → F_B (environment-to-environment copying) |
| Information distributed | S → F_A, F_A → F_B, then F_B → F_C |

The coupling θ is configurable for each link, and so are readout noise and environmental dephasing.

**Result: Observer Consensus Formation.** For each stage, report the qualitative state of each observer and the metrics. The spike's ideal-case values (θ = π, Z readout, no noise):

| Stage | Observer A | Observer B | Observer C | Agreement (1 − mean TV) | K | C\* | Reading |
|---|---|---|---|---:|---:|---:|---|
| Initial | Uncertain | Uncertain | Uncertain | 1.00 (High) | 0.50 | 0.00 | Consensus in ignorance |
| After interaction | Knows state | Uncertain | Uncertain | 0.67 (Low) | 0.67 | 0.00 | Private knowledge |
| Information spreads | Knows state | Knows state | Uncertain | 0.67 (Medium\*) | 0.83 | 0.00 | Partial consensus |
| Information distributed | Knows state | Knows state | Knows state | 1.00 (High) | 1.00 | 1.00 | Informed consensus (operationally objective) |

\* Mean pairwise TV gives the same value, 0.67, for the "Low" and "Medium" stages. With 3 observers, one knower against two ignorant observers and two knowers against one ignorant observer each produce 2 of 3 disagreeing pairs at TV = 0.5. The "Low → Medium" step in the target table shows up only in K and in the knowing fraction (1/3 → 2/3). The result panel therefore plots agreement and K together and labels each stage with its reading.

"Knows state" means the observer's posterior on the true value is at least 1 − δ. "Uncertain" means it is not.

**Sweeps.** θ ∈ [0, π]; N ∈ {3, 6, 9, 12}; fragment size; readout ε ∈ {0, 0.05, 0.1, 0.2}; environmental dephasing p; observer basis angle from Z to X; k ∈ {2, 3}.

**Outputs:**
- The staged table above.
- C\*, K and the agreement score plotted against R₀.₁, with the line R₀.₁ = k marked.
- A phase diagram of C\* over (θ, ε).
- The two negative-control panels.

**Pass criteria:**
- The ideal stages reproduce the table to 1e-10.
- C\* is monotone in R₀.₁ for the symmetric model.
- The parity control gives C\* = 0 with |ρ₀₁| = 0.
- The X-basis control on CNOT records gives C\* = 0 and K = 0.5.

**Placement:** Phase 3 (stages, sweeps and controls) and Phase 4 (a "Consensus" UI page). Experiment 8 becomes the fourth ready-made MVP scenario.
