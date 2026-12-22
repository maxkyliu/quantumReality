# Architecture

## Layers and data flow

```
ExperimentConfig (frozen, validated, hashed)
      │
      ▼
physics      build |ψ⟩ or ρ step by step: CRy couplings, then Kraus noise channels
      │                                   ─────────────► RunResult.physical
      ▼
information  fragment states → I(S:F), χ, accessible information I_acc, R_δ
      │                                   ─────────────► RunResult.records
      ▼
observers    joint Born table of (pointer, every observer's record) → Bayes posteriors,
             agreement, K, C*, timelines (delivery delays), filters
      │                                   ─────────────► RunResult.observer
      ▼
feedback     quantum instrument: collapse the measured fragment, add readout flips,
             apply the policy's channel to S   ─────────────► RunResult.feedback
```

Each arrow only reads from the layer above. Nothing below the physical layer can change the
state, except feedback, and feedback logs every intervention as a named channel with hashes
of ρ_S before and after. A property test checks that an identity policy leaves ρ_S exactly
unchanged, and another that feedback never alters the earlier sections.

## Packages

| Package | Role |
|---|---|
| `qreality.config` | Pydantic v2 schema (`ExperimentConfig`, observers, noise, filters, feedback), YAML/JSON I/O, canonical hash, safe angle parsing |
| `qreality.physics` | states, gates, controlled rotations, Kraus channels, partial traces, the step-by-step builder, feedback actions |
| `qreality.information` | entropies, coherence, Holevo χ, accessible-information bracket, fragment averages, redundancy |
| `qreality.observers` | joint outcome distribution, Bayesian inference, agreement/knowledge metrics, seeded trials, delayed access, filtering, feedback |
| `qreality.experiments` | the runner, `RunResult`, sweeps, Experiment 8 stages, the library and its expected results |
| `qreality.export` | JSON/CSV tables and atomic output folders |
| `qreality.viz` | static matplotlib figures (PNG/SVG); optional `plot` extra |
| `qreality.ui` | Streamlit pages and Plotly charts; optional `ui` extra; reads only `RunResult` |
| `qreality.cli` | `run`, `sweep`, `consensus`, `verify`, `ui` |

## Design decisions

| Decision | Why |
|---|---|
| Statevectors for noiseless runs, density matrices only when a channel is present | memory: 2ⁿ against 4ⁿ |
| Density path capped at 12 qubits (`MAX_DENSITY_QUBITS`) | a 12-qubit ρ is 256 MiB of complex128 |
| Big-endian qubit order, system qubits first | one convention everywhere ([definitions §1](spec/definitions.md)) |
| Logarithms base 2 | information in bits |
| Exact fragment averages up to 500 subsets, seeded sampling with a standard error beyond | C(12,6) = 924 |
| Observer metrics from the exact joint table when it is small, seeded trials otherwise | exact expectations where feasible, reproducible estimates elsewhere |
| One `numpy.random.Generator` per run, child streams per observer and trial | bitwise-reproducible runs |
| Frozen configs and results | a change is a new value; no hidden mutation |
| `config_data` omits unset optional blocks (such as `feedback`) | configs written before a feature existed keep their hash |

## Result sections

`RunResult` holds `physical`, `records`, `observer` and `feedback`, plus `provenance`
(seed, config hash, package and numpy versions). JSON round-trips keep the sections
separate. In the UI every panel carries a badge naming the one section it reads, which is how
success criterion (f) is shown to users.
