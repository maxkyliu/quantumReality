# Installation and use

## Install

qreality needs Python 3.11 or later. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv
uv pip install -e ".[dev,ui]"
```

The extras are optional:

| Extra | Adds |
|---|---|
| `plot` | matplotlib, for PNG/SVG figures (`--plot`) |
| `ui` | Streamlit and Plotly, for the visual interface |
| `docs` | mkdocs, Material and mkdocstrings, to build this site |
| `dev` | pytest, hypothesis, ruff, mypy, pre-commit |
| `qiskit` | Qiskit Aer, for an optional cross-check (not yet used by the tests) |

## Command line

Every command reads a YAML file from the [experiment library](experiments.md) or one of
your own, and writes its output folder atomically: a failed run leaves nothing half-written.

```bash
# one experiment: result.json, steps.csv, records.csv, observer tables
qreality run src/qreality/experiments/library/mvp_2_ideal_records.yaml --out results/mvp2

# a parameter sweep: sweep.csv, sweep.json and, with --plot, sweep.png and sweep.svg
qreality sweep src/qreality/experiments/library/sweeps/exp7_noise_robustness.yaml --out results/exp7 --plot

# Experiment 8, Observer Consensus Formation, stage by stage
qreality consensus src/qreality/experiments/library/consensus/exp8_consensus.yaml --out results/exp8 --plot

# rerun the whole library and compare it with its expected results
qreality verify

# the visual research interface, on http://127.0.0.1:8501
qreality ui
```

Exit codes: 0 success, 1 a `verify` check failed, 2 a user error such as an invalid config.

## Writing a config

A config is a frozen, validated [`ExperimentConfig`](api.md#configuration). Angles may be
written as multiples of pi (`3pi/4`). Qubits are named `S0` for the system and `E0…` for the
environment.

```yaml
name: my_run
seed: 1
system: {n_qubits: 1, initial_state: plus}
environment: {n_qubits: 6, initial_state: zero}
interaction: {uniform_theta: 3pi/4}            # CRy(θ) from S0 to every E qubit
noise:
  channels:
    - {kind: depolarising, p: 0.1, qubits: [E0, E1]}
observers:
  - {name: A, fragment: [E0, E1], readout_error: 0.05}
  - {name: B, fragment: [E2, E3], basis_angle: pi/4}
analysis: {delta: 0.1}
```

The SHA-256 of the config's canonical JSON is its **config hash**. The same config and seed
always give identical results.

A sweep spec wraps a base config and a grid of dotted parameter paths. Followers are checked
against the base config. `linked` lets one
grid value drive several paths, for example the readout error of every observer:

```yaml
kind: sweep
name: my_sweep
plot: robustness            # decoherence | information_profile | consensus | feedback | robustness
base: {...}                 # an ExperimentConfig
grid:
  noise.channels.0.kind: [dephasing, depolarising]
  noise.channels.0.p: [0, 0.25, 0.5, 1]
  observers.0.readout_error: [0, 0.1]
linked:
  observers.0.readout_error: [observers.1.readout_error]
```

## Checks

```bash
uv run pytest                       # unit, analytic-oracle and UI end-to-end tests
uv run ruff check . && uv run mypy  # lint and strict typing
uv run qreality verify              # the library against expected results
uv pip install -e ".[docs]" && uv run mkdocs build --strict   # this site
```
