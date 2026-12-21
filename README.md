# qreality

A research simulator for decoherence, Quantum Darwinism (redundant environmental records) and
observer inference. It keeps three layers separate: the physical quantum state, the records held
in environment fragments, and what observers infer from those records.

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the roadmap and
[docs/spec/definitions.md](docs/spec/definitions.md) for the equations and conventions.

## Setup

```bash
uv venv && uv pip install -e ".[dev,ui]"
```

## Use

```bash
qreality ui                                   # visual research interface on http://127.0.0.1:8501
qreality run src/qreality/experiments/library/mvp_2_ideal_records.yaml --out results/mvp2
qreality consensus src/qreality/experiments/library/consensus/exp8_consensus.yaml --out results/exp8
```

The interface loads the four ready-made scenarios with one click. Change the coupling θ, the
number of environment qubits, observer access and noise in the **Builder**, press **Run**, and
the Physical, Records and Observers pages update. Each panel carries a badge naming its layer.
**Export** downloads the result, the config and a reproducibility report, or writes the full
bundle to a folder.

## Checks

```bash
uv run pytest
uv run ruff check . && uv run mypy
```
