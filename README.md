# qreality

A research simulator for decoherence, Quantum Darwinism (redundant environmental records) and
observer inference. It keeps three layers separate: the physical quantum state, the records held
in environment fragments, and what observers infer from those records.

Documentation is published at **https://maxkyliu.github.io/quantumReality/** (built from
[docs/](docs/index.md) on every push to main):
installation, architecture, the [experiment library](docs/experiments.md), the
[equations](docs/spec/definitions.md), [validation](docs/validation.md),
[limitations](docs/limitations.md) and the [research report (D8)](docs/report/d8_report.md).
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) holds the roadmap.

## Setup

```bash
uv venv && uv pip install -e ".[dev,ui]"
```

## Use

```bash
qreality ui                                   # visual research interface on http://127.0.0.1:8501
qreality run src/qreality/experiments/library/mvp_2_ideal_records.yaml --out results/mvp2
qreality sweep src/qreality/experiments/library/sweeps/exp7_noise_robustness.yaml --out results/exp7 --plot
qreality consensus src/qreality/experiments/library/consensus/exp8_consensus.yaml --out results/exp8
qreality verify                               # rerun the library against its expected results
```

The interface loads the five ready-made scenarios with one click. Change the coupling θ, the
number of environment qubits, observer access and noise in the **Builder**, press **Run**, and
the Physical, Records and Observers pages update. Each panel carries a badge naming its layer.
**Export** downloads the result, the config and a reproducibility report, or writes the full
bundle to a folder.

## Checks

```bash
uv run pytest
uv run ruff check . && uv run mypy
uv run qreality verify
uv pip install -e ".[docs]" && uv run mkdocs serve   # the documentation site
```
