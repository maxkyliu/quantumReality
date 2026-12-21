# qreality

A research simulator for decoherence, Quantum Darwinism (redundant environmental records) and
observer inference. It keeps three layers separate: the physical quantum state, the records held
in environment fragments, and what observers infer from those records.

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the roadmap and
[docs/spec/definitions.md](docs/spec/definitions.md) for the equations and conventions.

## Setup

```bash
uv venv && uv pip install -e ".[dev]"
```

## Checks

```bash
uv run pytest
uv run ruff check . && uv run mypy
```
