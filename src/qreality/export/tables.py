"""JSON and CSV export of run results and generic result tables."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from qreality.experiments.result import RunResult

Row = Mapping[str, object]


def write_result_json(result: RunResult, path: str | Path) -> Path:
    """Write the full result (all sections) as indented JSON; parent folders are created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def write_rows_csv(rows: Sequence[Row], path: str | Path) -> Path:
    """Write rows that all share the same columns, in the first row's column order."""
    if not rows:
        raise ValueError("no rows to write")
    columns = list(rows[0])
    for i, row in enumerate(rows):
        if list(row) != columns:
            raise ValueError(f"row {i} has columns {list(row)}, expected {columns}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def step_rows(result: RunResult) -> list[dict[str, object]]:
    """One flat row of system metrics per evolution step."""
    return [
        {
            "index": step.index,
            "label": step.label,
            "purity": step.system.purity,
            "entropy": step.system.entropy,
            "l1_coherence": step.system.l1_coherence,
            "pointer_coherence": step.system.pointer_coherence,
        }
        for step in result.physical.steps
    ]


def profile_rows(result: RunResult) -> list[dict[str, object]]:
    """One flat row per fragment size m from the records section."""
    if result.records is None:
        raise ValueError("this result has no records section to export")
    return [asdict(row) for row in result.records.profile.rows]


def write_profile_csv(result: RunResult, path: str | Path) -> Path:
    return write_rows_csv(profile_rows(result), path)


def write_steps_csv(result: RunResult, path: str | Path) -> Path:
    return write_rows_csv(step_rows(result), path)


def observer_rows(result: RunResult) -> list[dict[str, object]]:
    """One row per observer: what it reads and how well it ends up knowing the state."""
    if result.observer is None:
        return []
    return [
        {
            "name": o.name,
            "fragment": " ".join(o.fragment),
            "basis_angle": o.basis_angle,
            "readout_error": o.readout_error,
            "step": o.step,
            "knowledge": o.knowledge,
            "p_knows": o.p_knows,
            "status": o.status,
        }
        for o in result.observer.observers
    ]


def trial_rows(result: RunResult) -> list[dict[str, object]]:
    """The evidence log: one row per trial and observer."""
    if result.observer is None:
        return []
    return [
        {
            "trial": trial.index,
            "true_value": trial.true_value,
            "observer": obs.observer,
            "step": obs.step,
            "qubits": " ".join(obs.qubits),
            "record": obs.record,
            "posterior_true": obs.posterior[trial.true_value],
            "map_value": max(range(len(obs.posterior)), key=obs.posterior.__getitem__),
            "posterior": " ".join(f"{p:.12g}" for p in obs.posterior),
        }
        for trial in result.observer.trials
        for obs in trial.observations
    ]
