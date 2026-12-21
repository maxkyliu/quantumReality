"""JSON and CSV export of run results and generic result tables."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from qreality.experiments.result import RunResult

Row = Mapping[str, object]


def result_json(result: RunResult) -> str:
    """The full result (all sections) as indented JSON text."""
    return json.dumps(result.to_dict(), indent=2) + "\n"


def write_result_json(result: RunResult, path: str | Path) -> Path:
    """Write ``result_json(result)``; parent folders are created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result_json(result), encoding="utf-8")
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


def timeline_rows(result: RunResult) -> list[dict[str, object]]:
    """Experiment 4: per time t, each observer's available and delivered knowledge."""
    if result.observer is None:
        return []
    names = [e.observer for e in result.observer.schedule]
    rows: list[dict[str, object]] = []
    for p in result.observer.timeline:
        row: dict[str, object] = {"t": p.t}
        for i, name in enumerate(names):
            row[f"available_{name}"] = p.available[i]
            row[f"belief_{name}"] = p.belief[i]
            row[f"delivered_{name}"] = p.delivered[i]
        row.update(
            agreement=p.agreement, knowledge=p.knowledge, informed_consensus=p.informed_consensus
        )
        rows.append(row)
    return rows


def filter_rows(result: RunResult) -> list[dict[str, object]]:
    """Experiment 5: one row per filter, full next to conditional."""
    if result.observer is None:
        return []
    rows: list[dict[str, object]] = []
    for f in result.observer.filters:
        row: dict[str, object] = {
            "name": f.name,
            "condition": f.description,
            "selection_rate": f.selection_rate,
            "n_selected": f.n_selected,
            "n_excluded": f.n_excluded,
            "full_pointer": " ".join(f"{v:.12g}" for v in f.full_pointer),
            "conditional_pointer": None
            if f.conditional_pointer is None
            else " ".join(f"{v:.12g}" for v in f.conditional_pointer),
        }
        for metric in ("knowledge", "informed_consensus", "agreement"):
            row[f"full_{metric}"] = None if f.full is None else getattr(f.full, metric)
            row[f"conditional_{metric}"] = (
                None if f.conditional is None else getattr(f.conditional, metric)
            )
        rows.append(row)
    return rows


def feedback_rows(result: RunResult) -> list[dict[str, object]]:
    """One row per record branch: belief, decision and intervention side by side."""
    section = result.feedback
    if section is None:
        return []
    return [
        {
            "t": section.t,
            "observer": section.observer,
            "record": b.record,
            "probability": b.probability,
            **{f"belief_{x}": p for x, p in enumerate(b.belief)},
            "trigger": b.decision.trigger,
            "action": b.decision.action,
            "channel": b.intervention.channel,
            "rho_before": b.intervention.rho_before,
            "rho_after": b.intervention.rho_after,
        }
        for b in section.branches
    ]
