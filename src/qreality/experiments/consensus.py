"""Experiment 8, Observer Consensus Formation (IMPLEMENTATION_PLAN.md §11).

Observers A, B, C, … each own a fixed block of ``fragment_size`` environment qubits.
A record of the system's pointer value spreads stage by stage:

* Initial: no interactions.
* After interaction: S → every qubit of A.
* Information spreads: A's first qubit → every qubit of B (environment-to-environment
  copying), then B's first qubit → C, and so on.
* Information distributed: the record has reached the last observer.

Every stage is a separate, fully validated run, so each row of the table is exact.
"""

from __future__ import annotations

import math
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from qreality.config import ALLOWED_DELTAS, ExperimentConfig
from qreality.config.schema import MAX_TRIALS, BlochAngle, Probability, Theta
from qreality.experiments.runner import run_experiment
from qreality.observers import KNOWS_STATE
from qreality.observers.section import MAX_EXACT_OUTCOMES
from qreality.physics.builder import MAX_DENSITY_QUBITS

MAX_OBSERVERS = 6
MAX_EXACT_QUBITS = int(math.log2(MAX_EXACT_OUTCOMES))
READING_TOL = 1e-12


class ConsensusParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(default="consensus", pattern="^consensus$")
    name: str = Field(default="exp8_consensus", min_length=1)
    description: str = ""
    theta: Theta = 3.141592653589793
    fragment_size: StrictInt = Field(default=2, ge=1)
    n_observers: StrictInt = Field(default=3, ge=2, le=MAX_OBSERVERS)
    basis_angle: BlochAngle = 0.0
    readout_error: float = Field(default=0.0, ge=0.0, le=0.5)
    dephasing: Probability = 0.0
    delta: float = 0.1
    seed: StrictInt = Field(default=0, ge=0)
    n_trials: StrictInt = Field(default=1000, ge=1, le=MAX_TRIALS)

    @field_validator("delta")
    @classmethod
    def _allowed_delta(cls, delta: float) -> float:
        if not any(math.isclose(delta, allowed) for allowed in ALLOWED_DELTAS):
            raise ValueError(f"delta must be one of {ALLOWED_DELTAS}, got {delta}")
        return delta

    @property
    def n_qubits(self) -> int:
        return 1 + self.n_observers * self.fragment_size

    @model_validator(mode="after")
    def _fits(self) -> ConsensusParams:
        if self.n_qubits > MAX_EXACT_QUBITS:
            raise ValueError(
                f"{self.n_qubits} qubits is too many for exact stage metrics "
                f"(at most {MAX_EXACT_QUBITS}: every qubit is read, so the joint table has "
                f"2^{self.n_qubits} entries)"
            )
        if self.dephasing > 0 and self.n_qubits > MAX_DENSITY_QUBITS:
            raise ValueError(
                f"dephasing needs the density-matrix route, which is capped at "
                f"{MAX_DENSITY_QUBITS} qubits; this setup has {self.n_qubits}"
            )
        return self


def observer_names(n: int) -> list[str]:
    return list(string.ascii_uppercase[:n])


def stage_names(n_observers: int) -> list[str]:
    names = observer_names(n_observers)
    middle = (
        ["Information spreads"]
        if n_observers == 3
        else [f"Information spreads to {names[i]}" for i in range(1, n_observers - 1)]
    )
    return ["Initial", "After interaction", *middle, "Information distributed"]


def _block(params: ConsensusParams, observer: int) -> list[str]:
    start = observer * params.fragment_size
    return [f"E{start + j}" for j in range(params.fragment_size)]


def _couplings(params: ConsensusParams, stage: int) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for observer in range(stage):
        source = "S0" if observer == 0 else _block(params, observer - 1)[0]
        links += [
            {"control": source, "target": q, "theta": params.theta}
            for q in _block(params, observer)
        ]
    return links


def consensus_stage_configs(params: ConsensusParams) -> list[tuple[str, ExperimentConfig]]:
    """One validated config per stage, in order."""
    n_env = params.n_observers * params.fragment_size
    channels = (
        [{"kind": "dephasing", "p": params.dephasing, "qubits": [f"E{i}" for i in range(n_env)]}]
        if params.dephasing > 0
        else []
    )
    observers = [
        {
            "name": name,
            "fragment": _block(params, i),
            "basis_angle": params.basis_angle,
            "readout_error": params.readout_error,
        }
        for i, name in enumerate(observer_names(params.n_observers))
    ]
    return [
        (
            name,
            ExperimentConfig.model_validate(
                {
                    "name": f"{params.name}: {name}",
                    "seed": params.seed,
                    "n_trials": params.n_trials,
                    "environment": {"n_qubits": n_env},
                    "interaction": {"couplings": _couplings(params, stage)},
                    "noise": {"channels": channels},
                    "observers": observers,
                    "analysis": {"delta": params.delta},
                }
            ),
        )
        for stage, name in enumerate(stage_names(params.n_observers))
    ]


@dataclass(frozen=True)
class StageRow:
    stage: str
    statuses: tuple[str, ...]
    agreement: float
    jsd: float
    knowledge: float
    informed_consensus: float
    knowing_fraction: float
    redundancy: float | None
    pointer_coherence: float | None
    reading: str


@dataclass(frozen=True)
class ConsensusResult:
    params: ConsensusParams
    observers: tuple[str, ...]
    rows: tuple[StageRow, ...]


def reading(statuses: tuple[str, ...], agreement: float, consensus: float, delta: float) -> str:
    """A plain-language label for a stage (agreement alone cannot tell these apart, H4)."""
    knowing = sum(s == KNOWS_STATE for s in statuses)
    if consensus >= 1 - delta - READING_TOL:
        return "Informed consensus"
    if knowing == 0:
        return "Consensus in ignorance" if agreement >= 1 - delta - READING_TOL else "Ignorance"
    return "Private knowledge" if knowing == 1 else "Partial consensus"


def run_consensus(params: ConsensusParams) -> ConsensusResult:
    rows = []
    for name, config in consensus_stage_configs(params):
        result = run_experiment(config, analyse_timeline=False)
        section = result.observer
        assert section is not None
        assert section.exact is not None
        exact = section.exact
        assert exact.agreement is not None
        assert exact.jsd is not None
        statuses = tuple(o.status for o in section.observers)
        rows.append(
            StageRow(
                stage=name,
                statuses=statuses,
                agreement=exact.agreement,
                jsd=exact.jsd,
                knowledge=exact.knowledge,
                informed_consensus=exact.informed_consensus,
                knowing_fraction=exact.knowing_fraction,
                redundancy=None if result.records is None else result.records.headline_redundancy,
                pointer_coherence=result.physical.final.system.pointer_coherence,
                reading=reading(statuses, exact.agreement, exact.informed_consensus, params.delta),
            )
        )
    return ConsensusResult(params, tuple(observer_names(params.n_observers)), tuple(rows))


def stage_rows(result: ConsensusResult) -> list[dict[str, object]]:
    """Flat rows for CSV export."""
    return [
        {
            "stage": row.stage,
            **{f"status_{name}": s for name, s in zip(result.observers, row.statuses, strict=True)},
            "agreement": row.agreement,
            "jsd": row.jsd,
            "knowledge": row.knowledge,
            "informed_consensus": row.informed_consensus,
            "knowing_fraction": row.knowing_fraction,
            "redundancy": row.redundancy,
            "pointer_coherence": row.pointer_coherence,
            "reading": row.reading,
        }
        for row in result.rows
    ]


def consensus_markdown(result: ConsensusResult) -> str:
    """The Observer Consensus Formation table as Markdown."""
    delta = result.params.delta
    head = [
        "Stage",
        *result.observers,
        "Agreement (1 − mean TV)",
        "K",
        "C*",
        f"R_{delta}",
        "Reading",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in result.rows:
        r = "—" if row.redundancy is None else f"{row.redundancy:.3g}"
        cells = [
            row.stage,
            *row.statuses,
            f"{row.agreement:.2f}",
            f"{row.knowledge:.2f}",
            f"{row.informed_consensus:.2f}",
            r,
            row.reading,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def load_consensus(path: str | Path) -> ConsensusParams:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the consensus spec must be a mapping at the top level")
    return ConsensusParams.model_validate(data)
