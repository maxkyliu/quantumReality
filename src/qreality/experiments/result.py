"""The result of one run, kept in separate sections per layer.

``physical`` holds layer-1 outputs. ``records`` (layer 2) and ``observer`` (layer 3) are
filled by later phases; UI panels read exactly one section each.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from qreality.config import ExperimentConfig
from qreality.information import InformationProfile, ProfileRow, RecordsSection
from qreality.observers import (
    ConsensusMetrics,
    Decision,
    Estimate,
    FeedbackBranch,
    FeedbackSection,
    FilterReport,
    Intervention,
    Observation,
    ObserverSection,
    ObserverSummary,
    ScheduleEntry,
    TimelinePoint,
    Trial,
)

Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Provenance:
    config_hash: str
    seed: int
    qreality_version: str
    numpy_version: str
    python_version: str


@dataclass(frozen=True)
class SystemMetrics:
    """Reduced-state metrics of the system register. ``pointer_coherence`` needs one qubit."""

    purity: float
    entropy: float
    l1_coherence: float
    pointer_coherence: float | None
    rho_real: Matrix
    rho_imag: Matrix

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SystemMetrics:
        return cls(
            purity=data["purity"],
            entropy=data["entropy"],
            l1_coherence=data["l1_coherence"],
            pointer_coherence=data["pointer_coherence"],
            rho_real=_matrix(data["rho_real"]),
            rho_imag=_matrix(data["rho_imag"]),
        )


@dataclass(frozen=True)
class StepRecord:
    index: int
    label: str
    system: SystemMetrics

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepRecord:
        return cls(data["index"], data["label"], SystemMetrics.from_dict(data["system"]))


@dataclass(frozen=True)
class PhysicalSection:
    representation: str
    steps: tuple[StepRecord, ...]

    @property
    def final(self) -> StepRecord:
        return self.steps[-1]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhysicalSection:
        return cls(data["representation"], tuple(StepRecord.from_dict(s) for s in data["steps"]))


@dataclass(frozen=True)
class RunResult:
    config: ExperimentConfig
    provenance: Provenance
    physical: PhysicalSection
    records: RecordsSection | None = None
    observer: ObserverSection | None = None
    feedback: FeedbackSection | None = None  # observer → physical, explicit channels only

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.model_dump(mode="json"),
            "provenance": asdict(self.provenance),
            "physical": asdict(self.physical),
            "records": None if self.records is None else asdict(self.records),
            "observer": None if self.observer is None else asdict(self.observer),
            "feedback": None if self.feedback is None else asdict(self.feedback),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunResult:
        return cls(
            config=ExperimentConfig.model_validate(data["config"]),
            provenance=Provenance(**data["provenance"]),
            physical=PhysicalSection.from_dict(data["physical"]),
            records=_records_from_dict(data.get("records")),
            observer=_observer_from_dict(data.get("observer")),
            feedback=_feedback_from_dict(data.get("feedback")),
        )


def _records_from_dict(data: dict[str, Any] | None) -> RecordsSection | None:
    if data is None:
        return None
    profile = data["profile"]
    return RecordsSection(
        profile=InformationProfile(
            pointer_entropy=profile["pointer_entropy"],
            n_env=profile["n_env"],
            symmetric=profile["symmetric"],
            rows=tuple(ProfileRow(**row) for row in profile["rows"]),
        ),
        redundancy=dict(data["redundancy"]),
        headline_delta=data["headline_delta"],
        headline_redundancy=data["headline_redundancy"],
        symmetric=data["symmetric"],
        exact=data["exact"],
    )


def _observer_from_dict(data: dict[str, Any] | None) -> ObserverSection | None:
    if data is None:
        return None
    return ObserverSection(
        delta=data["delta"],
        n_trials=data["n_trials"],
        n_joint_outcomes=data["n_joint_outcomes"],
        exact=None if data["exact"] is None else ConsensusMetrics(**data["exact"]),
        sampled={name: Estimate(**est) for name, est in data["sampled"].items()},
        observers=tuple(
            ObserverSummary(**{**o, "fragment": tuple(o["fragment"])}) for o in data["observers"]
        ),
        trials=tuple(
            Trial(
                index=t["index"],
                true_value=t["true_value"],
                observations=tuple(
                    Observation(
                        **{**o, "qubits": tuple(o["qubits"]), "posterior": tuple(o["posterior"])}
                    )
                    for o in t["observations"]
                ),
            )
            for t in data["trials"]
        ),
        schedule=tuple(ScheduleEntry(**e) for e in data.get("schedule", [])),
        timeline=tuple(
            TimelinePoint(
                t=p["t"],
                available=tuple(p["available"]),
                delivered=tuple(p["delivered"]),
                belief=tuple(p["belief"]),
                agreement=p["agreement"],
                knowledge=p["knowledge"],
                informed_consensus=p["informed_consensus"],
            )
            for p in data.get("timeline", [])
        ),
        filters=tuple(_filter_from_dict(f) for f in data.get("filters", [])),
    )


def _filter_from_dict(data: dict[str, Any]) -> FilterReport:
    def metrics(value: dict[str, Any] | None) -> ConsensusMetrics | None:
        return None if value is None else ConsensusMetrics(**value)

    conditional_pointer = data["conditional_pointer"]
    return FilterReport(
        **{
            **data,
            "full_pointer": tuple(data["full_pointer"]),
            "conditional_pointer": None
            if conditional_pointer is None
            else tuple(conditional_pointer),
            "full": metrics(data["full"]),
            "conditional": metrics(data["conditional"]),
        }
    )


def _matrix(rows: Any) -> Matrix:
    return tuple(tuple(float(v) for v in row) for row in rows)


def _feedback_from_dict(data: dict[str, Any] | None) -> FeedbackSection | None:
    if data is None:
        return None
    branches = tuple(
        FeedbackBranch(
            record=b["record"],
            probability=b["probability"],
            belief=tuple(b["belief"]),
            decision=Decision(**b["decision"]),
            intervention=Intervention(**b["intervention"]),
        )
        for b in data["branches"]
    )
    matrices = {
        key: _matrix(data[key])
        for key in ("rho_before_real", "rho_before_imag", "rho_after_real", "rho_after_imag")
    }
    return FeedbackSection(
        **{
            **data,
            **matrices,
            "branches": branches,
            "pointer_before": tuple(data["pointer_before"]),
            "pointer_after": tuple(data["pointer_after"]),
        }
    )
