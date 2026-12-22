"""Grid sweeps over config parameters named by dotted paths.

Example path: ``interaction.uniform_theta``. Every grid point is a fresh, fully validated
config built from the base; the base itself is never modified.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from qreality.config import ExperimentConfig, config_hash
from qreality.experiments.runner import run_experiment
from qreality.information import InformationProfile
from qreality.observers import FeedbackSection, ObserverSection
from qreality.physics.builder import MAX_DENSITY_QUBITS, uses_density

MAX_SWEEP_POINTS = 2000
# The information-profile figure draws one (1 − δ)·H(Π_S) threshold, so these must not vary.
THRESHOLD_PATHS = ("analysis.delta", "system.initial_state", "system.n_qubits")
GridValue = float | int | str | bool | None
OBSERVER_COLUMNS = ("agreement", "jsd", "knowledge", "informed_consensus", "map_agreement")
FEEDBACK_COLUMNS = ("feedback_success", "feedback_coherence", "feedback_purity")


def _step(node: Any, part: str, path: str) -> tuple[Any, str | int]:
    """Resolve one path segment: a mapping key, or a list index such as ``observers.0``."""
    if isinstance(node, dict) and part in node:
        return node, part
    if isinstance(node, list) and part.isdigit() and int(part) < len(node):
        return node, int(part)
    raise ValueError(f"unknown parameter path {path!r}")


def _walk(data: dict[str, Any], path: str) -> tuple[Any, str | int]:
    """Return (parent container, leaf key or index) for ``path``; ValueError if unknown."""
    *parents, leaf = path.split(".")
    node: Any = data
    for part in parents:
        container, key = _step(node, part, path)
        node = container[key]
    return _step(node, leaf, path)


def with_parameter(config: ExperimentConfig, path: str, value: GridValue) -> ExperimentConfig:
    """A new validated config equal to ``config`` except at ``path``."""
    data = config.model_dump(mode="json")
    parent, leaf = _walk(data, path)
    parent[leaf] = value
    return ExperimentConfig.model_validate(data)


def resolved_value(config: ExperimentConfig, path: str) -> Any:
    """The value at ``path`` after validation (so ``"pi"`` reads back as 3.14159…)."""
    parent, leaf = _walk(config.model_dump(mode="json"), path)
    return parent[leaf]


class SweepSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["sweep"] = "sweep"
    plot: Literal["decoherence", "information_profile", "consensus", "feedback", "robustness"] = (
        "decoherence"
    )
    name: str = Field(min_length=1)
    description: str = ""
    base: ExperimentConfig
    grid: dict[str, tuple[GridValue, ...]] = Field(min_length=1)
    # leader grid path -> follower paths that take the leader's value at every point
    linked: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    @field_validator("grid")
    @classmethod
    def _non_empty(cls, grid: dict[str, tuple[GridValue, ...]]) -> dict[str, Any]:
        for path, values in grid.items():
            if not values:
                raise ValueError(f"grid entry {path!r} needs at least one value")
        return grid

    @model_validator(mode="after")
    def _check_linked(self) -> SweepSpec:
        owners: dict[str, str] = {}
        for leader, followers in self.linked.items():
            if leader not in self.grid:
                raise ValueError(f"linked leader {leader!r} is not a grid path")
            for follower in followers:
                if follower == leader:
                    raise ValueError(f"linked path {leader!r} lists itself as a follower")
                if follower in self.grid:
                    raise ValueError(f"linked follower {follower!r} is also a grid path")
                if owners.setdefault(follower, leader) != leader:
                    raise ValueError(f"linked follower {follower!r} follows more than one path")
                _walk(self.base.model_dump(mode="json"), follower)
        return self

    @model_validator(mode="after")
    def _check_grid(self) -> SweepSpec:
        if self.plot == "robustness":
            varying = [p for p, values in self.grid.items() if len(values) > 1]
            if not 2 <= len(varying) <= 3:
                raise ValueError(
                    "plot 'robustness' needs two or three varying grid paths, in order: the "
                    "facet (such as the noise kind), the x axis (its strength) and optionally "
                    f"the series (readout error); this grid varies {len(varying)}"
                )
        if self.plot == "information_profile":
            varying = [p for p in THRESHOLD_PATHS if len(self.grid.get(p, ())) > 1]
            if varying:
                raise ValueError(
                    f"plot 'information_profile' draws one threshold line; {varying} must not "
                    "vary across the grid"
                )
        n_points = 1
        for values in self.grid.values():
            n_points *= len(values)
        if n_points > MAX_SWEEP_POINTS:
            raise ValueError(f"grid has {n_points} points; the limit is {MAX_SWEEP_POINTS} points")
        for point in self.points():
            try:
                config = self.config_at(point)
            except ValidationError as exc:
                raise ValueError(f"grid point {point} is invalid: {exc}") from None
            if uses_density(config) and config.n_total_qubits > MAX_DENSITY_QUBITS:
                raise ValueError(
                    f"grid point {point} needs the density-matrix path for "
                    f"{config.n_total_qubits} qubits (limit {MAX_DENSITY_QUBITS})"
                )
        return self

    def points(self) -> list[dict[str, GridValue]]:
        paths = list(self.grid)
        return [
            dict(zip(paths, combo, strict=True))
            for combo in itertools.product(*(self.grid[p] for p in paths))
        ]

    def config_at(self, point: dict[str, GridValue]) -> ExperimentConfig:
        config = self.base
        for path, value in point.items():
            for target in (path, *self.linked.get(path, ())):
                config = with_parameter(config, target, value)
        return config


@dataclass(frozen=True)
class SweepResult:
    """One flat row per grid point, plus each point's information profile (or None)."""

    spec: SweepSpec
    rows: tuple[dict[str, Any], ...]
    profiles: tuple[InformationProfile | None, ...]


def run_sweep(spec: SweepSpec) -> SweepResult:
    """Run every grid point and return one row of parameters and final system metrics each."""
    rows: list[dict[str, Any]] = []
    profiles: list[InformationProfile | None] = []
    for point in spec.points():
        config = spec.config_at(point)
        result = run_experiment(config, analyse_timeline=False)
        final = result.physical.final.system
        records = result.records
        observer = result.observer
        metrics = None if observer is None else _observer_metrics(observer)
        profiles.append(None if records is None else records.profile)
        row: dict[str, Any] = {path: resolved_value(config, path) for path in point}
        row.update(
            purity=final.purity,
            entropy=final.entropy,
            l1_coherence=final.l1_coherence,
            pointer_coherence=final.pointer_coherence,
            pointer_entropy=None if records is None else records.profile.pointer_entropy,
            redundancy=None if records is None else records.headline_redundancy,
            **{name: None if metrics is None else metrics[name] for name in OBSERVER_COLUMNS},
            **_feedback_metrics(result.feedback),
            config_hash=config_hash(config),
        )
        rows.append(row)
    return SweepResult(spec, tuple(rows), tuple(profiles))


def _feedback_metrics(section: FeedbackSection | None) -> dict[str, float | None]:
    if section is None:
        return dict.fromkeys(FEEDBACK_COLUMNS)
    return {
        "feedback_success": section.success,
        "feedback_coherence": section.coherence_after,
        "feedback_purity": section.purity_after,
    }


def _observer_metrics(section: ObserverSection) -> dict[str, float | None]:
    """Exact metrics when the joint table was enumerable, sampled means otherwise."""
    if section.exact is not None:
        return {name: getattr(section.exact, name) for name in OBSERVER_COLUMNS}
    return {
        name: section.sampled[name].mean if name in section.sampled else None
        for name in OBSERVER_COLUMNS
    }


def load_sweep(path: str | Path) -> SweepSpec:
    """Read and validate a YAML sweep spec."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the sweep spec must be a mapping at the top level")
    return SweepSpec.model_validate(data)
