"""Run one experiment config and collect per-step physical metrics."""

from __future__ import annotations

import platform
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from qreality.config import ExperimentConfig, config_hash
from qreality.experiments.result import (
    PhysicalSection,
    Provenance,
    RunResult,
    StepRecord,
    SystemMetrics,
)
from qreality.information import (
    GlobalState,
    l1_coherence,
    pointer_coherence,
    purity,
    records_section,
    von_neumann_entropy,
)
from qreality.observers import available_knowledge, feedback_section, observer_section
from qreality.physics import Step, evolve, partial_trace, reduced_density_matrix
from qreality.physics._types import ComplexArray


def package_version() -> str:
    try:
        return version("qreality")
    except PackageNotFoundError:  # pragma: no cover - only when run from an unpacked tree
        return "unknown"


def provenance(config: ExperimentConfig) -> Provenance:
    return Provenance(
        config_hash=config_hash(config),
        seed=config.seed,
        qreality_version=package_version(),
        numpy_version=np.__version__,
        python_version=platform.python_version(),
    )


def system_density(step: Step, config: ExperimentConfig) -> ComplexArray:
    """Reduced density matrix of the system register at ``step``."""
    keep = list(range(config.system.n_qubits))
    if step.representation == "statevector":
        return reduced_density_matrix(step.state, keep, config.n_total_qubits)
    return partial_trace(step.state, keep, config.n_total_qubits)


def system_metrics(rho_s: ComplexArray) -> SystemMetrics:
    is_qubit = rho_s.shape == (2, 2)
    return SystemMetrics(
        purity=purity(rho_s),
        entropy=von_neumann_entropy(rho_s),
        l1_coherence=l1_coherence(rho_s),
        pointer_coherence=pointer_coherence(rho_s) if is_qubit else None,
        rho_real=tuple(tuple(float(v) for v in row) for row in rho_s.real),
        rho_imag=tuple(tuple(float(v) for v in row) for row in rho_s.imag),
    )


def _global(step: Step, config: ExperimentConfig) -> GlobalState:
    return GlobalState(
        state=step.state,
        is_pure=step.representation == "statevector",
        n_system=config.system.n_qubits,
        n_env=config.environment.n_qubits,
    )


def run_experiment(
    config: ExperimentConfig,
    analyse_records: bool = True,
    analyse_observers: bool = True,
    analyse_timeline: bool = True,
) -> RunResult:
    """Evolve ``config``, record system metrics after every operation, then (optionally)
    analyse the environmental records and the observers of the final state."""
    records: list[StepRecord] = []
    availability: list[tuple[float, ...]] = []
    # the delayed-access timeline costs one joint table per observer per step
    track = analyse_observers and analyse_timeline and bool(config.observers)
    last: Step | None = None
    for step in evolve(config):
        last = step
        records.append(
            StepRecord(step.index, step.label, system_metrics(system_density(step, config)))
        )
        if track:
            availability.append(available_knowledge(_global(step, config), config))
    assert last is not None  # evolve always yields the initial state
    final = _global(last, config)
    return RunResult(
        config=config,
        provenance=provenance(config),
        physical=PhysicalSection(last.representation, tuple(records)),
        records=records_section(config, state=final) if analyse_records else None,
        observer=(
            observer_section(config, state=final, availability=availability if track else None)
            if analyse_observers
            else None
        ),
        feedback=feedback_section(final, config, t=last.index + 1),
    )
