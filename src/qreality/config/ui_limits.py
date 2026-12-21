"""Limits the MVP user interface applies on top of the (more general) schema.

The core supports several system qubits and any number of observers; only the MVP UI is
restricted, so lifting a limit later is a change here and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass

from qreality.config.schema import ExperimentConfig


@dataclass(frozen=True)
class UiLimits:
    max_system_qubits: int = 1
    max_environment_qubits: int = 12
    max_observers: int = 3


MVP_UI_LIMITS = UiLimits()


def check_ui_limits(config: ExperimentConfig, limits: UiLimits = MVP_UI_LIMITS) -> list[str]:
    """Return a human-readable message for every limit ``config`` exceeds (empty if none)."""
    problems: list[str] = []
    if config.system.n_qubits > limits.max_system_qubits:
        problems.append(
            f"{config.system.n_qubits} system qubits; the MVP UI allows {limits.max_system_qubits}"
        )
    if config.environment.n_qubits > limits.max_environment_qubits:
        problems.append(
            f"{config.environment.n_qubits} environment qubits; the MVP UI allows "
            f"{limits.max_environment_qubits}"
        )
    if len(config.observers) > limits.max_observers:
        problems.append(
            f"{len(config.observers)} observers; the MVP UI allows {limits.max_observers}"
        )
    return problems
