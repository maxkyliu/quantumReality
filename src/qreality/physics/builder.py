"""Evolve the physical state an experiment config describes, step by step.

Order of operations: the initial product state, then every coupling in
``config.resolved_couplings()`` order, then every noise channel in config order.
Noiseless configs stay on the pure-state path; noisy ones (or ``force_density``) use
density matrices.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from qreality.config import (
    ChannelConfig,
    Coupling,
    EnvironmentConfig,
    ExperimentConfig,
    InteractionConfig,
)
from qreality.physics._types import ComplexArray
from qreality.physics.channels import apply_channel
from qreality.physics.density import apply_controlled_density
from qreality.physics.gates import apply_controlled, ry
from qreality.physics.states import product_state, to_density

MAX_DENSITY_QUBITS = 12  # 2^24 complex entries = 256 MiB per density matrix

Representation = Literal["statevector", "density_matrix"]


@dataclass(frozen=True)
class Step:
    """The physical state after one operation. ``index`` 0 is the initial state."""

    index: int
    label: str
    representation: Representation
    state: ComplexArray


def initial_state(config: ExperimentConfig) -> ComplexArray:
    """Product of the system and environment initial states, system qubits first."""
    labels = [config.system.initial_state] * config.system.n_qubits + list(
        config.environment_labels()
    )
    return product_state(labels)


def apply_coupling(psi: ComplexArray, coupling: Coupling, config: ExperimentConfig) -> ComplexArray:
    """Apply one controlled-Ry coupling to a state vector and return the new state."""
    return apply_controlled(
        psi,
        ry(coupling.theta),
        control=config.global_index(coupling.control),
        target=config.global_index(coupling.target),
        n_qubits=config.n_total_qubits,
    )


def _apply_coupling_density(
    rho: ComplexArray, coupling: Coupling, config: ExperimentConfig
) -> ComplexArray:
    return apply_controlled_density(
        rho,
        ry(coupling.theta),
        control=config.global_index(coupling.control),
        target=config.global_index(coupling.target),
        n_qubits=config.n_total_qubits,
    )


def _apply_noise(
    rho: ComplexArray, channel: ChannelConfig, config: ExperimentConfig
) -> ComplexArray:
    for ref in channel.qubits:
        rho = apply_channel(
            rho, channel.kind, channel.p, config.global_index(ref), config.n_total_qubits
        )
    return rho


def coupling_label(coupling: Coupling) -> str:
    return f"CRy({coupling.theta:.6g}) {coupling.control}->{coupling.target}"


def channel_label(channel: ChannelConfig) -> str:
    qubits = ",".join(str(q) for q in channel.qubits)
    return f"{channel.kind}(p={channel.p:.6g}) on {qubits}"


def uses_density(config: ExperimentConfig, force_density: bool = False) -> bool:
    return force_density or bool(config.noise.channels)


def evolve(config: ExperimentConfig, force_density: bool = False) -> Iterator[Step]:
    """Yield the state after each operation, starting with the initial state.

    Raises:
        ValueError: if the density-matrix path is needed for more than
            ``MAX_DENSITY_QUBITS`` qubits.
    """
    if not uses_density(config, force_density):
        psi = initial_state(config)
        yield Step(0, "initial", "statevector", psi)
        for i, coupling in enumerate(config.resolved_couplings(), start=1):
            psi = apply_coupling(psi, coupling, config)
            yield Step(i, coupling_label(coupling), "statevector", psi)
        return

    if config.n_total_qubits > MAX_DENSITY_QUBITS:
        raise ValueError(
            f"{config.n_total_qubits} qubits is too many for the density-matrix path "
            f"(limit {MAX_DENSITY_QUBITS}); reduce the register or remove noise channels"
        )
    rho = to_density(initial_state(config))
    yield Step(0, "initial", "density_matrix", rho)
    index = 0
    for coupling in config.resolved_couplings():
        index += 1
        rho = _apply_coupling_density(rho, coupling, config)
        yield Step(index, coupling_label(coupling), "density_matrix", rho)
    for channel in config.noise.channels:
        index += 1
        rho = _apply_noise(rho, channel, config)
        yield Step(index, channel_label(channel), "density_matrix", rho)


def _final(steps: Iterator[Step]) -> Step:
    last: Step | None = None
    for last in steps:  # noqa: B007 - we want the final element
        pass
    if last is None:  # pragma: no cover - evolve always yields the initial state
        raise RuntimeError("evolution produced no states")
    return last


def build_state(config: ExperimentConfig) -> ComplexArray:
    """Final state vector of a noiseless config.

    Raises:
        ValueError: if the config has noise channels; use ``build_density`` for those.
    """
    if config.noise.channels:
        raise ValueError("this config has noise channels; the pure-state builder cannot apply them")
    return _final(evolve(config)).state


def build_density(config: ExperimentConfig) -> ComplexArray:
    """Final density matrix of any config, noisy or not."""
    return _final(evolve(config, force_density=True)).state


def baseline_state(n_env: int, theta: float) -> ComplexArray:
    """The analytic baseline: S in |+⟩, ``n_env`` qubits in |0⟩, CRy(θ) from S to each."""
    config = ExperimentConfig(
        name="baseline",
        seed=0,
        environment=EnvironmentConfig(n_qubits=n_env),
        interaction=InteractionConfig(uniform_theta=theta),
    )
    return build_state(config)
