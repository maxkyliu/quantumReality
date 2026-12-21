"""The MVP model builder: the knobs of the proposal's §15 success statement.

The form covers interaction strength θ, environment size N, observer access (which
contiguous block of qubits each observer reads, how and with what detector) and noise
(one channel on chosen environment qubits). Anything beyond that (staged couplings,
per-qubit initial states, priors, filters) is edited as YAML; ``form_from_config``
returns None for such configs so the UI never silently drops settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import yaml

from qreality.config import (
    MVP_UI_LIMITS,
    ExperimentConfig,
    QubitRef,
    check_ui_limits,
    config_data,
)
from qreality.config.schema import AnalysisConfig
from qreality.physics.builder import MAX_DENSITY_QUBITS

NoiseKind = Literal["none", "dephasing", "depolarising", "amplitude_damping"]
NOISE_KINDS: tuple[NoiseKind, ...] = ("none", "dephasing", "depolarising", "amplitude_damping")
OBSERVER_NAMES = ("A", "B", "C")
SYSTEM_STATES = ("plus", "minus", "zero", "one")
IDEAL_THETAS = (0.0, math.pi)

# Widget domains. A config outside them is shown as YAML only, never clamped by a widget.
FORM_MAX_DELAY = 50
ANGLE_DECIMALS = 6  # angles are entered as multiples of π with this many decimals
# the largest change rounding to ANGLE_DECIMALS can make, in radians
ANGLE_ROUNDING = 0.5 * 10**-ANGLE_DECIMALS * math.pi * (1 + 1e-9)


@dataclass(frozen=True)
class ObserverForm:
    name: str
    first: int  # first environment qubit read
    size: int  # number of consecutive qubits read
    basis_angle: float = 0.0
    readout_error: float = 0.0
    delivery_delay: int = 0


DEFAULT_OBSERVERS = (ObserverForm("A", 0, 2), ObserverForm("B", 2, 2), ObserverForm("C", 4, 2))


@dataclass(frozen=True)
class BuilderForm:
    name: str = "custom"
    description: str = ""
    seed: int = 20261221
    n_trials: int = 1000
    theta: float = math.pi
    n_env: int = 6
    system_state: str = "plus"
    noise_kind: NoiseKind = "none"
    noise_p: float = 0.0
    noise_qubits: tuple[int, ...] = ()  # empty with noise means every environment qubit
    observers: tuple[ObserverForm, ...] = DEFAULT_OBSERVERS
    delta: float = 0.1


def _idealisation(form: BuilderForm) -> str:
    if form.noise_kind != "none":
        return "noisy"
    ideal = any(math.isclose(form.theta, t, abs_tol=1e-12) for t in IDEAL_THETAS)
    return "ideal" if ideal else "partial"


def _observer_data(obs: ObserverForm, n_env: int) -> dict[str, Any]:
    last = obs.first + obs.size - 1
    if obs.size > 0 and (obs.first < 0 or last >= n_env):
        raise ValueError(
            f"observer {obs.name} reads E{obs.first}–E{last}, but the environment has "
            f"{n_env} qubits (E0–E{n_env - 1})"
        )
    return {
        "name": obs.name,
        "fragment": [f"E{obs.first + j}" for j in range(obs.size)],
        "basis_angle": obs.basis_angle,
        "readout_error": obs.readout_error,
        "delivery_delay": obs.delivery_delay,
    }


def _noise_data(form: BuilderForm) -> dict[str, Any]:
    if form.noise_kind == "none":
        return {"channels": []}
    if 1 + form.n_env > MAX_DENSITY_QUBITS:
        raise ValueError(
            f"noise needs the density-matrix route, which allows at most "
            f"{MAX_DENSITY_QUBITS - 1} environment qubits ({MAX_DENSITY_QUBITS} qubits in total)"
        )
    qubits = form.noise_qubits or tuple(range(form.n_env))
    return {
        "channels": [
            {"kind": form.noise_kind, "p": form.noise_p, "qubits": [f"E{q}" for q in qubits]}
        ]
    }


def config_from_form(form: BuilderForm) -> ExperimentConfig:
    """A validated config. Raises ValueError (or pydantic's ValidationError, a subclass)."""
    config = ExperimentConfig.model_validate(
        {
            "name": form.name,
            "description": form.description,
            "idealisation": _idealisation(form),
            "seed": form.seed,
            "n_trials": form.n_trials,
            "system": {"n_qubits": 1, "initial_state": form.system_state},
            "environment": {"n_qubits": form.n_env, "initial_state": "zero"},
            "interaction": {"uniform_theta": form.theta},
            "noise": _noise_data(form),
            "observers": [_observer_data(o, form.n_env) for o in form.observers],
            "analysis": {"delta": form.delta},
        }
    )
    problems = check_ui_limits(config)
    if problems:
        raise ValueError("; ".join(problems))
    return config


def _contiguous_block(fragment: tuple[QubitRef, ...]) -> tuple[int, int] | None:
    indices = [ref.index for ref in fragment]
    if not indices:
        return (0, 0)
    if indices != list(range(indices[0], indices[0] + len(indices))):
        return None
    return (indices[0], len(indices))


def _observer_forms(config: ExperimentConfig) -> tuple[ObserverForm, ...] | None:
    names = tuple(o.name for o in config.observers)
    if names != OBSERVER_NAMES[: len(names)]:
        return None  # the form seeds observers by position as A, B, C
    forms = []
    for observer in config.observers:
        block = _contiguous_block(observer.fragment)
        if (
            block is None
            or observer.prior is not None
            or observer.observe_at_step is not None
            or observer.delivery_delay > FORM_MAX_DELAY
        ):
            return None
        forms.append(
            ObserverForm(
                observer.name,
                block[0],
                block[1],
                observer.basis_angle,
                observer.readout_error,
                observer.delivery_delay,
            )
        )
    return tuple(forms)


def _is_simple(config: ExperimentConfig) -> bool:
    channels = config.noise.channels
    return (
        config.system.n_qubits == 1
        and config.interaction.uniform_theta is not None
        and not config.interaction.couplings
        and config.environment.initial_state == "zero"
        and len(channels) <= 1
        and all(ref.register == "E" for ch in channels for ref in ch.qubits)
        and not config.filters
        and config.feedback is None
        and len(config.observers) <= len(OBSERVER_NAMES)
        and 1 <= config.environment.n_qubits <= MVP_UI_LIMITS.max_environment_qubits
        and config.analysis == AnalysisConfig(delta=config.analysis.delta)
    )


def form_from_config(config: ExperimentConfig) -> BuilderForm | None:
    """The form for ``config``, or None if the form cannot express all of it."""
    observers = _observer_forms(config)
    if not _is_simple(config) or observers is None:
        return None
    channel = config.noise.channels[0] if config.noise.channels else None
    form = BuilderForm(
        name=config.name,
        description=config.description,
        seed=config.seed,
        n_trials=config.n_trials,
        theta=float(config.interaction.uniform_theta or 0.0),
        n_env=config.environment.n_qubits,
        system_state=config.system.initial_state,
        noise_kind="none" if channel is None else channel.kind,
        noise_p=0.0 if channel is None else channel.p,
        noise_qubits=() if channel is None else tuple(ref.index for ref in channel.qubits),
        observers=observers,
        delta=config.analysis.delta,
    )
    return form if _idealisation(form) == config.idealisation else None


def config_to_yaml(config: ExperimentConfig) -> str:
    return yaml.safe_dump(config_data(config), sort_keys=False, allow_unicode=True)


def config_from_yaml(text: str) -> ExperimentConfig:
    """Parse and validate YAML text. Raises ValueError on any problem."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("the config must be a mapping at the top level")
    return ExperimentConfig.model_validate(data)
