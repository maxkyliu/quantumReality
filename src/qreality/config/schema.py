"""Experiment configuration schema (layer 0).

Every model is frozen: configs are values, and changing one means building a new one.
Qubits are referred to as ``S<i>`` (system) or ``E<i>`` (environment). The global register
puts system qubits first (docs/spec/definitions.md §1).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    StrictInt,
    field_validator,
    model_validator,
)

from qreality.config.angles import parse_angle
from qreality.config.feedback import FeedbackConfig
from qreality.config.filters import FilterConfig

MAX_TOTAL_QUBITS = 24  # hard memory cap: a 2^24 statevector is 256 MiB of complex128
ALLOWED_DELTAS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.2)
MAX_DELIVERY_DELAY = 1000  # classical latency, in steps
MAX_TRIALS = 50_000  # observer trials per run; bootstrap memory grows with this
PROBABILITY_SUM_TOL = 1e-9

SingleQubitLabel = Literal["zero", "one", "plus", "minus"]
Register = Literal["S", "E"]

_QUBIT_REF = re.compile(r"(?P<reg>[SE])(?P<idx>0|[1-9][0-9]*)", re.ASCII)


@dataclass(frozen=True, order=True)
class QubitRef:
    """A reference to one qubit, such as ``S0`` or ``E5``."""

    register: Register
    index: int

    def __post_init__(self) -> None:
        if self.register not in ("S", "E") or not isinstance(self.index, int) or self.index < 0:
            raise ValueError(f"invalid qubit reference {self.register!r}{self.index!r}")

    @classmethod
    def parse(cls, value: object) -> QubitRef:
        if isinstance(value, QubitRef):
            return value
        match = _QUBIT_REF.fullmatch(value) if isinstance(value, str) else None
        if match is None:
            raise ValueError(f"invalid qubit reference {value!r}: expected S<i> or E<i>")
        register: Register = "S" if match["reg"] == "S" else "E"
        return cls(register, int(match["idx"]))

    def __str__(self) -> str:
        return f"{self.register}{self.index}"


Qubit = Annotated[
    QubitRef,
    BeforeValidator(QubitRef.parse),
    PlainSerializer(str, return_type=str),
]


def _angle_in_range(value: object) -> float:
    angle = parse_angle(value)
    if not 0.0 <= angle <= math.pi + 1e-12:
        raise ValueError(f"theta must lie in [0, pi], got {angle}")
    return min(angle, math.pi) + 0.0  # + 0.0 turns -0.0 into 0.0 so hashes agree


Theta = Annotated[float, BeforeValidator(_angle_in_range)]
BlochAngle = Annotated[float, BeforeValidator(_angle_in_range)]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SystemConfig(_Frozen):
    n_qubits: StrictInt = Field(default=1, ge=1)
    initial_state: SingleQubitLabel = "plus"


class EnvironmentConfig(_Frozen):
    """``initial_state`` is one label for every qubit, or a list with one label per qubit."""

    n_qubits: StrictInt = Field(ge=0)
    initial_state: SingleQubitLabel | tuple[SingleQubitLabel, ...] = "zero"

    @model_validator(mode="after")
    def _labels_match_size(self) -> EnvironmentConfig:
        if isinstance(self.initial_state, tuple) and len(self.initial_state) != self.n_qubits:
            raise ValueError(
                f"initial_state lists {len(self.initial_state)} labels for "
                f"{self.n_qubits} environment qubit(s)"
            )
        return self

    def labels(self) -> tuple[SingleQubitLabel, ...]:
        if isinstance(self.initial_state, tuple):
            return self.initial_state
        return (self.initial_state,) * self.n_qubits


class Coupling(_Frozen):
    """A controlled-Ry(theta) from ``control`` to ``target``. theta = pi copies a Z record."""

    control: Qubit
    target: Qubit
    theta: Theta

    @model_validator(mode="after")
    def _distinct(self) -> Coupling:
        if self.control == self.target:
            raise ValueError(f"coupling cannot connect {self.control} to itself")
        return self


class InteractionConfig(_Frozen):
    """``uniform_theta`` couples S0 to every environment qubit; ``couplings`` follow in order."""

    uniform_theta: Theta | None = None
    couplings: tuple[Coupling, ...] = ()


class ChannelConfig(_Frozen):
    kind: Literal["dephasing", "depolarising", "amplitude_damping"]
    p: Probability
    qubits: tuple[Qubit, ...] = Field(min_length=1)

    @field_validator("qubits")
    @classmethod
    def _distinct_qubits(cls, qubits: tuple[QubitRef, ...]) -> tuple[QubitRef, ...]:
        if len(set(qubits)) != len(qubits):
            raise ValueError("noise channel lists a qubit twice")
        return qubits


class NoiseConfig(_Frozen):
    channels: tuple[ChannelConfig, ...] = ()


class ObserverConfig(_Frozen):
    """An observer: which fragment it reads, how, and with what prior.

    ``basis_angle`` is the measurement axis in the X–Z plane of the Bloch sphere:
    0 is Z (the pointer basis), pi/2 is X. ``prior=None`` means uniform.
    """

    name: str = Field(min_length=1)
    fragment: tuple[Qubit, ...] = ()
    basis_angle: BlochAngle = 0.0
    readout_error: float = Field(default=0.0, ge=0.0, le=0.5)
    observe_at_step: StrictInt | None = Field(default=None, ge=0)
    delivery_delay: StrictInt = Field(default=0, ge=0, le=MAX_DELIVERY_DELAY)
    prior: tuple[Probability, ...] | None = None
    inference: Literal["bayes"] = "bayes"

    @field_validator("fragment")
    @classmethod
    def _environment_only(cls, fragment: tuple[QubitRef, ...]) -> tuple[QubitRef, ...]:
        for ref in fragment:
            if ref.register != "E":
                raise ValueError(f"observer fragments may hold only environment qubits: {ref}")
        if len(set(fragment)) != len(fragment):
            raise ValueError("observer fragment lists a qubit twice")
        return fragment

    @field_validator("prior")
    @classmethod
    def _normalised(cls, prior: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if prior is not None and abs(sum(prior) - 1.0) > PROBABILITY_SUM_TOL:
            raise ValueError(f"prior must sum to 1, got {sum(prior)}")
        return prior


class AnalysisConfig(_Frozen):
    delta: float = 0.1
    fragment_sample_cap: StrictInt = Field(default=500, ge=1)

    @field_validator("delta")
    @classmethod
    def _allowed_delta(cls, delta: float) -> float:
        if not any(math.isclose(delta, allowed) for allowed in ALLOWED_DELTAS):
            raise ValueError(f"delta must be one of {ALLOWED_DELTAS}, got {delta}")
        return delta


class ExperimentConfig(_Frozen):
    name: str = Field(min_length=1)
    description: str = ""
    idealisation: Literal["ideal", "partial", "noisy"] = "ideal"
    seed: StrictInt = Field(ge=0)
    n_trials: StrictInt = Field(default=1000, ge=1, le=MAX_TRIALS)
    system: SystemConfig = SystemConfig()
    environment: EnvironmentConfig
    interaction: InteractionConfig = InteractionConfig()
    noise: NoiseConfig = NoiseConfig()
    observers: tuple[ObserverConfig, ...] = ()
    filters: tuple[FilterConfig, ...] = ()
    feedback: FeedbackConfig | None = None
    analysis: AnalysisConfig = AnalysisConfig()

    @property
    def n_total_qubits(self) -> int:
        return self.system.n_qubits + self.environment.n_qubits

    def global_index(self, ref: QubitRef) -> int:
        """Position of ``ref`` in the global register (system qubits first)."""
        self._check_exists(ref)
        return ref.index if ref.register == "S" else self.system.n_qubits + ref.index

    def environment_labels(self) -> tuple[SingleQubitLabel, ...]:
        return self.environment.labels()

    def resolved_couplings(self) -> tuple[Coupling, ...]:
        """All couplings in application order: the uniform ones first, then the explicit ones."""
        uniform: tuple[Coupling, ...] = ()
        theta = self.interaction.uniform_theta
        if theta is not None:
            uniform = tuple(
                Coupling(control=QubitRef("S", 0), target=QubitRef("E", i), theta=theta)
                for i in range(self.environment.n_qubits)
            )
        return uniform + self.interaction.couplings

    def prior_for(self, observer: ObserverConfig) -> tuple[float, ...]:
        n_outcomes = 2**self.system.n_qubits
        return observer.prior or (1.0 / n_outcomes,) * n_outcomes

    def _check_exists(self, ref: QubitRef) -> None:
        size = self.system.n_qubits if ref.register == "S" else self.environment.n_qubits
        if ref.index >= size:
            register = "system" if ref.register == "S" else "environment"
            raise ValueError(f"qubit {ref} does not exist: the {register} has {size} qubit(s)")

    @model_validator(mode="after")
    def _cross_checks(self) -> ExperimentConfig:
        if self.n_total_qubits > MAX_TOTAL_QUBITS:
            raise ValueError(
                f"{self.n_total_qubits} qubits exceeds the limit of {MAX_TOTAL_QUBITS} qubits"
            )
        if self.interaction.uniform_theta is not None and self.system.n_qubits != 1:
            raise ValueError("uniform_theta needs exactly one system qubit; use couplings")
        for coupling in self.interaction.couplings:
            self._check_exists(coupling.control)
            self._check_exists(coupling.target)
        for channel in self.noise.channels:
            for ref in channel.qubits:
                self._check_exists(ref)
        self._check_observers()
        self._check_filters()
        self._check_feedback()
        return self

    def _check_feedback(self) -> None:
        fb = self.feedback
        if fb is None:
            return
        if fb.observer not in {o.name for o in self.observers}:
            raise ValueError(f"feedback observer {fb.observer!r} is not one of the observers")
        n_values = 2**self.system.n_qubits
        for value in (*fb.rules, *(() if fb.goal is None else (fb.goal,))):
            if value >= n_values:
                raise ValueError(
                    f"feedback names pointer value {value}, but the pointer has {n_values} values"
                )
        target = QubitRef.parse(fb.target)
        if target.register != "S" or target.index >= self.system.n_qubits:
            raise ValueError(f"feedback target {fb.target} must be a system qubit (S0…)")

    def _check_filters(self) -> None:
        names = [f.name for f in self.filters]
        if len(set(names)) != len(names):
            raise ValueError("filter names must be unique")
        observers = {o.name: o for o in self.observers}
        n_values = 2**self.system.n_qubits
        for f in self.filters:
            if f.observer not in observers:
                raise ValueError(f"filter {f.name}: unknown observer {f.observer!r}")
            width = len(observers[f.observer].fragment)
            if f.kind == "record" and isinstance(f.value, str) and len(f.value) != width:
                raise ValueError(
                    f"filter {f.name}: observer {f.observer} records {width} bits, got {f.value!r}"
                )
            if f.kind == "map" and isinstance(f.value, int) and f.value >= n_values:
                raise ValueError(
                    f"filter {f.name}: pointer value {f.value} does not exist "
                    f"({n_values} values for {self.system.n_qubits} system qubit(s))"
                )

    def _check_observers(self) -> None:
        names = [o.name for o in self.observers]
        if len(set(names)) != len(names):
            raise ValueError("observer names must be unique")
        seen: dict[QubitRef, str] = {}
        n_outcomes = 2**self.system.n_qubits
        for observer in self.observers:
            if observer.prior is not None and len(observer.prior) != n_outcomes:
                raise ValueError(
                    f"observer {observer.name}: prior needs {n_outcomes} entries "
                    f"for {self.system.n_qubits} system qubit(s)"
                )
            for ref in observer.fragment:
                self._check_exists(ref)
                if ref in seen:
                    raise ValueError(
                        f"fragments of {seen[ref]} and {observer.name} overlap at {ref}"
                    )
                seen[ref] = observer.name
