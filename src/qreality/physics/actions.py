"""The fixed set of control actions a feedback policy may choose (FR-09).

Every action is an explicit single-qubit channel given by Kraus operators; feedback can
change the physical state only through one of these.
"""

from __future__ import annotations

import math
from typing import get_args

import numpy as np

from qreality.config.feedback import ActionName
from qreality.physics._types import ComplexArray
from qreality.physics.gates import PAULI_I, PAULI_X, PAULI_Z

ACTION_NAMES: tuple[str, ...] = get_args(ActionName)

_ZERO = np.array([1, 0], dtype=np.complex128)
_PLUS = np.array([1, 1], dtype=np.complex128) / math.sqrt(2)
_BASIS = (np.array([1, 0], dtype=np.complex128), np.array([0, 1], dtype=np.complex128))


def _reset(target: ComplexArray) -> tuple[ComplexArray, ...]:
    """Re-prepare: K_i = |target⟩⟨i|, which discards the old state entirely."""
    return tuple(np.outer(target, b.conj()) for b in _BASIS)


ACTIONS: dict[str, tuple[ComplexArray, ...]] = {
    "identity": (PAULI_I,),
    "flip": (PAULI_X,),
    "phase_flip": (PAULI_Z,),
    "reset_zero": _reset(_ZERO),
    "reset_plus": _reset(_PLUS),
}
UNITARY_ACTIONS = frozenset({"identity", "flip", "phase_flip"})


def action_kraus(name: str) -> tuple[ComplexArray, ...]:
    """Kraus operators of the named action."""
    try:
        return ACTIONS[name]
    except KeyError:
        raise ValueError(f"unknown action {name!r}; choose one of {ACTION_NAMES}") from None
