"""Records held by environment fragments (layer 2).

Works on the final global state of a run, pure (state vector) or mixed (density matrix).
Fragments are tuples of environment indices (0-based, E0 = 0). Pure-state entropies use
the smaller side of each cut, so fragments of a 12-qubit environment stay cheap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from qreality.config import ExperimentConfig
from qreality.information.classical import (
    EXACT_TOL,
    HELSTROM_MAX_QUBITS,
    basis_information,
    helstrom_povm,
    measurement_information,
    pure_binary_accessible,
)
from qreality.information.entropy import von_neumann_entropy
from qreality.physics import evolve, partial_trace, reduced_density_matrix
from qreality.physics._types import ComplexArray

BRANCH_TOL = 1e-15


@dataclass(frozen=True)
class Branch:
    """The environment state conditioned on pointer outcome ``x`` (probability ``p``)."""

    x: int
    p: float
    state: ComplexArray  # vector (pure route) or density matrix (mixed route), normalised


@dataclass(frozen=True)
class GlobalState:
    state: ComplexArray
    is_pure: bool
    n_system: int
    n_env: int

    @property
    def n_qubits(self) -> int:
        return self.n_system + self.n_env

    def entropy(self, qubits: Sequence[int]) -> float:
        """H of the reduced state on global ``qubits``."""
        return subset_entropy(self.state, self.is_pure, list(qubits), self.n_qubits)

    @cached_property
    def branches(self) -> tuple[Branch, ...]:
        ds, de = 2**self.n_system, 2**self.n_env
        found: list[Branch] = []
        if self.is_pure:
            rows = self.state.reshape(ds, de)
            for x in range(ds):
                p = float(np.vdot(rows[x], rows[x]).real)
                if p > BRANCH_TOL:
                    found.append(Branch(x, p, rows[x] / np.sqrt(p)))
        else:
            blocks = self.state.reshape(ds, de, ds, de)
            for x in range(ds):
                block = blocks[x, :, x, :]
                p = float(np.trace(block).real)
                if p > BRANCH_TOL:
                    found.append(Branch(x, p, block / p))
        return tuple(found)

    @property
    def pointer_probabilities(self) -> list[float]:
        probs = [0.0] * 2**self.n_system
        for branch in self.branches:
            probs[branch.x] = branch.p
        return probs


def subset_entropy(state: ComplexArray, is_pure: bool, keep: list[int], n_qubits: int) -> float:
    if not keep or (is_pure and len(keep) == n_qubits):
        return 0.0
    if is_pure:
        if 2 * len(keep) > n_qubits:  # same entropy, smaller matrix
            keep = [q for q in range(n_qubits) if q not in keep]
        return von_neumann_entropy(reduced_density_matrix(state, keep, n_qubits))
    return von_neumann_entropy(partial_trace(state, keep, n_qubits))


def global_state(config: ExperimentConfig, force_density: bool = False) -> GlobalState:
    """The final state of ``config`` as a :class:`GlobalState`."""
    final = None
    for final in evolve(config, force_density=force_density):  # noqa: B007
        pass
    assert final is not None  # evolve always yields the initial state
    return GlobalState(
        state=final.state,
        is_pure=final.representation == "statevector",
        n_system=config.system.n_qubits,
        n_env=config.environment.n_qubits,
    )


@dataclass(frozen=True)
class FragmentRecord:
    fragment: tuple[int, ...]
    mutual_information: float
    holevo: float
    accessible_lower: float
    accessible_upper: float
    accessible_exact: bool


def _branch_fragment_entropy(branch: Branch, fragment: list[int], gs: GlobalState) -> float:
    return subset_entropy(branch.state, gs.is_pure, fragment, gs.n_env)


def _fragment_vector(branch: Branch, fragment: list[int], n_env: int) -> ComplexArray:
    """The pure fragment state of a branch whose fragment part is unentangled with the rest."""
    rest = [q for q in range(n_env) if q not in fragment]
    matrix = np.transpose(branch.state.reshape([2] * n_env), fragment + rest).reshape(
        2 ** len(fragment), -1
    )
    left, _, _ = np.linalg.svd(matrix, full_matrices=False)
    return np.asarray(left[:, 0], dtype=np.complex128)


def _fragment_density(branch: Branch, fragment: list[int], gs: GlobalState) -> ComplexArray:
    if gs.is_pure:
        return reduced_density_matrix(branch.state, fragment, gs.n_env)
    return partial_trace(branch.state, fragment, gs.n_env)


def _basis_distribution(branch: Branch, fragment: list[int], gs: GlobalState) -> np.ndarray:
    if gs.is_pure:
        probs = np.abs(branch.state.reshape([2] * gs.n_env)) ** 2
    else:
        probs = np.real(np.diag(branch.state)).reshape([2] * gs.n_env)
    rest = tuple(q for q in range(gs.n_env) if q not in fragment)
    marginal = probs.sum(axis=rest) if rest else probs
    return marginal.reshape(-1)  # remaining axes are already in (sorted) fragment order


def fragment_record(gs: GlobalState, fragment: Sequence[int]) -> FragmentRecord:
    """I(S:F), χ(Π_S:F) and the I_acc bracket for one fragment (environment indices)."""
    frag = sorted(fragment)
    if not frag or len(set(frag)) != len(frag) or frag[0] < 0 or frag[-1] >= gs.n_env:
        raise ValueError(f"invalid fragment {tuple(fragment)} for {gs.n_env} environment qubits")
    system = list(range(gs.n_system))
    f_global = [gs.n_system + q for q in frag]
    h_f = gs.entropy(f_global)
    mutual = gs.entropy(system) + h_f - gs.entropy(system + f_global)
    branches = gs.branches
    weights = np.array([b.p for b in branches])
    weights = weights / weights.sum()
    branch_entropies = [_branch_fragment_entropy(b, frag, gs) for b in branches]
    holevo = max(h_f - float(np.dot(weights, branch_entropies)), 0.0) + 0.0

    if len(branches) <= 1:
        return FragmentRecord(tuple(frag), max(mutual, 0.0) + 0.0, holevo, 0.0, 0.0, True)
    if len(branches) == 2 and gs.is_pure and max(branch_entropies) < EXACT_TOL:
        vectors = [_fragment_vector(b, frag, gs.n_env) for b in branches]
        value = pure_binary_accessible(weights, vectors[0], vectors[1])
        return FragmentRecord(tuple(frag), max(mutual, 0.0) + 0.0, holevo, value, value, True)

    lower = basis_information(weights, [_basis_distribution(b, frag, gs) for b in branches])
    if len(branches) == 2 and len(frag) <= HELSTROM_MAX_QUBITS:
        mats = [_fragment_density(b, frag, gs) for b in branches]
        lower = max(lower, measurement_information(weights, mats, helstrom_povm(weights, *mats)))
    lower = min(lower, holevo)
    return FragmentRecord(
        tuple(frag), max(mutual, 0.0) + 0.0, holevo, lower, holevo, holevo - lower <= EXACT_TOL
    )
