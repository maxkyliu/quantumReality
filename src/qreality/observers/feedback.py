"""Feedback mode (FR-09): the one place the observer layer may act on the physical state.

After the run, the acting observer measures its fragment. This is a quantum instrument:
for each true outcome d′ the fragment collapses (projector Π_d′, in the observer's basis),
and the detector reports d with probability P(d | d′) (readout flips). The policy maps
the record d to an action a(d), an explicit channel 𝓔_a on one system qubit, so

    ρ_S′ = Σ_d 𝓔_{a(d)}(σ_d),    σ_d = Σ_d′ P(d | d′) Tr_rest[Π_d′ ρ Π_d′].

Local operations on the fragment never change ρ_S (Σ_d σ_d = ρ_S), so the system's
statistics change only through a logged action (``apply_action``). Each record branch is
logged exactly, with belief, decision and intervention kept separate (Experiment 6).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from qreality.config import ExperimentConfig, FeedbackConfig, QubitRef
from qreality.information.fragments import GlobalState
from qreality.observers.inference import likelihoods, posterior_table
from qreality.observers.joint import TABLE_FLOOR, joint_distribution
from qreality.observers.metrics import KNOW_TOL, MAP_TIE_TOL
from qreality.physics.actions import action_kraus
from qreality.physics.density import apply_single_density, kraus_sum
from qreality.physics.gates import apply_single, ry
from qreality.physics.partial_trace import partial_trace

ComplexArray = npt.NDArray[np.complex128]
FloatArray = npt.NDArray[np.float64]
Matrix = tuple[tuple[float, ...], ...]
HASH_DECIMALS = 10
HASH_LENGTH = 12
MAX_LOGGED_BRANCHES = 256  # the most probable records; the rest are counted, not listed


@dataclass(frozen=True)
class Decision:
    """What the policy chose and why (layer 3)."""

    trigger: str
    action: str


@dataclass(frozen=True)
class Intervention:
    """The physical channel applied in this branch (layer 1), with hashes of the
    normalised conditional ρ_S before and after it."""

    channel: str
    rho_before: str
    rho_after: str


@dataclass(frozen=True)
class FeedbackBranch:
    record: str
    probability: float
    belief: tuple[float, ...]  # posterior over pointer values given the record
    decision: Decision
    intervention: Intervention


@dataclass(frozen=True)
class FeedbackSection:
    observer: str
    mode: str
    policy: str
    t: int  # feedback acts after the last operation
    target: str
    goal: int | None
    branches: tuple[FeedbackBranch, ...]
    rho_before_real: Matrix
    rho_before_imag: Matrix
    rho_after_real: Matrix
    rho_after_imag: Matrix
    pointer_before: tuple[float, ...]
    pointer_after: tuple[float, ...]
    purity_after: float
    coherence_after: float | None  # |ρ₀₁| after, for one system qubit
    success: float | None  # P(pointer = goal) after the feedback
    omitted_branches: int = 0  # possible records beyond MAX_LOGGED_BRANCHES, not listed
    omitted_probability: float = 0.0  # their total probability (all are still applied)


def state_hash(rho: npt.ArrayLike) -> str:
    """Short, stable fingerprint of a density matrix (rounded to 1e-10)."""
    rounded = np.round(np.asarray(rho, dtype=np.complex128), HASH_DECIMALS) + 0.0
    return hashlib.sha256(np.ascontiguousarray(rounded).tobytes()).hexdigest()[:HASH_LENGTH]


def apply_action(rho_s: ComplexArray, action: str, target: int, n_system: int) -> ComplexArray:
    """Apply the named action channel to qubit ``target`` of the system state."""
    return kraus_sum(rho_s, list(action_kraus(action)), target, n_system)


def _readout_matrix(errors: list[float]) -> FloatArray:
    """P(d | d′) for independent bit flips, bits in fragment order (MSB first)."""
    matrix: FloatArray = np.ones((1, 1), dtype=np.float64)
    for e in errors:
        matrix = np.asarray(
            np.kron(matrix, np.array([[1 - e, e], [e, 1 - e]], dtype=np.float64)), dtype=np.float64
        )
    return matrix


def _true_outcome_states(
    gs: GlobalState, n_s: int, fragment: list[int], angle: float
) -> ComplexArray:
    """Tr_{S̄}[Π_d′ ρ Π_d′] for every true fragment outcome d′, shape (dm, ds, ds).

    Pure states stay vectors (cost O(2^n · 2^n_s)); only mixed states, which the density
    cap already bounds, are reduced to ρ_{S∪F}."""
    n = gs.n_qubits
    keep = list(range(n_s)) + fragment
    ds, dm = 2**n_s, 2 ** len(fragment)
    if gs.is_pure:
        psi = gs.state
        if angle != 0.0:
            for q in fragment:
                psi = apply_single(psi, ry(-angle), q, n)
        rest = [q for q in range(n) if q not in keep]
        amplitudes = np.transpose(psi.reshape([2] * n), keep + rest).reshape(ds, dm, -1)
        return np.asarray(
            np.einsum("akr,bkr->kab", amplitudes, amplitudes.conj()), dtype=np.complex128
        )
    rho = partial_trace(gs.state, keep, n)
    if angle != 0.0:
        for j in range(len(fragment)):
            rho = apply_single_density(rho, ry(-angle), n_s + j, len(keep))
    blocks = rho.reshape(ds, dm, ds, dm)
    return np.stack([blocks[:, k, :, k] for k in range(dm)])


def _conditional_states(
    gs: GlobalState, config: ExperimentConfig, fragment: list[int], angle: float, eps: float
) -> ComplexArray:
    """σ_d for every record d: shape (records, 2^n_s, 2^n_s), unnormalised."""
    true = _true_outcome_states(gs, config.system.n_qubits, fragment, angle)
    readout = _readout_matrix([eps] * len(fragment))
    return np.asarray(np.einsum("dk,kab->dab", readout, true), dtype=np.complex128)


def _decide(fb: FeedbackConfig, belief: FloatArray, delta: float) -> Decision:
    if fb.mode == "open":
        return Decision("open loop", fb.open_action)
    best = float(np.max(belief))
    if fb.confident_only and best < 1 - delta - KNOW_TOL:
        return Decision(f"max posterior {best:.3f} < {1 - delta:g}: default", fb.default_action)
    tied = [int(v) for v in np.flatnonzero(belief >= best - MAP_TIE_TOL)]
    guess = tied[0]
    action = fb.rules.get(guess, fb.default_action)
    if len(tied) > 1:
        values = ", ".join(str(v) for v in tied)
        return Decision(f"MAP x̂={guess} (tie between {values}; lowest chosen)", action)
    return Decision(f"MAP x̂={guess} (posterior {best:.3f})", action)


def _matrix(values: npt.NDArray[np.float64]) -> Matrix:
    return tuple(tuple(float(v) for v in row) for row in values)


def feedback_section(gs: GlobalState, config: ExperimentConfig, t: int) -> FeedbackSection | None:
    fb = config.feedback
    if fb is None:
        return None
    index = [o.name for o in config.observers].index(fb.observer)
    observer = config.observers[index]
    fragment = [config.global_index(ref) for ref in observer.fragment]
    alone = config.model_copy(update={"observers": (observer,), "filters": (), "feedback": None})
    lik = likelihoods(joint_distribution(gs, alone))[0]
    beliefs = posterior_table(np.asarray(config.prior_for(observer), dtype=np.float64), lik)
    sigma = _conditional_states(gs, config, fragment, observer.basis_angle, observer.readout_error)
    n_s = config.system.n_qubits
    target = QubitRef.parse(fb.target).index
    branches, after = [], np.zeros_like(sigma[0])
    for d, sigma_d in enumerate(sigma):
        decision = _decide(fb, beliefs[d], config.analysis.delta)
        acted = apply_action(sigma_d, decision.action, target, n_s)
        after = after + acted
        p = float(np.trace(sigma_d).real)
        if p <= TABLE_FLOOR:
            continue
        record = format(d, f"0{len(fragment)}b") if fragment else ""
        branches.append(
            (
                d,
                FeedbackBranch(
                    record,
                    p,
                    tuple(float(b) for b in beliefs[d]),
                    decision,
                    Intervention(
                        f"{decision.action} on {fb.target}",
                        state_hash(sigma_d / p),
                        state_hash(acted / p),
                    ),
                ),
            )
        )
    kept = sorted(
        sorted(branches, key=lambda item: -item[1].probability)[:MAX_LOGGED_BRANCHES],
        key=lambda item: item[0],
    )
    logged = tuple(branch for _, branch in kept)
    omitted_probability = max(
        0.0, float(np.trace(sigma.sum(axis=0)).real) - sum(b.probability for b in logged)
    )
    before = sigma.sum(axis=0)
    pointer_after = tuple(float(v) for v in np.clip(np.diagonal(after).real, 0.0, None))
    return FeedbackSection(
        observer=fb.observer,
        mode=fb.mode,
        policy=fb.describe(),
        t=t,
        target=fb.target,
        goal=fb.goal,
        branches=logged,
        rho_before_real=_matrix(before.real),
        rho_before_imag=_matrix(before.imag),
        rho_after_real=_matrix(after.real),
        rho_after_imag=_matrix(after.imag),
        pointer_before=tuple(float(v) for v in np.clip(np.diagonal(before).real, 0.0, None)),
        pointer_after=pointer_after,
        purity_after=float(np.trace(after @ after).real),
        coherence_after=float(abs(after[0, 1])) if n_s == 1 else None,
        success=None if fb.goal is None else pointer_after[fb.goal],
        omitted_branches=len(branches) - len(logged),
        omitted_probability=omitted_probability,
    )
