"""Fragment-averaged information profiles and redundancy R_δ (docs/spec/definitions.md §6)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from qreality.config import ALLOWED_DELTAS, ExperimentConfig
from qreality.information.classical import shannon_entropy
from qreality.information.fragments import (
    FragmentRecord,
    GlobalState,
    fragment_record,
    global_state,
)

THRESHOLD_TOL = 1e-12


def is_permutation_symmetric(config: ExperimentConfig) -> bool:
    """True when every environment qubit is interchangeable (spec §6)."""
    n_env = config.environment.n_qubits
    if config.interaction.couplings:
        return False
    if len(set(config.environment_labels())) > 1:
        return False
    for channel in config.noise.channels:
        env = {q.index for q in channel.qubits if q.register == "E"}
        if env and len(env) != n_env:
            return False
    return True


def choose_fragments(
    n_env: int, m: int, symmetric: bool, cap: int, seed: int
) -> tuple[list[tuple[int, ...]], bool]:
    """Fragments of size ``m`` to average over, and whether the average is exact."""
    if not 1 <= m <= n_env:
        raise ValueError(f"fragment size {m} must lie in 1..{n_env}")
    if symmetric:
        return [tuple(range(m))], True
    if math.comb(n_env, m) <= cap:
        return list(combinations(range(n_env), m)), True
    rng = np.random.default_rng([seed, m])
    chosen: set[tuple[int, ...]] = set()
    ordered: list[tuple[int, ...]] = []
    while len(ordered) < cap:
        fragment = tuple(sorted(int(q) for q in rng.choice(n_env, size=m, replace=False)))
        if fragment not in chosen:
            chosen.add(fragment)
            ordered.append(fragment)
    return ordered, False


@dataclass(frozen=True)
class ProfileRow:
    """Means over fragments of size ``m``. ``*_se`` is sampling error (0 if exact).

    ``accessible_exact`` means the value is I_acc itself, not an estimate: every averaged
    fragment has a tight bracket and the average covers every fragment (or the symmetric
    representative). A sampled average is never exact.
    """

    m: int
    n_fragments: int
    exact_average: bool
    mutual_information: float
    mutual_information_se: float
    holevo: float
    holevo_se: float
    accessible_lower: float
    accessible_lower_se: float
    accessible_lower_sd: float
    accessible_upper: float
    accessible_exact: bool


@dataclass(frozen=True)
class InformationProfile:
    pointer_entropy: float
    n_env: int
    symmetric: bool
    rows: tuple[ProfileRow, ...]


def _mean_se_sd(values: list[float], exact: bool, population: int) -> tuple[float, float, float]:
    """Mean, standard error (with finite-population correction) and spread of ``values``."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    if exact or population <= 1:
        return float(arr.mean()), 0.0, sd
    correction = math.sqrt(max(population - n, 0) / (population - 1))
    return float(arr.mean()), sd / math.sqrt(n) * correction, sd


def _row(m: int, records: list[FragmentRecord], exact: bool, population: int) -> ProfileRow:
    mi, mi_se, _ = _mean_se_sd([r.mutual_information for r in records], exact, population)
    chi, chi_se, _ = _mean_se_sd([r.holevo for r in records], exact, population)
    low, low_se, low_sd = _mean_se_sd([r.accessible_lower for r in records], exact, population)
    up, _, _ = _mean_se_sd([r.accessible_upper for r in records], exact, population)
    return ProfileRow(
        m=m,
        n_fragments=len(records),
        exact_average=exact,
        mutual_information=mi,
        mutual_information_se=mi_se,
        holevo=chi,
        holevo_se=chi_se,
        accessible_lower=low,
        accessible_lower_se=low_se,
        accessible_lower_sd=low_sd,
        accessible_upper=up,
        # exact only if every fragment's bracket is tight AND the average is not a sample
        accessible_exact=exact and all(r.accessible_exact for r in records),
    )


def information_profile(
    config: ExperimentConfig, force_density: bool = False, state: GlobalState | None = None
) -> InformationProfile:
    """Fragment-averaged I(S:F), χ and I_acc for every fragment size m = 1..N."""
    gs = state if state is not None else global_state(config, force_density=force_density)
    symmetric = is_permutation_symmetric(config)
    rows = []
    for m in range(1, gs.n_env + 1):
        fragments, exact = choose_fragments(
            gs.n_env, m, symmetric, config.analysis.fragment_sample_cap, config.seed
        )
        records = [fragment_record(gs, f) for f in fragments]
        rows.append(_row(m, records, exact, math.comb(gs.n_env, m)))
    return InformationProfile(
        pointer_entropy=shannon_entropy(gs.pointer_probabilities),
        n_env=gs.n_env,
        symmetric=symmetric,
        rows=tuple(rows),
    )


def redundancy(profile: InformationProfile, delta: float) -> float | None:
    """R_δ = N / m_δ using the I_acc lower bound; None if undefined or never reached."""
    if profile.pointer_entropy <= THRESHOLD_TOL:
        return None
    target = (1.0 - delta) * profile.pointer_entropy
    for row in profile.rows:
        if row.accessible_lower >= target - THRESHOLD_TOL:
            return profile.n_env / row.m
    return None


@dataclass(frozen=True)
class RecordsSection:
    """Layer-2 output of a run: profile plus R_δ for every allowed δ (keys like "0.1")."""

    profile: InformationProfile
    redundancy: dict[str, float | None]
    headline_delta: float
    headline_redundancy: float | None
    symmetric: bool
    exact: bool  # every row is an exact I_acc average, so R_δ is not an estimate


def records_section(
    config: ExperimentConfig, force_density: bool = False, state: GlobalState | None = None
) -> RecordsSection | None:
    """The records section for ``config``; None when there is no environment."""
    if config.environment.n_qubits == 0:
        return None
    profile = information_profile(config, force_density=force_density, state=state)
    table = {str(delta): redundancy(profile, delta) for delta in ALLOWED_DELTAS}
    headline = config.analysis.delta
    return RecordsSection(
        profile=profile,
        redundancy=table,
        headline_delta=headline,
        headline_redundancy=redundancy(profile, headline),
        symmetric=profile.symmetric,
        exact=all(row.accessible_exact for row in profile.rows),
    )
