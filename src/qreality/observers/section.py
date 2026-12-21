"""Assemble the observer section of a run: exact metrics, sampled trials, summaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qreality.config import ExperimentConfig
from qreality.information import GlobalState, global_state
from qreality.observers.filtering import FilterReport, filter_reports
from qreality.observers.inference import likelihoods, observer_marginal, posterior_table
from qreality.observers.joint import FloatArray, JointTable, joint_distribution, observation_steps
from qreality.observers.metrics import ConsensusMetrics, exact_metrics, knows
from qreality.observers.schedule import (
    ScheduleEntry,
    TimelinePoint,
    build_timeline,
    schedule_entries,
)
from qreality.observers.trials import Estimate, Trial, sample_trials

# Above this many joint outcomes, metrics are estimated from trials only.
MAX_EXACT_OUTCOMES = 2**20
KNOWS_STATE = "Knows state"
UNCERTAIN = "Uncertain"


@dataclass(frozen=True)
class ObserverSummary:
    """One observer's exact standing. ``p_knows`` is P(posterior on truth ≥ 1 − δ); the
    observer *knows the state* when that probability is itself at least 1 − δ."""

    name: str
    fragment: tuple[str, ...]
    basis_angle: float
    readout_error: float
    step: int
    knowledge: float
    p_knows: float
    status: str


@dataclass(frozen=True)
class ObserverSection:
    delta: float
    n_trials: int  # trials behind ``sampled``; ``trials`` logs at most MAX_LOGGED_TRIALS
    n_joint_outcomes: int
    exact: ConsensusMetrics | None  # None when the table is too large to enumerate
    sampled: dict[str, Estimate]
    observers: tuple[ObserverSummary, ...]
    trials: tuple[Trial, ...]
    schedule: tuple[ScheduleEntry, ...] = ()
    timeline: tuple[TimelinePoint, ...] = ()  # empty unless per-step availability was given
    filters: tuple[FilterReport, ...] = ()


def _summary(
    config: ExperimentConfig,
    table: JointTable,
    index: int,
    post: FloatArray,
    step: int,
) -> ObserverSummary:
    observer = config.observers[index]
    delta = config.analysis.delta
    joint = observer_marginal(table, index)  # (x, d)
    on_truth = post.T  # (x, d): posterior on x after record d
    p_knows = float((joint * knows(on_truth, delta)).sum())
    return ObserverSummary(
        name=observer.name,
        fragment=tuple(str(ref) for ref in observer.fragment),
        basis_angle=observer.basis_angle,
        readout_error=observer.readout_error,
        step=step,
        knowledge=float((joint * on_truth).sum()),
        p_knows=p_knows,
        status=KNOWS_STATE if p_knows >= 1 - delta - 1e-12 else UNCERTAIN,
    )


def observer_section(
    config: ExperimentConfig,
    state: GlobalState | None = None,
    availability: list[tuple[float, ...]] | None = None,
) -> ObserverSection | None:
    """Observer inference on the final state (or ``state``); None without observers.

    ``availability[s]`` (from ``schedule.available_knowledge`` after each step s) adds the
    delayed-access timeline. Never modifies the physical state: every operation returns
    new arrays.
    """
    if not config.observers:
        return None
    steps = observation_steps(config)
    gs = state if state is not None else global_state(config)
    table = joint_distribution(gs, config)
    posts = [
        posterior_table(np.asarray(config.prior_for(o), dtype=np.float64), lik)
        for o, lik in zip(config.observers, likelihoods(table), strict=True)
    ]
    delta = config.analysis.delta
    size = int(table.probs.size)
    enumerable = size <= MAX_EXACT_OUTCOMES
    exact = exact_metrics(table, posts, delta) if enumerable else None
    trials, sampled, drawn = sample_trials(table, posts, steps, config.n_trials, config.seed, delta)
    schedule = schedule_entries(config, steps)
    timeline = (
        ()
        if availability is None
        else build_timeline(config, table, posts, schedule, availability, enumerable)
    )
    return ObserverSection(
        delta=delta,
        n_trials=config.n_trials,
        n_joint_outcomes=size,
        exact=exact,
        sampled=sampled,
        observers=tuple(_summary(config, table, i, post, steps[i]) for i, post in enumerate(posts)),
        trials=trials,
        schedule=schedule,
        timeline=timeline,
        filters=filter_reports(config, table, posts, drawn, enumerable),
    )
