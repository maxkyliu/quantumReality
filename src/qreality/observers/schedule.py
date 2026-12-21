"""Experiment 4, delayed access: when a record exists against when an observer has it.

The physics never waits. An observer's record *exists* from its record time: the step at
which it reads its fragment, by default the last step acting on that fragment. The record
is then *delivered* ``delivery_delay`` steps later, a classical latency. Until delivery
the observer's belief is its prior; from delivery on it is the posterior given the record.

The timeline runs from t = 0 to the last delivery (or the last physical step, whichever
is later). Physical steps advance with t; after the last one the state no longer changes.
At each t it reports:

* ``available``: the knowledge K each observer *could* have if it read its fragment now
  (with the pointer value measured at the same time), i.e. what the physics offers;
* ``belief``: the knowledge K each observer actually has, given what has been delivered;
* the group's agreement, K and C* under the delivered beliefs (exact; None if the joint
  table is too large to enumerate).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qreality.config import ExperimentConfig
from qreality.information import GlobalState
from qreality.observers.inference import (
    expected_posterior_on_truth,
    likelihoods,
    observer_marginal,
    posterior_table,
    prior_posteriors,
)
from qreality.observers.joint import FloatArray, JointTable, joint_distribution
from qreality.observers.metrics import ConsensusMetrics, exact_metrics


@dataclass(frozen=True)
class ScheduleEntry:
    observer: str
    record_time: int
    delivery_time: int


@dataclass(frozen=True)
class TimelinePoint:
    t: int
    available: tuple[float, ...]
    delivered: tuple[bool, ...]
    belief: tuple[float, ...]
    agreement: float | None
    knowledge: float | None
    informed_consensus: float | None


def _prior(config: ExperimentConfig, index: int) -> FloatArray:
    return np.asarray(config.prior_for(config.observers[index]), dtype=np.float64)


def available_knowledge(gs: GlobalState, config: ExperimentConfig) -> tuple[float, ...]:
    """Per observer: K if it read its fragment in this state (pointer measured now too)."""
    found = []
    for index, observer in enumerate(config.observers):
        alone = config.model_copy(update={"observers": (observer,), "filters": ()})
        table = joint_distribution(gs, alone)
        (lik,) = likelihoods(table)
        post = posterior_table(_prior(config, index), lik)
        found.append(expected_posterior_on_truth(table.probs, post))
    return tuple(found)


def schedule_entries(config: ExperimentConfig, steps: tuple[int, ...]) -> tuple[ScheduleEntry, ...]:
    return tuple(
        ScheduleEntry(o.name, step, step + o.delivery_delay)
        for o, step in zip(config.observers, steps, strict=True)
    )


def build_timeline(
    config: ExperimentConfig,
    table: JointTable,
    posts: list[FloatArray],
    schedule: tuple[ScheduleEntry, ...],
    availability: list[tuple[float, ...]],
    exact: bool,
) -> tuple[TimelinePoint, ...]:
    """The belief timeline; ``availability[s]`` is ``available_knowledge`` after step s."""
    last_step = len(availability) - 1
    horizon = max([last_step, *(e.delivery_time for e in schedule)])
    p_x = table.probs.reshape(table.probs.shape[0], -1).sum(axis=1)
    informed = [
        expected_posterior_on_truth(observer_marginal(table, i), post)
        for i, post in enumerate(posts)
    ]
    ignorant = [float(np.dot(p_x, _prior(config, i))) for i in range(len(posts))]
    cache: dict[tuple[bool, ...], ConsensusMetrics | None] = {}
    points = []
    for t in range(horizon + 1):
        delivered = tuple(t >= e.delivery_time for e in schedule)
        if delivered not in cache:
            current = [
                post if done else prior_posteriors(_prior(config, i), post.shape[0])
                for i, (post, done) in enumerate(zip(posts, delivered, strict=True))
            ]
            cache[delivered] = (
                exact_metrics(table, current, config.analysis.delta) if exact else None
            )
        group = cache[delivered]
        points.append(
            TimelinePoint(
                t=t,
                available=availability[min(t, last_step)],
                delivered=delivered,
                belief=tuple(
                    informed[i] if done else ignorant[i] for i, done in enumerate(delivered)
                ),
                agreement=None if group is None else group.agreement,
                knowledge=None if group is None else group.knowledge,
                informed_consensus=None if group is None else group.informed_consensus,
            )
        )
    return tuple(points)
