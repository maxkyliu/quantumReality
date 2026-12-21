"""The four ready-made MVP scenarios, loadable with one click."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import qreality.experiments
from qreality.config import ExperimentConfig, load_config

LIBRARY = Path(qreality.experiments.__file__).parent / "library"


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    summary: str


SCENARIOS = (
    Scenario(
        "mvp_1_no_interaction",
        "1 · No interaction",
        "Baseline: S never touches the environment, so nothing is recorded or learned.",
    ),
    Scenario(
        "mvp_2_ideal_records",
        "2 · Ideal redundant records",
        "Every environment qubit gets a perfect copy: full decoherence, R = N, consensus.",
    ),
    Scenario(
        "mvp_3_partial_noisy",
        "3 · Partial, noisy records",
        "Partial coupling, dephasing and imperfect detectors: uncertainty and disagreement.",
    ),
    Scenario(
        "mvp_4_consensus",
        "4 · Consensus formation",
        "Experiment 8: a record spreads from observer to observer until all agree.",
    ),
    Scenario(
        "exp6_feedback",
        "5 · Feedback control",
        "Experiment 6: observer A flips S when its best guess is 1, an explicit logged action.",
    ),
)
SCENARIO_KEYS = tuple(s.key for s in SCENARIOS)


def scenario(key: str) -> Scenario:
    for item in SCENARIOS:
        if item.key == key:
            return item
    raise ValueError(f"unknown scenario {key!r}; choose one of {SCENARIO_KEYS}")


def load_scenario(key: str) -> ExperimentConfig:
    return load_config(LIBRARY / f"{scenario(key).key}.yaml")
