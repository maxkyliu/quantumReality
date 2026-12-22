"""Expected results for the experiment library, checked by ``qreality verify`` and CI.

``expected_results.yaml`` lists, for every library file, values that a run must reproduce.
Each check says where its number comes from:
- ``oracle``: a closed form (docs/spec/reference_results.md, definitions.md);
- ``regression``: a simulation value pinned at a fixed seed, with no closed form.
The split is what docs/validation.md and the D8 report use to keep reproduced theory
apart from simulation observations.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from qreality.config import load_config
from qreality.config.angles import parse_angle
from qreality.experiments.consensus import load_consensus, run_consensus, stage_rows
from qreality.experiments.runner import run_experiment
from qreality.experiments.sweeps import load_sweep, run_sweep

LIBRARY_DIR = Path(__file__).parent / "library"
DEFAULT_EXPECTATIONS = Path(__file__).parent / "expected_results.yaml"
DEFAULT_TOL = 1e-9
Expected = float | str | None
Row = Mapping[str, Any]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Check(_Frozen):
    """One expected value: a dotted path into result.json (runs) or a column of the row
    picked by ``where`` (sweeps and consensus stages)."""

    value: str = Field(min_length=1)
    where: dict[str, float | int | str] = Field(default_factory=dict)
    expect: Expected
    tol: float = Field(default=DEFAULT_TOL, gt=0)
    source: Literal["oracle", "regression"]
    note: str = ""

    def passes(self, actual: object) -> bool:
        if self.expect is None or isinstance(self.expect, str):
            return actual == self.expect
        if isinstance(actual, bool) or not isinstance(actual, numbers.Real):
            return False
        return math.isclose(float(actual), self.expect, rel_tol=0.0, abs_tol=self.tol)


class Entry(_Frozen):
    file: str = Field(min_length=1)
    kind: Literal["run", "sweep", "consensus"]
    checks: tuple[Check, ...] = Field(min_length=1)


class Expectations(_Frozen):
    entries: tuple[Entry, ...]


@dataclass(frozen=True)
class Outcome:
    file: str
    check: Check
    actual: object
    passed: bool

    @property
    def source(self) -> str:
        return self.check.source

    def label(self) -> str:
        where = ", ".join(f"{k}={v}" for k, v in self.check.where.items())
        return f"{self.check.value} [{where}]" if where else self.check.value

    def describe(self) -> str:
        status = "ok  " if self.passed else "FAIL"
        expect = self.check.expect
        margin = f" ± {self.check.tol:g}" if isinstance(expect, float) else ""
        return (
            f"{status} {self.file}: {self.label()} = {_show(self.actual)} "
            f"(expected {_show(expect)}{margin}, {self.source})"
        )


def _show(value: object) -> str:
    return f"{value:.6g}" if isinstance(value, float) else repr(value)


def load_expectations(path: str | Path = DEFAULT_EXPECTATIONS) -> Expectations:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Expectations.model_validate(data)


def lookup(data: Any, path: str) -> Any:
    """Follow a dotted path through dicts and lists; list indices may be negative."""
    node = data
    for part in path.split("."):
        try:
            node = node[int(part)] if isinstance(node, list | tuple) else node[part]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ValueError(f"no value at {path!r}") from None
    return node


def _same(actual: object, wanted: float | int | str) -> bool:
    # exact equality first; then a text such as "pi/2" or "0.5" matches the number it names.
    # _pick needs exactly one matching row, so a loose match still fails loudly.
    if actual == wanted:
        return True
    try:
        number = parse_angle(wanted)  # "pi/2" in a where clause matches 1.5707…
    except (ValueError, TypeError):
        return False
    return isinstance(actual, numbers.Real) and math.isclose(float(actual), number, abs_tol=1e-12)


def _pick(rows: Sequence[Row], check: Check, file: str) -> Row:
    found = [r for r in rows if all(_same(r.get(k), v) for k, v in check.where.items())]
    if len(found) != 1:
        raise ValueError(f"{file}: where {check.where} matches {len(found)} rows, expected 1")
    return found[0]


def _evaluate(entry: Entry, library: Path) -> list[Outcome]:
    path = library / entry.file
    if not path.is_file():
        raise ValueError(f"expected results name {entry.file}, which is not in the library")
    outcomes = []
    if entry.kind == "run":
        data = run_experiment(load_config(path)).to_dict()
        for check in entry.checks:
            actual = lookup(data, check.value)
            outcomes.append(Outcome(entry.file, check, actual, check.passes(actual)))
        return outcomes
    rows: Sequence[Row]
    if entry.kind == "sweep":
        rows = run_sweep(load_sweep(path)).rows
    else:
        rows = stage_rows(run_consensus(load_consensus(path)))
    for check in entry.checks:
        actual = lookup(_pick(rows, check, entry.file), check.value)
        outcomes.append(Outcome(entry.file, check, actual, check.passes(actual)))
    return outcomes


def verify_library(
    expectations: str | Path = DEFAULT_EXPECTATIONS,
    only: str | None = None,
    library: Path = LIBRARY_DIR,
) -> list[Outcome]:
    """Run every library entry named in ``expectations`` (or the one whose file stem is
    ``only``) and compare each checked value; nothing is written to disk."""
    entries = load_expectations(expectations).entries
    if only is not None:
        entries = tuple(e for e in entries if Path(e.file).stem == only)
        if not entries:
            raise ValueError(f"no library entry is called {only!r}")
    return [outcome for entry in entries for outcome in _evaluate(entry, library)]
