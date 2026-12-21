"""Declared post-selection conditions for Experiment 5 (filtering).

A filter keeps the trials where one observer's outcome meets a condition:

* ``record``: the observer saw exactly ``value``, a bit string in fragment order;
* ``map``: the observer's most probable pointer value is ``value``;
* ``confident``: the observer's largest posterior is at least 1 − δ (no ``value``).

Filters only select. They never change the physical state or the unfiltered results.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

FilterKind = Literal["record", "map", "confident"]


class FilterConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    observer: str = Field(min_length=1)
    kind: FilterKind
    value: str | StrictInt | None = None

    @model_validator(mode="after")
    def _value_matches_kind(self) -> FilterConfig:
        if self.kind == "confident":
            if self.value is not None:
                raise ValueError(f"filter {self.name}: kind 'confident' takes no value")
            return self
        if self.value is None:
            raise ValueError(f"filter {self.name}: kind {self.kind!r} needs a value")
        if self.kind == "record":
            if not isinstance(self.value, str) or set(self.value) - {"0", "1"}:
                raise ValueError(f"filter {self.name}: a record value is a string of 0 and 1")
        elif not isinstance(self.value, int) or self.value < 0:
            raise ValueError(f"filter {self.name}: a map value is a non-negative pointer value")
        return self

    def describe(self) -> str:
        if self.kind == "record":
            return f"{self.observer} recorded {self.value}"
        if self.kind == "map":
            return f"{self.observer}'s best guess is {self.value}"
        return f"{self.observer} is confident"
