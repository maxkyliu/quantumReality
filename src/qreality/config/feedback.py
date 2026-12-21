"""Feedback configuration (FR-09): which observer acts, its policy and its goal.

Closed loop: the observer's MAP estimate x̂ of the pointer value selects ``rules[x̂]``
(``default_action`` for values without a rule, and for records where it is not confident
when ``confident_only`` is set). Open loop: ``open_action`` regardless of the record, the
control experiment for Experiment 6.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

# the fixed action set; physics/actions.py gives each one its Kraus operators
ActionName = Literal["identity", "flip", "phase_flip", "reset_zero", "reset_plus"]
PointerValue = Annotated[int, Field(ge=0)]


class FeedbackConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    observer: str = Field(min_length=1)
    mode: Literal["closed", "open"] = "closed"
    rules: dict[PointerValue, ActionName] = Field(default_factory=dict)
    default_action: ActionName = "identity"
    confident_only: bool = False
    open_action: ActionName = "identity"
    target: str = "S0"  # the system qubit the action acts on
    goal: StrictInt | None = Field(default=None, ge=0)  # pointer value control aims for

    def describe(self) -> str:
        if self.mode == "open":
            return f"open loop: {self.open_action} on {self.target}"
        rules = ", ".join(f"x̂={v} → {a}" for v, a in sorted(self.rules.items()))
        extra = " (only when confident)" if self.confident_only else ""
        return f"closed loop by {self.observer}: {rules or 'no rules'}{extra}"
