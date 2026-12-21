"""Feedback page (Experiment 6, FR-09)."""

from __future__ import annotations

import streamlit as st

from qreality.experiments import RunResult
from qreality.ui import charts
from qreality.ui.format import fmt
from qreality.ui.layout import badge, metrics

HOW_TO = """
This configuration has no feedback. Add a `feedback` block in the Builder's YAML, for example:

```yaml
feedback:
  observer: A
  mode: closed          # or open: the same action whatever A saw
  rules: {0: identity, 1: flip}
  goal: 0
```

Actions: identity, flip (X), phase_flip (Z), reset_zero, reset_plus.
"""


def feedback_page(result: RunResult) -> None:
    badge("feedback")
    st.header("Feedback")
    fb = result.feedback
    if fb is None:
        st.info("This run has no feedback.")
        st.markdown(HOW_TO)
        return
    st.markdown(f"**Policy:** {fb.policy}. Acts at t = {fb.t}, after the last operation.")
    tiles: list[tuple[str, str, str | None]] = []
    if fb.goal is not None:
        tiles += [
            (f"P(x = {fb.goal}) before", fmt(fb.pointer_before[fb.goal]), None),
            (f"P(x = {fb.goal}) after", fmt(fb.success), "Control success"),
        ]
    tiles += [
        ("Purity after", fmt(fb.purity_after), "Tr ρ_S² after the action"),
        ("|ρ₀₁| after", fmt(fb.coherence_after), None),
    ]
    metrics(tiles)
    figure = charts.feedback_pointer(result)
    if figure is not None:
        st.plotly_chart(figure, width="stretch")
    st.subheader("Action log, one row per possible record")
    st.caption(
        "Belief (observer inference), decision (policy) and intervention (physical channel) "
        "are kept apart. The hashes fingerprint the normalised ρ_S of each branch; they "
        "differ only where a non-identity channel acted."
    )
    if fb.omitted_branches:
        st.caption(
            f"Showing the {len(fb.branches)} most probable records; {fb.omitted_branches} "
            f"more (total probability {fmt(fb.omitted_probability)}) were applied but not listed."
        )
    n_values = len(fb.pointer_before)
    st.dataframe(
        [
            {
                "Record": b.record or "—",
                "Probability": b.probability,
                **{f"Belief P(x={x})": b.belief[x] for x in range(n_values)},
                "Decision": b.decision.trigger,
                "Action": b.decision.action,
                "Channel": b.intervention.channel,
                "ρ_S before": b.intervention.rho_before,
                "ρ_S after": b.intervention.rho_after,
            }
            for b in fb.branches
        ],
        hide_index=True,
    )
