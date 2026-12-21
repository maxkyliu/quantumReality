"""Observers and Consensus pages."""

from __future__ import annotations

import math

import streamlit as st

from qreality.experiments import (
    ConsensusParams,
    ConsensusResult,
    RunResult,
    run_consensus,
    run_experiment,
)
from qreality.experiments.consensus import stage_rows
from qreality.ui import charts
from qreality.ui.builder import BuilderForm, config_from_form
from qreality.ui.format import fmt
from qreality.ui.layout import badge, metrics

EVIDENCE_ROWS = 20
SWEEP_THETAS = tuple(math.pi * k / 8 for k in range(1, 9))


def observers_page(result: RunResult) -> None:
    badge("observer")
    st.header("Observer inference")
    section = result.observer
    if section is None:
        st.info("This configuration has no observers.")
        return
    if section.exact is not None:
        exact = section.exact
        metrics(
            [
                ("Agreement", fmt(exact.agreement), "1 − mean pairwise total-variation distance"),
                ("K (group)", fmt(exact.knowledge), "Mean posterior on the true value"),
                (
                    "C* (informed consensus)",
                    fmt(exact.informed_consensus),
                    "P(every observer's posterior on the truth ≥ 1 − δ)",
                ),
                ("Knowing fraction", fmt(exact.knowing_fraction), None),
            ]
        )
    st.dataframe(
        [
            {
                "observer": o.name,
                "reads": ", ".join(o.fragment) or "nothing",
                "basis angle": o.basis_angle,
                "readout error": o.readout_error,
                "read at step": o.step,
                "K": o.knowledge,
                "P(knows)": o.p_knows,
                "status": o.status,
            }
            for o in section.observers
        ],
        hide_index=True,
    )
    left, right = st.columns(2)
    for column, figure in (
        (left, charts.observer_knowledge(result)),
        (right, charts.posterior_spread(result)),
    ):
        if figure is not None:
            column.plotly_chart(figure, width="stretch")
    timeline = charts.timeline(result)
    if timeline is not None and any(e.delivery_time != e.record_time for e in section.schedule):
        st.plotly_chart(timeline, width="stretch")
    if section.filters:
        st.subheader("Filters (selection effects, not changes to the process)")
        st.dataframe(
            [
                {
                    "filter": f.name,
                    "keeps": f.description,
                    "selection rate": f.selection_rate,
                    "kept": f.n_selected,
                    "excluded": f.n_excluded,
                    "P(x) full": " / ".join(fmt(p) for p in f.full_pointer),
                    "P(x) kept": "—"
                    if f.conditional_pointer is None
                    else " / ".join(fmt(p) for p in f.conditional_pointer),
                }
                for f in section.filters
            ],
            hide_index=True,
        )
    st.subheader(f"Evidence log (first {EVIDENCE_ROWS} trials)")
    st.dataframe(
        [
            {
                "trial": t.index,
                "true value": t.true_value,
                **{f"{o.observer} record": o.record or "—" for o in t.observations},
                **{f"{o.observer} P(truth)": o.posterior[t.true_value] for o in t.observations},
            }
            for t in section.trials[:EVIDENCE_ROWS]
        ],
        hide_index=True,
    )


def _heading(key: str) -> str:
    text = key.replace("_", " ")
    return text[0].upper() + text[1:]


@st.cache_data(show_spinner=False)
def _redundancy_sweep() -> list[tuple[float | None, float]]:
    """C* against R₀.₁ for the ideal-form model as θ grows (fixed, so cached)."""
    points = []
    for theta in SWEEP_THETAS:
        form = BuilderForm(theta=theta)
        result = run_experiment(config_from_form(form), analyse_timeline=False)
        if result.observer is None or result.observer.exact is None:
            raise ValueError("the sweep model must have observers with exact metrics")
        redundancy = None if result.records is None else result.records.headline_redundancy
        points.append((redundancy, result.observer.exact.informed_consensus))
    return points


def _compute() -> tuple[ConsensusResult, list[tuple[float | None, float]]]:
    return run_consensus(ConsensusParams()), _redundancy_sweep()


def _run() -> None:
    try:
        st.session_state["consensus"], st.session_state["consensus_sweep"] = _compute()
        st.session_state["error"] = None
    except (ValueError, MemoryError) as exc:
        st.session_state["error"] = f"Experiment 8 failed: {exc}"


def consensus_page() -> None:
    badge("observer")
    st.header("Consensus formation (Experiment 8)")
    st.markdown(
        "A record spreads from S to A, from A's copy to B, then from B's copy to C. "
        "Agreement alone cannot tell *everyone agrees because no one knows* from "
        "*everyone agrees because all know*; K and C* can."
    )
    st.button("Run Experiment 8", key="run_consensus", type="primary", on_click=_run)
    result = st.session_state.get("consensus")
    if result is None:
        return
    rows = [{_heading(k): v for k, v in row.items()} for row in stage_rows(result)]
    st.dataframe(rows, hide_index=True)
    left, right = st.columns(2)
    left.plotly_chart(charts.consensus_stages(result), width="stretch")
    right.markdown(
        ":orange-background[**Environmental records**] → "
        ":green-background[**Observer inference**] — this chart links the two layers"
    )
    right.plotly_chart(
        charts.consensus_vs_redundancy(st.session_state["consensus_sweep"], len(result.observers)),
        width="stretch",
    )
    st.caption(
        "Right: the ideal model with 6 environment qubits and three 2-qubit observers, "
        "θ from π/8 to π. C* climbs toward 1 as R grows past the number of observers."
    )
