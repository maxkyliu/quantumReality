"""Builder, Physical and Records pages."""

from __future__ import annotations

import streamlit as st

from qreality.experiments import RunResult
from qreality.ui import charts
from qreality.ui.builder import NOISE_KINDS, OBSERVER_NAMES, SYSTEM_STATES
from qreality.ui.format import fmt
from qreality.ui.layout import badge, metrics
from qreality.ui.state import on_apply_click, on_import_yaml


def _observer_inputs(name: str) -> None:
    cols = st.columns(5)
    cols[0].number_input(
        f"{name}: first qubit", min_value=0, max_value=11, step=1, key=f"obs_{name}_first"
    )
    cols[1].number_input(
        f"{name}: qubits read", min_value=0, max_value=12, step=1, key=f"obs_{name}_size"
    )
    cols[2].number_input(
        f"{name}: basis angle / π",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        key=f"obs_{name}_angle",
        help="0 reads Z (the pointer basis), 0.5 reads X",
    )
    cols[3].number_input(
        f"{name}: readout error", min_value=0.0, max_value=0.5, step=0.01, key=f"obs_{name}_readout"
    )
    cols[4].number_input(
        f"{name}: delivery delay", min_value=0, max_value=50, step=1, key=f"obs_{name}_delay"
    )


def _form() -> None:
    st.subheader("Model")
    c = list(st.columns(4))
    c[0].number_input(
        "Coupling θ / π",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        key="theta_over_pi",
        help="1 copies the pointer value perfectly; 0 does nothing",
    )
    c[1].number_input("Environment qubits N", min_value=1, max_value=12, step=1, key="n_env")
    c[2].selectbox("System starts in", SYSTEM_STATES, key="system_state")
    c[3].number_input("Trials", min_value=1, max_value=50_000, step=500, key="n_trials")
    st.subheader("Noise")
    c = list(st.columns([1, 1, 2]))
    c[0].selectbox("Channel", NOISE_KINDS, key="noise_kind")
    c[1].number_input("Strength p", min_value=0.0, max_value=1.0, step=0.05, key="noise_p")
    c[2].text_input(
        "On environment qubits",
        key="noise_qubits",
        help="Indices separated by commas, e.g. 4,5. Empty means every qubit.",
    )
    st.subheader("Observers")
    st.number_input(
        "Number of observers", min_value=0, max_value=len(OBSERVER_NAMES), step=1, key="n_observers"
    )
    for name in OBSERVER_NAMES[: int(st.session_state["n_observers"])]:
        _observer_inputs(name)
    st.number_input("Seed", min_value=0, step=1, key="seed")
    st.button("Apply changes", key="apply", type="primary", on_click=on_apply_click)


def builder_page() -> None:
    st.header("Model builder")
    if st.session_state["form_editable"]:
        _form()
    else:
        st.info(
            "This configuration uses settings the form cannot show (for example staged "
            "couplings). Edit it as YAML below."
        )
    with st.expander("Configuration as YAML", expanded=not st.session_state["form_editable"]):
        st.text_area("YAML", key="yaml", height=360, label_visibility="collapsed")
        st.button("Import YAML", key="import_yaml", on_click=on_import_yaml)


def physical_page(result: RunResult) -> None:
    badge("physical")
    st.header("Physical model")
    end = result.physical.steps[-1].system
    metrics(
        [
            (
                "|ρ₀₁| (final)",
                fmt(end.pointer_coherence),
                "Off-diagonal of ρ_S in the pointer basis",
            ),
            ("Purity (final)", fmt(end.purity), "Tr ρ_S²: 1 pure, 1/2 maximally mixed"),
            ("H(S) (final, bits)", fmt(end.entropy), "von Neumann entropy of the system"),
        ]
    )
    st.caption(f"Computed as a {result.physical.representation}; every value is exact.")
    st.plotly_chart(charts.physical_steps(result), width="stretch")
    last = len(result.physical.steps) - 1
    if st.session_state.get("step", last) > last:  # a new result may have fewer steps
        st.session_state["step"] = last
    st.session_state.setdefault("step", last)
    step = st.slider("Step", 0, last, key="step") if last > 0 else 0
    left, right = st.columns(2)
    left.plotly_chart(charts.density_heatmap(result, step), width="stretch")
    bloch = charts.bloch_components(result)
    if bloch is not None:
        right.plotly_chart(bloch, width="stretch")
    st.dataframe(
        [
            {
                "step": s.index,
                "operation": s.label,
                "|ρ₀₁|": s.system.pointer_coherence,
                "purity": s.system.purity,
                "H(S)": s.system.entropy,
            }
            for s in result.physical.steps
        ],
        hide_index=True,
    )


def records_page(result: RunResult) -> None:
    badge("records")
    st.header("Environmental records")
    records = result.records
    if records is None:
        st.info("The records layer was not analysed for this run.")
        return
    delta = fmt(records.headline_delta)
    metrics(
        [
            (
                f"R_{delta}",
                fmt(records.headline_redundancy),
                "How many disjoint fragments each hold (1 − δ) of H(Π_S); — means none does",
            ),
            ("H(Π_S) (bits)", fmt(records.profile.pointer_entropy), "Entropy of the pointer value"),
            (
                "R is",
                "exact" if records.exact else "an estimate",
                "Exact when every fragment's I_acc lower bound is an exact average; otherwise "
                "fragments were sampled or measured approximately",
            ),
        ]
    )
    figure = charts.records_profile(result)
    if figure is not None:
        st.plotly_chart(figure, width="stretch")
    st.dataframe(
        [
            {
                "m": r.m,
                "fragments": r.n_fragments,
                "I(S:F)": r.mutual_information,
                "χ (upper)": r.accessible_upper,
                "I_acc lower": r.accessible_lower,
            }
            for r in records.profile.rows
        ],
        hide_index=True,
    )
