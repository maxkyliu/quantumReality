"""Streamlit entry point: ``qreality ui`` or ``streamlit run src/qreality/ui/app.py``.

The app only reads ``RunResult`` objects; every number on screen comes from the core.
"""

from __future__ import annotations

import streamlit as st

from qreality.ui import state
from qreality.ui.report import headline
from qreality.ui.scenarios import SCENARIO_KEYS, scenario
from qreality.ui.view_export import explain_page, export_page
from qreality.ui.view_feedback import feedback_page
from qreality.ui.view_model import builder_page, physical_page, records_page
from qreality.ui.view_observers import consensus_page, observers_page

PAGES = (
    "Builder",
    "Physical",
    "Records",
    "Observers",
    "Feedback",
    "Consensus",
    "Export",
    "Explain",
)
NEEDS_RESULT = {"Physical", "Records", "Observers", "Feedback", "Export"}


def sidebar() -> str:
    with st.sidebar:
        st.title("Quantum reality")
        st.caption("Decoherence, Quantum Darwinism and observer inference")
        st.selectbox(
            "Scenario", SCENARIO_KEYS, key="scenario", format_func=lambda key: scenario(key).label
        )
        st.caption(scenario(st.session_state["scenario"]).summary)
        st.button("Load scenario", key="load", on_click=state.on_load, width="stretch")
        st.divider()
        config = st.session_state["config"]
        st.markdown(f"**Current:** `{config.name}` · {config.idealisation} model")
        st.button("Run", key="run", type="primary", on_click=state.on_run, width="stretch")
        result = st.session_state.get("result")
        if result is not None:
            st.caption(headline(result))
            if state.stale():
                st.warning("The configuration changed since this run. Press Run.")
        if state.form_pending():
            st.warning("Builder changes not applied yet. Run applies them first.")
        if state.yaml_pending():
            st.warning("YAML edits not imported yet. Press Import YAML in the Builder.")
        st.divider()
        page: str = st.radio("Page", PAGES, key="page")
    return page


def main() -> None:
    st.set_page_config(page_title="Quantum reality", layout="wide")
    state.init()
    page = sidebar()
    error = st.session_state.get("error")
    if error:
        st.error(error)
    if page == "Builder":
        builder_page()
    elif page == "Consensus":
        consensus_page()
    elif page == "Explain":
        explain_page()
    else:
        result = st.session_state.get("result")
        if result is None:
            st.info("Press **Run** in the sidebar to simulate the current configuration.")
            return
        {
            "Physical": physical_page,
            "Records": records_page,
            "Observers": observers_page,
            "Feedback": feedback_page,
            "Export": export_page,
        }[page](result)


main()
