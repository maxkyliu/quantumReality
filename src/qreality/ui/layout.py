"""Shared page pieces: the layer badge (criterion f) and headline metrics."""

from __future__ import annotations

import streamlit as st

LAYERS = {
    "physical": ("Physical model", "blue", "what the quantum state does"),
    "records": ("Environmental records", "orange", "what the environment holds about S"),
    "observer": ("Observer inference", "green", "what observers conclude from what they read"),
    "feedback": (
        "Feedback",
        "violet",
        "an observer acts on S, only through an explicit, logged channel",
    ),
}


def badge(layer: str) -> None:
    name, colour, gloss = LAYERS[layer]
    st.markdown(f":{colour}-background[**Layer: {name}**] — {gloss}")


def metrics(items: list[tuple[str, str, str | None]]) -> None:
    """A row of (label, value, help) tiles."""
    for column, (label, value, help_text) in zip(st.columns(len(items)), items, strict=True):
        column.metric(label, value, help=help_text)
