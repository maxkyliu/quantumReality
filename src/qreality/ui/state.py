"""Session state and button callbacks. Callbacks run before the script reruns, so they
may safely seed widget values (Streamlit forbids that once a widget is drawn)."""

from __future__ import annotations

import math
from typing import Any

import streamlit as st
from pydantic import ValidationError

from qreality.config import ExperimentConfig
from qreality.experiments import run_experiment
from qreality.ui.builder import (
    ANGLE_DECIMALS,
    ANGLE_ROUNDING,
    NOISE_KINDS,
    OBSERVER_NAMES,
    BuilderForm,
    ObserverForm,
    config_from_form,
    config_from_yaml,
    config_to_yaml,
    form_from_config,
)
from qreality.ui.scenarios import SCENARIO_KEYS, load_scenario

DEFAULT_SCENARIO = SCENARIO_KEYS[1]
FORM_KEYS = (
    "theta_over_pi",
    "n_env",
    "system_state",
    "noise_kind",
    "noise_p",
    "noise_qubits",
    "n_trials",
    "seed",
    "n_observers",
    *(
        f"obs_{n}_{f}"
        for n in OBSERVER_NAMES
        for f in ("first", "size", "angle", "readout", "delay")
    ),
)
# every widget whose value must survive visits to other pages
KEEP_KEYS = (*FORM_KEYS, "yaml", "export_folder", "export_overwrite")
SNAPSHOT, YAML_SNAPSHOT = "_form_snapshot", "_yaml_snapshot"


def _message(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'config'}: {e['msg']}" for e in exc.errors()
        )
    return str(exc)


def _seed_form(form: BuilderForm) -> None:
    s = st.session_state
    s["theta_over_pi"] = round(form.theta / math.pi, ANGLE_DECIMALS)
    s["n_env"] = form.n_env
    s["system_state"] = form.system_state
    s["noise_kind"] = form.noise_kind
    s["noise_p"] = form.noise_p
    s["noise_qubits"] = ",".join(str(q) for q in form.noise_qubits)
    s["n_trials"] = form.n_trials
    s["seed"] = form.seed
    s["n_observers"] = len(form.observers)
    for i, name in enumerate(OBSERVER_NAMES):  # form_from_config guarantees A, B, C order
        o = form.observers[i] if i < len(form.observers) else ObserverForm(name, 0, 1)
        s[f"obs_{name}_first"] = o.first
        s[f"obs_{name}_size"] = o.size
        s[f"obs_{name}_angle"] = round(o.basis_angle / math.pi, ANGLE_DECIMALS)
        s[f"obs_{name}_readout"] = o.readout_error
        s[f"obs_{name}_delay"] = o.delivery_delay
    _snapshot()


def _snapshot() -> None:
    """Remember the form as last seeded or applied, to detect unapplied edits."""
    st.session_state[SNAPSHOT] = {k: st.session_state.get(k) for k in FORM_KEYS}


def set_config(config: ExperimentConfig) -> None:
    """Make ``config`` current: seed the form (if it can show it) and the YAML box."""
    st.session_state["config"] = config
    st.session_state["error"] = None
    form = form_from_config(config)
    st.session_state["form_editable"] = form is not None
    if form is not None:
        _seed_form(form)
    _set_yaml(config)


def _set_yaml(config: ExperimentConfig) -> None:
    text = config_to_yaml(config)
    st.session_state["yaml"] = text
    st.session_state[YAML_SNAPSHOT] = text


def form_pending() -> bool:
    if not st.session_state.get("form_editable"):
        return False
    snapshot = st.session_state.get(SNAPSHOT, {})
    return any(st.session_state.get(k) != snapshot.get(k) for k in FORM_KEYS)


def yaml_pending() -> bool:
    return st.session_state.get("yaml") != st.session_state.get(YAML_SNAPSHOT)


def init() -> None:
    if "config" not in st.session_state:
        st.session_state["scenario"] = DEFAULT_SCENARIO
        st.session_state["result"] = None
        set_config(load_scenario(DEFAULT_SCENARIO))
    # Streamlit forgets a widget's value on any run that does not draw it; re-assigning
    # keeps the builder's settings while other pages are shown.
    for key in KEEP_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def on_load() -> None:
    set_config(load_scenario(st.session_state["scenario"]))


def on_run() -> None:
    """Run the current config, applying pending Builder edits first."""
    if form_pending() and not on_apply():
        return
    try:
        st.session_state["result"] = run_experiment(st.session_state["config"])
        st.session_state["error"] = None
    except (ValueError, MemoryError) as exc:
        st.session_state["error"] = f"Run failed: {exc}"


def _parse_qubits(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in text.replace(" ", "").split(",") if part)
    except ValueError as exc:
        raise ValueError(f"noise qubits must be numbers separated by commas, got {text!r}") from exc


def _angle(over_pi: float, previous: float | None) -> float:
    """Widget value (a multiple of π, rounded for display) back to radians. If the widget
    still shows the previous angle, return it exactly, so untouched angles never drift."""
    angle = float(over_pi) * math.pi
    if previous is not None and abs(angle - previous) <= ANGLE_ROUNDING:
        return previous
    return angle


def form_from_state() -> BuilderForm:
    s = st.session_state
    current: ExperimentConfig = s["config"]
    before = {o.name: o.basis_angle for o in current.observers}
    observers = tuple(
        ObserverForm(
            name,
            int(s[f"obs_{name}_first"]),
            int(s[f"obs_{name}_size"]),
            _angle(s[f"obs_{name}_angle"], before.get(name)),
            float(s[f"obs_{name}_readout"]),
            int(s[f"obs_{name}_delay"]),
        )
        for name in OBSERVER_NAMES[: int(s["n_observers"])]
    )
    kind = s["noise_kind"]
    if kind not in NOISE_KINDS:
        raise ValueError(f"unknown noise kind {kind!r}")
    return BuilderForm(
        name=current.name if current.name.startswith("custom") else f"custom_{current.name}",
        description=current.description,
        seed=int(s["seed"]),
        n_trials=int(s["n_trials"]),
        theta=_angle(s["theta_over_pi"], current.interaction.uniform_theta),
        n_env=int(s["n_env"]),
        system_state=s["system_state"],
        noise_kind=kind,
        noise_p=float(s["noise_p"]) if kind != "none" else 0.0,
        noise_qubits=_parse_qubits(s["noise_qubits"]) if kind != "none" else (),
        observers=observers,
        delta=current.analysis.delta,
    )


def on_apply() -> bool:
    """Apply the form; returns False (and sets the error banner) if it is invalid."""
    try:
        config = config_from_form(form_from_state())
    except ValueError as exc:  # pydantic's ValidationError is a ValueError
        st.session_state["error"] = f"Not applied: {_message(exc)}"
        return False
    st.session_state["config"] = config
    _set_yaml(config)
    _snapshot()
    st.session_state["error"] = None
    return True


def on_apply_click() -> None:
    on_apply()


def on_import_yaml() -> None:
    try:
        config = config_from_yaml(st.session_state["yaml"])
    except ValueError as exc:
        st.session_state["error"] = f"Not imported: {_message(exc)}"
        return
    set_config(config)


def stale() -> bool:
    result: Any = st.session_state.get("result")
    return result is not None and result.config != st.session_state["config"]
