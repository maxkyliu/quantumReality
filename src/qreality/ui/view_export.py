"""Export and Explain pages."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from qreality.experiments import RunResult
from qreality.export import result_json, staging, write_run_bundle
from qreality.ui.builder import config_to_yaml
from qreality.ui.layout import LAYERS
from qreality.ui.report import report_html, report_markdown


def _target() -> Path | None:
    raw = st.session_state.get("export_folder", "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def _write(result: RunResult) -> None:
    folder = _target()
    if folder is None:
        st.session_state["export_message"] = ("error", "Enter a folder to write to.")
        return
    if folder.exists() and not folder.is_dir():
        st.session_state["export_message"] = ("error", f"{folder} exists and is not a folder.")
        return
    if (
        folder.is_dir()
        and any(folder.iterdir())
        and not st.session_state.get("export_overwrite", False)
    ):
        st.session_state["export_message"] = (
            "error",
            f"{folder} is not empty. Tick 'Overwrite files of the same name' to write there.",
        )
        return
    extra = {
        "config.yaml": config_to_yaml(result.config),
        "report.md": report_markdown(result),
        "report.html": report_html(result),
    }
    try:
        with staging(folder) as stage:
            names = [p.name for p in write_run_bundle(result, stage, extra=extra)]
    except OSError as exc:
        st.session_state["export_message"] = ("error", f"Could not write: {exc}")
        return
    st.session_state["export_message"] = ("success", f"Wrote {', '.join(names)} to {folder}")


def _file_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name) or "run"


def export_page(result: RunResult) -> None:
    st.header("Export")
    st.markdown(
        "Download single files, or write the full bundle (JSON, every CSV, the config "
        "and both reports) to a folder. Every chart also has a camera button for PNG."
    )
    name = _file_stem(result.config.name)
    cols = st.columns(4)
    cols[0].download_button(
        "result.json", result_json(result), f"{name}.result.json", "application/json", key="dl_json"
    )
    cols[1].download_button(
        "config.yaml", config_to_yaml(result.config), f"{name}.yaml", "text/yaml", key="dl_yaml"
    )
    cols[2].download_button(
        "report.md", report_markdown(result), f"{name}.report.md", "text/markdown", key="dl_md"
    )
    cols[3].download_button(
        "report.html", report_html(result), f"{name}.report.html", "text/html", key="dl_html"
    )
    st.subheader("Write the full bundle")
    st.text_input("Folder", key="export_folder", placeholder=f"results/{name}")
    target = _target()
    if target is not None:
        st.caption(f"Writes to {target}")
    st.checkbox("Overwrite files of the same name", key="export_overwrite")
    st.button("Write files", key="write_files", on_click=_write, args=(result,))
    message = st.session_state.pop("export_message", None)
    if message is not None:
        kind, text = message
        (st.success if kind == "success" else st.error)(text)
    with st.expander("Report preview", expanded=True):
        st.markdown(report_markdown(result))


EXPLAIN = {
    "physical": r"""
The system S (one qubit) starts in a superposition, usually $|+\rangle$. Each environment
qubit $E_k$ starts in $|0\rangle$ and is coupled by a controlled rotation

$$
CR_y(\theta):\quad |x\rangle_S|0\rangle_{E_k} \mapsto
|x\rangle_S\big(\cos\tfrac{\theta x}{2}|0\rangle + \sin\tfrac{\theta x}{2}|1\rangle\big).
$$

At $\theta=\pi$ each qubit receives a perfect copy of the pointer value $x$. Tracing out
the environment leaves the reduced state $\rho_S$. With S in $a|0\rangle + b|1\rangle$, every
environment qubit in $|0\rangle$ and no noise, its off-diagonal shrinks as

$$|\rho_{01}| = |a\,b|\;|\cos\tfrac{\theta}{2}|^{N},$$

which is $\tfrac12|\cos\tfrac{\theta}{2}|^{N}$ for S in $|+\rangle$. Noise channels make it
smaller still.

**Charts.** $|\rho_{01}|$ is the coherence left in the pointer basis. As S becomes entangled
with its environment, purity $\mathrm{Tr}\,\rho_S^2$ falls and $H(S)$ rises: from 1 to ½ and
from 0 to 1 bit in the ideal case ($\theta=\pi$, S in $|\pm\rangle$), less for partial coupling
or a start close to $|0\rangle$ or $|1\rangle$. Noise channels (dephasing, depolarising,
amplitude damping) act on chosen qubits after the couplings, as Kraus maps.

**Assumption.** Decoherence is not collapse. The global state stays pure (without noise),
and every value shown comes from the exact state, not from sampling.
""",
    "records": r"""
A fragment $F$ of $m$ environment qubits holds information about the pointer value
$\Pi_S$. The quantity that matters to an observer is the accessible information, the
best that any measurement on $F$ can reveal:

$$I_{acc}(\Pi_S : F) \;\le\; \chi(\Pi_S : F) \;\le\; I(S:F).$$

The chart brackets $I_{acc}$ between a computed lower bound (the best of several
measurements) and the Holevo quantity $\chi$. The quantum mutual information $I(S:F)$ is
dashed for comparison. It can exceed $H(\Pi_S)$, because it also counts quantum correlations.

**Redundancy.** $R_\delta = N / m_\delta$, where $m_\delta$ is the smallest fragment size whose
average *lower bound* on $I_{acc}$ reaches $(1-\delta)\,H(\Pi_S)$. Using the lower bound makes
$R_\delta$ conservative: it is exact when the bound is (the Records page says which), and
otherwise may understate the true value. $R_\delta$ is roughly how many disjoint fragments
each reveal the pointer value, and so how many observers could learn it independently. It
need not be a whole number. A dash means no fragment size reaches the threshold.
""",
    "observer": r"""
Each observer reads its fragment in a chosen basis (angle $\varphi$ from Z), with detector
flips at rate $\epsilon$. It then updates a prior by Bayes' rule,

$$P(x\mid d) = \frac{P(d\mid x)\,P(x)}{\sum_{x'} P(d\mid x')\,P(x')}.$$

Every number comes from the exact joint distribution $P(x, d_1, \dots, d_k)$. The sampled
trials only illustrate it (the evidence log).

- **Agreement** $= 1 - \overline{\mathrm{TV}}$: how similar the observers' posteriors are.
  It is 1 when nobody knows anything, too.
- **K**: the mean posterior on the true value, which measures how much observers know.
- **C\***: the probability that *every* observer's posterior on the truth is at least
  $1-\delta$. This is informed consensus, objectivity in Zurek's sense.

**Delayed access** (delivery delay) separates when a record exists from when an
observer has it. **Filters** condition on what an observer saw. They change which runs
you look at, never the process itself.
""",
    "feedback": r"""
After the run, one observer measures its fragment. The fragment collapses to the outcome
$d'$, and the detector reports $d$ with probability $P(d \mid d')$. A declared policy maps
the record to an action $a(d)$ from a fixed set (identity, $X$, $Z$, reset to $|0\rangle$ or
$|+\rangle$), each an explicit channel $\mathcal{E}_a$ on S:

$$\rho_S' = \sum_d \mathcal{E}_{a(d)}(\sigma_d), \qquad
\sigma_d = \sum_{d'} P(d \mid d')\,\mathrm{Tr}_{\bar S}\big[\Pi_{d'}\,\rho\,\Pi_{d'}\big].$$

Measuring the environment alone never changes $\rho_S$ ($\sum_d \sigma_d = \rho_S$), so S's
statistics change only through a logged action. Observing does not make a result happen.

**Closed vs open loop.** A closed-loop correction ($X$ when the guess is 1) succeeds with the
observer's MAP accuracy. With S in $|+\rangle$, where both pointer values are equally likely,
a unitary applied blindly cannot beat ½. A reset reaches its goal without any information,
at the cost of discarding the state.
""",
}


def explain_page() -> None:
    st.header("Explain")
    st.markdown(
        "Each panel reads one layer of the result, and its badge says which. "
        "Physical results never depend on observers."
    )
    for layer, text in EXPLAIN.items():
        name, colour, gloss = LAYERS[layer]
        st.subheader(name)
        st.markdown(f":{colour}-background[**Layer: {name}**] — {gloss}")
        st.markdown(text)
