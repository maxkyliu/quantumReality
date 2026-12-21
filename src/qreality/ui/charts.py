"""Interactive Plotly figures built only from ``RunResult`` (no physics here).

Colours follow the validated palettes used by the static figures: observers and the
three agreement/knowledge measures take categorical slots in fixed order; every line
has a direct name in its hover label and legend, so identity never rests on colour.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from qreality.experiments import ConsensusResult, RunResult

CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ("#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e")
METRICS = (
    ("agreement", "Agreement 1 − mean TV"),
    ("knowledge", "K, mean posterior on truth"),
    ("informed_consensus", "C*, informed consensus"),
)


def _style(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 14, "color": INK}},
        height=height,
        margin={"l": 50, "r": 20, "t": 60, "b": 45},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": MUTED, "size": 12},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.2},
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def _line(x: Sequence[Any], y: Sequence[Any], name: str, colour: str, **kw: Any) -> go.Scatter:
    return go.Scatter(
        x=list(x),
        y=list(y),
        name=name,
        mode="lines+markers",
        line={"color": colour, "width": 2},
        marker={"size": 7},
        **kw,
    )


# ---- Physical model -----------------------------------------------------------------


def physical_steps(result: RunResult) -> go.Figure:
    """|ρ₀₁|, purity and H(S) after each operation, as small multiples."""
    steps = result.physical.steps
    x = [s.index for s in steps]
    labels = [s.label for s in steps]
    panels: list[tuple[str, list[float | None]]] = [
        ("|ρ₀₁|", [s.system.pointer_coherence for s in steps]),
        ("Purity", [s.system.purity for s in steps]),
        ("H(S)", [s.system.entropy for s in steps]),
    ]
    panels = [(n, v) for n, v in panels if all(value is not None for value in v)]
    fig = make_subplots(rows=1, cols=len(panels), subplot_titles=[n for n, _ in panels])
    for col, (name, values) in enumerate(panels, start=1):
        fig.add_trace(
            _line(
                x,
                values,
                name,
                CATEGORICAL[0],
                customdata=labels,
                showlegend=False,
                hovertemplate="step %{x}: %{customdata}<br>" + name + " = %{y:.4f}<extra></extra>",
            ),
            row=1,
            col=col,
        )
        fig.update_xaxes(title_text="step", row=1, col=col)
    return _style(fig, "System after each operation")


def density_heatmap(result: RunResult, step: int) -> go.Figure:
    """|ρ_S| at ``step`` with each complex entry in the hover and cell text."""
    system = result.physical.steps[step].system
    size = len(system.rho_real)
    labels = [format(i, f"0{max(size.bit_length() - 1, 1)}b") for i in range(size)]
    z = [
        [abs(complex(re, im)) for re, im in zip(rr, ri, strict=True)]
        for rr, ri in zip(system.rho_real, system.rho_imag, strict=True)
    ]
    text = [
        [f"{re:+.3f}{im:+.3f}i" for re, im in zip(rr, ri, strict=True)]
        for rr, ri in zip(system.rho_real, system.rho_imag, strict=True)
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            zmin=0,
            zmax=1,
            colorscale=[[0, "#ffffff"], [1, BLUE_RAMP[-1]]],
            hovertemplate="ρ[%{y},%{x}] = %{text}<br>|ρ| = %{z:.4f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    return _style(fig, f"Reduced density matrix ρ_S after step {step}", height=320)


def bloch_components(result: RunResult) -> go.Figure | None:
    """Bloch vector (x, y, z) and its length per step; None for several system qubits."""
    steps = result.physical.steps
    if len(steps[0].system.rho_real) != 2:
        return None
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    rs: list[float] = []
    for s in steps:
        re, im = s.system.rho_real, s.system.rho_imag
        x, y, z = 2 * re[0][1], -2 * im[0][1], re[0][0] - re[1][1]
        xs.append(x)
        ys.append(y)
        zs.append(z)
        rs.append((x * x + y * y + z * z) ** 0.5)
    idx = [s.index for s in steps]
    fig = go.Figure(
        [
            _line(idx, xs, "x", CATEGORICAL[0]),
            _line(idx, ys, "y", CATEGORICAL[1]),
            _line(idx, zs, "z", CATEGORICAL[2]),
            _line(idx, rs, "|r|", INK, line_dash="dot"),
        ]
    )
    fig.update_xaxes(title_text="step")
    fig.update_yaxes(range=[-1.05, 1.05])
    return _style(fig, "Bloch vector of S (|r| < 1: S is mixed with the environment)")


# ---- Environmental records ----------------------------------------------------------


def records_profile(result: RunResult) -> go.Figure | None:
    """I_acc bracket and I(S:F) against fragment size, with the (1 − δ)·H threshold."""
    if result.records is None:
        return None
    profile = result.records.profile
    m = [r.m for r in profile.rows]
    delta = result.records.headline_delta
    threshold = (1 - delta) * profile.pointer_entropy
    fig = go.Figure(
        [
            go.Scatter(
                x=m,
                y=[r.accessible_upper for r in profile.rows],
                name="I_acc upper bound (χ)",
                mode="lines",
                line={"color": CATEGORICAL[0], "width": 1, "dash": "dot"},
            ),
            go.Scatter(
                x=m,
                y=[r.accessible_lower for r in profile.rows],
                name="I_acc lower bound",
                mode="lines+markers",
                fill="tonexty",
                fillcolor="rgba(37,125,224,0.15)",
                line={"color": CATEGORICAL[0], "width": 2},
            ),
            _line(
                m,
                [r.mutual_information for r in profile.rows],
                "I(S:F)",
                CATEGORICAL[1],
                line_dash="dash",
            ),
            go.Scatter(
                x=[m[0], m[-1]],
                y=[threshold, threshold],
                mode="lines",
                name=f"threshold (1 − δ)·H(Π_S), δ = {delta}",
                line={"color": MUTED, "width": 1},
            ),
        ]
    )
    fig.update_xaxes(title_text="fragment size m (qubits)", dtick=1)
    fig.update_yaxes(title_text="bits")
    return _style(fig, "What a fragment of m qubits holds about the pointer value")


# ---- Observer inference -------------------------------------------------------------


def observer_knowledge(result: RunResult) -> go.Figure | None:
    if result.observer is None:
        return None
    observers = result.observer.observers
    names = [o.name for o in observers]
    fig = go.Figure(
        [
            go.Bar(
                x=names,
                y=[o.knowledge for o in observers],
                name="K, mean posterior on truth",
                marker_color=CATEGORICAL[0],
                hovertemplate="%{x}: K = %{y:.3f}<extra></extra>",
            ),
            go.Bar(
                x=names,
                y=[o.p_knows for o in observers],
                name="P(knows), posterior ≥ 1 − δ",
                marker_color=CATEGORICAL[1],
                hovertemplate="%{x}: P(knows) = %{y:.3f}<extra></extra>",
            ),
        ]
    )
    fig.update_layout(barmode="group", bargap=0.35, hovermode="closest")
    fig.update_yaxes(range=[0, 1.05])
    return _style(fig, "Each observer's knowledge (exact)")


def posterior_spread(result: RunResult) -> go.Figure | None:
    """Distribution over logged trials of each observer's posterior on the true value."""
    if result.observer is None or not result.observer.trials:
        return None
    trials = result.observer.trials
    fig = go.Figure()
    for i, summary in enumerate(result.observer.observers):
        values = [t.observations[i].posterior[t.true_value] for t in trials]
        fig.add_trace(
            go.Box(
                y=values,
                name=summary.name,
                boxpoints="outliers",
                marker_color=CATEGORICAL[i % len(CATEGORICAL)],
            )
        )
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(title_text="posterior on the true value", range=[0, 1.05])
    return _style(fig, f"Posterior on the truth across {len(trials)} logged trials")


def timeline(result: RunResult) -> go.Figure | None:
    """Experiment 4: available vs delivered knowledge per observer, and group measures."""
    if result.observer is None or not result.observer.timeline:
        return None
    points = result.observer.timeline
    t = [p.t for p in points]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Each observer: available (dotted) vs belief (solid)",
            "Group, under delivered beliefs",
        ),
    )
    for i, entry in enumerate(result.observer.schedule):
        colour = CATEGORICAL[i % len(CATEGORICAL)]
        fig.add_trace(
            go.Scatter(
                x=t,
                y=[p.available[i] for p in points],
                line_shape="hv",
                name=f"{entry.observer} available",
                mode="lines",
                line={"color": colour, "dash": "dot", "width": 1.5},
            ),
            1,
            1,
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=[p.belief[i] for p in points],
                line_shape="hv",
                name=f"{entry.observer} belief (delivered t = {entry.delivery_time})",
                mode="lines",
                line={"color": colour, "width": 2.5},
            ),
            1,
            1,
        )
    for (metric, label), dash in zip(METRICS, ("dash", "solid", "dot"), strict=True):
        values = [getattr(p, metric) for p in points]
        if all(v is not None for v in values):
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=values,
                    name=label,
                    mode="lines",
                    line_shape="hv",
                    line={"color": INK, "dash": dash, "width": 2},
                ),
                1,
                2,
            )
    fig.update_xaxes(title_text="time t (steps)")
    fig.update_yaxes(range=[-0.03, 1.05])
    return _style(fig, "Delayed access: when records exist vs when observers have them", 380)


# ---- Feedback (Experiment 6) ---------------------------------------------------------


def feedback_pointer(result: RunResult) -> go.Figure | None:
    """P(pointer value) before and after the feedback channel."""
    fb = result.feedback
    if fb is None:
        return None
    values = [str(v) for v in range(len(fb.pointer_before))]
    fig = go.Figure(
        [
            go.Bar(
                x=values,
                y=list(fb.pointer_before),
                name="before feedback",
                marker_color=CATEGORICAL[0],
                hovertemplate="x = %{x}: %{y:.3f}<extra></extra>",
            ),
            go.Bar(
                x=values,
                y=list(fb.pointer_after),
                name="after feedback",
                marker_color=CATEGORICAL[1],
                hovertemplate="x = %{x}: %{y:.3f}<extra></extra>",
            ),
        ]
    )
    fig.update_layout(barmode="group", bargap=0.35, hovermode="closest")
    fig.update_xaxes(title_text="pointer value x")
    fig.update_yaxes(title_text="probability", range=[0, 1.05])
    return _style(fig, "Pointer distribution of S before and after the action")


# ---- Consensus (Experiment 8) ---------------------------------------------------------


def consensus_stages(result: ConsensusResult) -> go.Figure:
    stages = [r.stage.replace(" ", "<br>", 1) for r in result.rows]
    readings = [r.reading for r in result.rows]
    fig = go.Figure(
        [
            _line(
                stages,
                [getattr(r, metric) for r in result.rows],
                label,
                colour,
                customdata=readings,
                marker_symbol=symbol,
                hovertemplate=label + " = %{y:.3f} (%{customdata})<extra></extra>",
            )
            for (metric, label), colour, symbol in zip(
                METRICS, CATEGORICAL, ("circle", "square", "triangle-up"), strict=False
            )
        ]
    )
    fig.update_xaxes(tickangle=0)
    fig.update_yaxes(range=[-0.03, 1.05])
    return _style(fig, "Agreement next to knowledge, stage by stage", height=380)


def consensus_vs_redundancy(
    points: Sequence[tuple[float | None, float]], n_observers: int
) -> go.Figure:
    """C* against R_δ (points with no redundancy are left out) and the line R = k."""
    shown = [(r, c) for r, c in points if r is not None]
    fig = go.Figure(
        [
            go.Scatter(
                x=[r for r, _ in shown],
                y=[c for _, c in shown],
                mode="markers+lines",
                name="C*",
                marker={"size": 9, "color": CATEGORICAL[2]},
                hovertemplate="R = %{x:.3g}<br>C* = %{y:.3f}<extra></extra>",
            ),
        ]
    )
    fig.add_vline(
        x=n_observers,
        line_dash="dot",
        line_color=MUTED,
        annotation_text=f"R = k = {n_observers}",
        annotation_position="bottom right",
    )
    fig.update_xaxes(title_text="redundancy R₀.₁")
    fig.update_yaxes(title_text="C*", range=[-0.03, 1.05])
    fig.update_layout(hovermode="closest")
    return _style(fig, "Informed consensus rises with redundancy")
