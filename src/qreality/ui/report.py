"""The reproducibility report (FR-10): provenance, the full config and headline numbers,
grouped by layer so physical results and observer inference never mix (criterion f)."""

from __future__ import annotations

import html

from qreality.experiments import RunResult
from qreality.ui.builder import config_to_yaml
from qreality.ui.format import fmt

RERUN = "qreality run config.yaml --out results/"


def md_cell(text: str) -> str:
    """Escape the characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "\\`")


def _physical(result: RunResult) -> list[tuple[str, str]]:
    start, end = result.physical.steps[0].system, result.physical.steps[-1].system
    return [
        ("Representation", result.physical.representation),
        ("Operations", str(len(result.physical.steps) - 1)),
        ("|ρ₀₁| start → end", f"{fmt(start.pointer_coherence)} → {fmt(end.pointer_coherence)}"),
        ("Purity start → end", f"{fmt(start.purity)} → {fmt(end.purity)}"),
        ("H(S) at the end (bits)", fmt(end.entropy)),
    ]


def _records(result: RunResult) -> list[tuple[str, str]]:
    records = result.records
    if records is None:
        return [("Records layer", "not analysed")]
    delta = fmt(records.headline_delta)
    return [
        ("H(Π_S) (bits)", fmt(records.profile.pointer_entropy)),
        (f"R_{delta}", fmt(records.headline_redundancy)),
        ("Exact", "yes" if records.exact else "estimated from sampled fragments"),
    ]


def _observers(result: RunResult) -> list[tuple[str, str]]:
    section = result.observer
    if section is None:
        return [("Observer layer", "no observers")]
    rows = [
        (f"Observer {o.name}", f"K = {fmt(o.knowledge)}, {o.status}") for o in section.observers
    ]
    if section.exact is not None:
        rows += [
            ("Agreement (1 − mean TV)", fmt(section.exact.agreement)),
            ("K (group)", fmt(section.exact.knowledge)),
            ("C* (informed consensus)", fmt(section.exact.informed_consensus)),
        ]
    rows.append(("Trials", str(section.n_trials)))
    return rows


def _feedback(result: RunResult) -> list[tuple[str, str]]:
    fb = result.feedback
    if fb is None:
        return []
    rows = [("Policy", fb.policy), ("Acts at", f"t = {fb.t}")]
    if fb.goal is not None:
        before = fmt(fb.pointer_before[fb.goal])
        rows.append((f"P(x = {fb.goal}) before → after", f"{before} → {fmt(fb.success)}"))
    rows += [
        ("Purity after", fmt(fb.purity_after)),
        ("Branches logged", str(len(fb.branches))),
    ]
    return rows


def headline(result: RunResult) -> str:
    """One line with the run's key numbers, e.g. ``R_0.1 = 6; agreement = 1; C* = 1``."""
    parts = []
    if result.records is not None:
        delta = fmt(result.records.headline_delta)
        parts.append(f"R_{delta} = {fmt(result.records.headline_redundancy)}")
    exact = None if result.observer is None else result.observer.exact
    if exact is not None:
        parts += [
            f"agreement = {fmt(exact.agreement)}",
            f"K = {fmt(exact.knowledge)}",
            f"C* = {fmt(exact.informed_consensus)}",
        ]
    end = result.physical.steps[-1].system.pointer_coherence
    return "; ".join([f"final |ρ₀₁| = {fmt(end)}", *parts])


def _sections(result: RunResult) -> list[tuple[str, list[tuple[str, str]]]]:
    return [
        ("Physical model", _physical(result)),
        ("Environmental records", _records(result)),
        ("Observer inference", _observers(result)),
        *([("Feedback", _feedback(result))] if result.feedback is not None else []),
    ]


def _provenance(result: RunResult) -> list[tuple[str, str]]:
    p = result.provenance
    return [
        ("config hash", p.config_hash),
        ("seed", str(p.seed)),
        ("qreality", p.qreality_version),
        ("numpy", p.numpy_version),
        ("python", p.python_version),
    ]


def report_markdown(result: RunResult) -> str:
    lines = [f"# Reproducibility report: {result.config.name}", ""]
    if result.config.description:
        lines += [result.config.description, ""]
    lines += ["## Provenance", ""] + [f"- {k}: {v}" for k, v in _provenance(result)] + [""]
    for title, rows in _sections(result):
        lines += [f"## {title}", "", "| Quantity | Value |", "|---|---|"]
        lines += [f"| {md_cell(k)} | {md_cell(v)} |" for k, v in rows] + [""]
    lines += ["Headline: " + headline(result), ""]
    lines += ["## Configuration", "", "```yaml", config_to_yaml(result.config).rstrip(), "```", ""]
    lines += [
        "## Rerun",
        "",
        "Save the configuration above as `config.yaml`, then:",
        "",
        "```bash",
        RERUN,
        "```",
        "",
    ]
    return "\n".join(lines)


def _table(rows: list[tuple[str, str]]) -> str:
    body = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in rows)
    return f"<table>{body}</table>"


STYLE = (
    "body{font-family:system-ui,sans-serif;max-width:52rem;margin:2rem auto;color:#191919}"
    "h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:1.6rem}"
    "table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.3rem .6rem;"
    "border-bottom:1px solid #e7e7e7}th{color:#666;font-weight:500;width:40%}"
    "pre{background:#f6f6f6;padding:.8rem;overflow:auto}"
)


def report_html(result: RunResult) -> str:
    """A standalone, script-free HTML page; every value is escaped."""
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{html.escape(result.config.name)} report</title>",
        f"<style>{STYLE}</style></head><body>",
        f"<h1>Reproducibility report: {html.escape(result.config.name)}</h1>",
    ]
    if result.config.description:
        parts.append(f"<p>{html.escape(result.config.description)}</p>")
    parts += ["<h2>Provenance</h2>", _table(_provenance(result))]
    for title, rows in _sections(result):
        parts += [f"<h2>{html.escape(title)}</h2>", _table(rows)]
    parts += [
        "<h2>Configuration</h2>",
        f"<pre>{html.escape(config_to_yaml(result.config))}</pre>",
        f"<h2>Rerun</h2><pre>{html.escape(RERUN)}</pre></body></html>",
    ]
    return "".join(parts)
