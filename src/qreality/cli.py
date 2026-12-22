"""Command-line interface: ``qreality run CONFIG``, ``qreality sweep SPEC`` and
``qreality consensus SPEC`` (Experiment 8, Observer Consensus Formation) and
``qreality verify`` (the library against its expected results)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

import yaml
from pydantic import ValidationError

from qreality.config import load_config
from qreality.experiments import (
    RunResult,
    consensus_markdown,
    load_consensus,
    load_sweep,
    run_consensus,
    run_experiment,
    run_sweep,
    stage_rows,
)
from qreality.experiments.expectations import DEFAULT_EXPECTATIONS, verify_library
from qreality.experiments.runner import package_version
from qreality.export import (
    staging,
    write_rows_csv,
    write_run_bundle,
)

EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_USER_ERROR = 2
PLOT_HINT = "plotting needs matplotlib: install the extra with  uv pip install -e '.[plot]'"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qreality", description=__doc__)
    parser.add_argument("--version", action="version", version=f"qreality {package_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one experiment config (YAML or JSON)")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    run.add_argument(
        "--plot", action="store_true", help="also write the observer timeline (needs observers)"
    )

    sweep = sub.add_parser("sweep", help="run a parameter sweep spec (YAML)")
    sweep.add_argument("spec", type=Path)
    sweep.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    sweep.add_argument("--plot", action="store_true", help="also write sweep.png and sweep.svg")

    consensus = sub.add_parser(
        "consensus", help="run Experiment 8 (Observer Consensus Formation) stage by stage"
    )
    consensus.add_argument("spec", type=Path)
    consensus.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    consensus.add_argument(
        "--plot", action="store_true", help="also write consensus.png and consensus.svg"
    )
    verify = sub.add_parser(
        "verify", help="rerun the experiment library and compare it with its expected results"
    )
    verify.add_argument("--only", help="check one library entry, by file stem (exp6_feedback)")
    verify.add_argument(
        "--expectations", type=Path, default=None, help="expected-results YAML (default: library)"
    )
    ui = sub.add_parser("ui", help="open the visual research interface (needs the ui extra)")
    ui.add_argument("--port", type=int, default=8501, help="local port (default 8501)")
    return parser


UI_HINT = 'the UI needs the ui extra: pip install -e ".[ui]"'


def _ui_command(port: int) -> list[str]:
    """The streamlit command for the app, bound to localhost only."""
    if importlib.util.find_spec("streamlit") is None:
        raise ImportError(UI_HINT)
    app = Path(__file__).parent / "ui" / "app.py"
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--theme.base",
        "light",
        "--client.toolbarMode",
        "minimal",
        "--browser.gatherUsageStats",
        "false",
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(port),
    ]


def _ui(port: int) -> None:  # pragma: no cover - starts a long-running server
    subprocess.run(_ui_command(port), check=False)


def _run(config_path: Path, out: Path, plot: bool) -> None:
    config = load_config(config_path)
    if plot and not config.observers:
        raise ValueError("--plot draws the observer timeline; this config has no observers")
    plotter = _load_plotter() if plot else None
    result = run_experiment(config)
    with staging(out) as stage:
        written = [p.name for p in write_run_bundle(result, stage)]
        if plotter is not None and result.observer is not None:
            plotter.plot_timeline(result.observer, stage / "timeline")
            written += ["timeline.png", "timeline.svg"]
    final = result.physical.final.system
    coherence = "n/a" if final.pointer_coherence is None else f"{final.pointer_coherence:.6f}"
    sys.stdout.write(
        f"{result.config.name}: {len(result.physical.steps)} steps "
        f"({result.physical.representation}); final purity {final.purity:.6f}, "
        f"entropy {final.entropy:.6f} bits, |rho01| {coherence}\n"
        f"{_redundancy_line(result)}{_observer_line(result)}{_filter_lines(result)}"
        f"{_feedback_line(result)}"
        f"config hash {result.provenance.config_hash}\nwrote {out}/: {', '.join(written)}\n"
    )


def _observer_line(result: RunResult) -> str:
    section = result.observer
    if section is None:
        return ""
    if section.exact is not None:
        metrics = section.exact
        values = {
            "agreement": metrics.agreement,
            "K": metrics.knowledge,
            "C*": metrics.informed_consensus,
        }
        source = "exact"
    else:
        values = {
            "agreement": section.sampled["agreement"].mean
            if "agreement" in section.sampled
            else None,
            "K": section.sampled["knowledge"].mean,
            "C*": section.sampled["informed_consensus"].mean,
        }
        source = f"estimated from {len(section.trials)} trials"
    shown = ", ".join(f"{k} = {v:.3g}" for k, v in values.items() if v is not None)
    statuses = ", ".join(f"{o.name}: {o.status}" for o in section.observers)
    return f"observers ({source}): {shown}\n  {statuses}\n"


def _feedback_line(result: RunResult) -> str:
    fb = result.feedback
    if fb is None:
        return ""
    actions = ", ".join(sorted({b.decision.action for b in fb.branches}))
    line = f"feedback ({fb.policy}) at t = {fb.t}: actions used {actions}"
    if fb.goal is not None and fb.success is not None:
        before = fb.pointer_before[fb.goal]
        line += f"; P(x = {fb.goal}) {before:.3g} -> {fb.success:.3g}"
    return line + "\n"


def _filter_lines(result: RunResult) -> str:
    if result.observer is None:
        return ""
    lines = []
    for f in result.observer.filters:
        shift = (
            "nothing selected"
            if f.conditional_pointer is None
            else "P(x) "
            + "/".join(f"{v:.3g}" for v in f.full_pointer)
            + " -> "
            + "/".join(f"{v:.3g}" for v in f.conditional_pointer)
        )
        lines.append(
            f"filter {f.name!r} ({f.description}): selection rate {f.selection_rate:.3g}, "
            f"kept {f.n_selected}, excluded {f.n_excluded} trials; {shift}\n"
        )
    return "".join(lines)


def _consensus(spec_path: Path, out: Path, plot: bool) -> None:
    params = load_consensus(spec_path)
    plotter = _load_plotter() if plot else None
    result = run_consensus(params)
    table = consensus_markdown(result)
    written = ["consensus.csv", "consensus.json", "consensus.md"]
    with staging(out) as stage:
        write_rows_csv(stage_rows(result), stage / "consensus.csv")
        payload = {"params": params.model_dump(mode="json"), "rows": stage_rows(result)}
        (stage / "consensus.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "consensus.md").write_text(table, encoding="utf-8")
        if plotter is not None:
            plotter.plot_consensus_stages(result.rows, stage / "consensus")
            written += ["consensus.png", "consensus.svg"]
    sys.stdout.write(f"{params.name}\n{table}wrote {out}/: {', '.join(written)}\n")


def _redundancy_line(result: RunResult) -> str:
    if result.records is None:
        return ""
    records = result.records
    value = records.headline_redundancy
    if records.profile.pointer_entropy <= 1e-12:
        shown = "undefined (the pointer value is certain, so there is nothing to record)"
    elif value is None:
        shown = "not redundant (no fragment reaches the threshold)"
    else:
        shown = f"{value:.3g}" + ("" if records.exact else " (estimated from sampled fragments)")
    return f"R_{records.headline_delta} = {shown}\n"


def _sweep(spec_path: Path, out: Path, plot: bool) -> None:
    spec = load_sweep(spec_path)
    plotter = _load_plotter() if plot else None
    result = run_sweep(spec)
    varying = [path for path, values in spec.grid.items() if len(values) > 1] or list(spec.grid)
    labelled = [
        (plotter.series_label({path: row[path] for path in varying}) if plotter else "", profile)
        for row, profile in zip(result.rows, result.profiles, strict=True)
    ]
    if (
        plotter is not None
        and spec.plot == "consensus"
        and not any(row.get("knowledge") is not None for row in result.rows)
    ):
        raise ValueError("plot 'consensus' needs observers in the sweep's base config")
    if (
        plotter is not None
        and spec.plot == "feedback"
        and not any(row.get("feedback_success") is not None for row in result.rows)
    ):
        raise ValueError("plot 'feedback' needs feedback with a goal in the sweep's base config")
    if plotter is not None and spec.plot == "decoherence":
        plotter.check_plottable(result.rows)
    payload = {
        "spec": spec.model_dump(mode="json"),
        "rows": list(result.rows),
        "profiles": [None if p is None else asdict(p) for p in result.profiles],
    }
    written = ["sweep.csv", "sweep.json"]
    with staging(out) as stage:
        write_rows_csv(result.rows, stage / "sweep.csv")
        (stage / "sweep.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if plotter is not None:
            if spec.plot == "decoherence":
                plotter.plot_sweep(result.rows, stage / "sweep")
            elif spec.plot in ("consensus", "feedback"):
                plotter.plot_consensus_sweep(
                    result.rows,
                    stage / "sweep",
                    x_path=varying[0],
                    series_path=varying[1] if len(varying) > 1 else None,
                    panels=plotter.FEEDBACK_PANELS if spec.plot == "feedback" else None,
                )
            elif spec.plot == "robustness":
                plotter.plot_robustness(
                    result.rows,
                    stage / "sweep",
                    facet_path=varying[0],
                    x_path=varying[1],
                    series_path=varying[2] if len(varying) > 2 else None,
                    n_env=spec.base.environment.n_qubits,
                )
            else:
                plotter.plot_information_profiles(
                    labelled, stage / "sweep", delta=spec.base.analysis.delta
                )
            written += ["sweep.png", "sweep.svg"]
    sys.stdout.write(f"{spec.name}: {len(result.rows)} points; wrote {', '.join(written)}\n")


def _verify(only: str | None, expectations: Path | None) -> int:
    outcomes = verify_library(expectations or DEFAULT_EXPECTATIONS, only=only)
    for outcome in outcomes:
        sys.stdout.write(outcome.describe() + "\n")
    failed = sum(not o.passed for o in outcomes)
    oracles = sum(o.source == "oracle" for o in outcomes)
    sys.stdout.write(
        f"{len(outcomes) - failed} of {len(outcomes)} checks passed "
        f"({oracles} closed-form oracles, {len(outcomes) - oracles} pinned regressions)\n"
    )
    return EXIT_CHECK_FAILED if failed else EXIT_OK


def _load_plotter() -> ModuleType:
    try:
        import qreality.viz as viz  # matplotlib is an optional extra
    except ImportError as exc:
        raise ImportError(PLOT_HINT) from exc
    return viz


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            _run(args.config, args.out, args.plot)
        elif args.command == "sweep":
            _sweep(args.spec, args.out, args.plot)
        elif args.command == "ui":
            _ui(args.port)
        elif args.command == "verify":
            return _verify(args.only, args.expectations)
        else:
            _consensus(args.spec, args.out, args.plot)
    except (ValidationError, ValueError, OSError, yaml.YAMLError, ImportError) as exc:
        sys.stderr.write(f"qreality: error: {exc}\n")
        return EXIT_USER_ERROR
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
