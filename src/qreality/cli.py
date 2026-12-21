"""Command-line interface: ``qreality run CONFIG`` and ``qreality sweep SPEC``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

import yaml
from pydantic import ValidationError

from qreality.config import load_config
from qreality.experiments import RunResult, load_sweep, run_experiment, run_sweep
from qreality.experiments.runner import package_version
from qreality.export import (
    write_profile_csv,
    write_result_json,
    write_rows_csv,
    write_steps_csv,
)

EXIT_OK = 0
EXIT_USER_ERROR = 2
PLOT_HINT = "plotting needs matplotlib: install the extra with  uv pip install -e '.[plot]'"


class _Staging:
    """Write outputs into a hidden temp folder, then move them into ``out`` only if all succeed.

    A failure part-way leaves ``out`` exactly as it was.
    """

    def __init__(self, out: Path) -> None:
        self.out = out

    def __enter__(self) -> Path:
        self._created = not self.out.exists()
        self.out.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=self.out, prefix=".staging-")
        return Path(self._tmp.name)

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            if exc_type is None:
                for item in Path(self._tmp.name).iterdir():
                    os.replace(item, self.out / item.name)
        finally:
            self._tmp.cleanup()
            if exc_type is not None and self._created and not any(self.out.iterdir()):
                self.out.rmdir()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qreality", description=__doc__)
    parser.add_argument("--version", action="version", version=f"qreality {package_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one experiment config (YAML or JSON)")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, default=Path("results"), help="output folder")

    sweep = sub.add_parser("sweep", help="run a parameter sweep spec (YAML)")
    sweep.add_argument("spec", type=Path)
    sweep.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    sweep.add_argument("--plot", action="store_true", help="also write sweep.png and sweep.svg")
    return parser


def _run(config_path: Path, out: Path) -> None:
    result = run_experiment(load_config(config_path))
    with _Staging(out) as stage:
        write_result_json(result, stage / "result.json")
        write_steps_csv(result, stage / "steps.csv")
        if result.records is not None:
            write_profile_csv(result, stage / "records.csv")
    final = result.physical.final.system
    coherence = "n/a" if final.pointer_coherence is None else f"{final.pointer_coherence:.6f}"
    sys.stdout.write(
        f"{result.config.name}: {len(result.physical.steps)} steps "
        f"({result.physical.representation}); final purity {final.purity:.6f}, "
        f"entropy {final.entropy:.6f} bits, |rho01| {coherence}\n"
        f"{_redundancy_line(result)}"
        f"config hash {result.provenance.config_hash}\nwrote {out}/result.json, steps.csv"
        f"{', records.csv' if result.records is not None else ''}\n"
    )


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
    if plotter is not None and spec.plot == "decoherence":
        plotter.check_plottable(result.rows)
    payload = {
        "spec": spec.model_dump(mode="json"),
        "rows": list(result.rows),
        "profiles": [None if p is None else asdict(p) for p in result.profiles],
    }
    written = ["sweep.csv", "sweep.json"]
    with _Staging(out) as stage:
        write_rows_csv(result.rows, stage / "sweep.csv")
        (stage / "sweep.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if plotter is not None:
            if spec.plot == "decoherence":
                plotter.plot_sweep(result.rows, stage / "sweep")
            else:
                plotter.plot_information_profiles(
                    labelled, stage / "sweep", delta=spec.base.analysis.delta
                )
            written += ["sweep.png", "sweep.svg"]
    sys.stdout.write(f"{spec.name}: {len(result.rows)} points; wrote {', '.join(written)}\n")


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
            _run(args.config, args.out)
        else:
            _sweep(args.spec, args.out, args.plot)
    except (ValidationError, ValueError, OSError, yaml.YAMLError, ImportError) as exc:
        sys.stderr.write(f"qreality: error: {exc}\n")
        return EXIT_USER_ERROR
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
