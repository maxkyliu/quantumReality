"""Write every data file of one run into a folder (shared by the CLI and the UI)."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from qreality.experiments.result import RunResult
from qreality.export.tables import (
    feedback_rows,
    filter_rows,
    observer_rows,
    timeline_rows,
    trial_rows,
    write_profile_csv,
    write_result_json,
    write_rows_csv,
    write_steps_csv,
)


@contextmanager
def staging(out: Path) -> Iterator[Path]:
    """Write into a hidden temp folder inside ``out``, then move the files into ``out``
    only if everything succeeded. A failure part-way leaves ``out`` as it was; files in
    ``out`` that were not written are kept."""
    created = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.TemporaryDirectory(dir=out, prefix=".staging-")
    ok = False
    try:
        yield Path(tmp.name)
        ok = True
    finally:
        try:
            if ok:
                for item in Path(tmp.name).iterdir():
                    os.replace(item, out / item.name)
        finally:
            tmp.cleanup()
            if not ok and created and not any(out.iterdir()):
                out.rmdir()


def write_run_bundle(
    result: RunResult, folder: str | Path, extra: Mapping[str, str] | None = None
) -> list[Path]:
    """Write result.json and every CSV that has content, plus ``extra`` text files
    (name → content, e.g. reports). Returns the paths written, in order."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    written = [
        write_result_json(result, out / "result.json"),
        write_steps_csv(result, out / "steps.csv"),
    ]
    if result.records is not None:
        written.append(write_profile_csv(result, out / "records.csv"))
    if result.observer is not None:
        written.append(write_rows_csv(observer_rows(result), out / "observers.csv"))
        written.append(write_rows_csv(trial_rows(result), out / "trials.csv"))
        if result.observer.timeline:
            written.append(write_rows_csv(timeline_rows(result), out / "timeline.csv"))
        if result.observer.filters:
            written.append(write_rows_csv(filter_rows(result), out / "filters.csv"))
    if result.feedback is not None:
        written.append(write_rows_csv(feedback_rows(result), out / "feedback.csv"))
    for name, text in (extra or {}).items():
        if Path(name).name != name:
            raise ValueError(f"extra file name {name!r} must not contain a folder")
        path = out / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written
