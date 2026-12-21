"""Number formatting shared by the pages and the report."""

from __future__ import annotations

DASH = "—"


def fmt(value: float | None, digits: int = 3) -> str:
    """Short, stable display: 6.0 → '6', 0.6667 → '0.667', None → '—'."""
    if value is None:
        return DASH
    if abs(value) < 10 ** -(digits + 3):
        return "0"
    return f"{value:.{digits}g}"
