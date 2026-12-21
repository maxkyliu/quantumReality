"""Safe parsing of angles written as numbers or simple multiples of pi (no eval)."""

from __future__ import annotations

import math
import re

_NUMBER = r"\d+(?:\.\d*)?|\.\d+"
_PI_EXPR = re.compile(
    rf"^(?P<num>{_NUMBER})?\s*\*?\s*pi(?:\s*/\s*(?P<den>{_NUMBER}))?$",
)
_PLAIN = re.compile(rf"^[+-]?(?:{_NUMBER})(?:[eE][+-]?\d+)?$")


def parse_angle(value: object) -> float:
    """Return a finite angle in radians from a number or a text like ``"3pi/4"``.

    Raises:
        ValueError: for anything that is not a finite number, a plain numeric string,
            or a ``[k][*]pi[/d]`` expression (including None, lists and booleans).
    """
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise ValueError(f"invalid angle {value!r}: expected a number or a string")
    if isinstance(value, str):
        return _finite(_parse_text(value), value)
    try:
        return _finite(float(value), value)
    except OverflowError:
        raise ValueError(f"invalid angle {value!r}: too large") from None


def _finite(angle: float, original: object) -> float:
    if not math.isfinite(angle):
        raise ValueError(f"invalid angle {original!r}: not finite")
    return angle


def _parse_text(value: str) -> float:
    text = value.strip()
    if _PLAIN.match(text):
        return float(text)
    match = _PI_EXPR.match(text)
    if match is None:
        raise ValueError(f"invalid angle {value!r}: use a number or a form like '3pi/4'")
    numerator = float(match["num"]) if match["num"] else 1.0
    denominator = float(match["den"]) if match["den"] else 1.0
    if denominator == 0.0:
        raise ValueError(f"invalid angle {value!r}: division by zero")
    return numerator * math.pi / denominator
