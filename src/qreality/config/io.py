"""Loading, saving and hashing experiment configurations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from qreality.config.schema import ExperimentConfig

_YAML = {".yaml", ".yml"}
_JSON = {".json"}


def load_config(path: str | Path) -> ExperimentConfig:
    """Read and validate a YAML or JSON experiment config.

    Raises:
        ValueError: for an unsupported extension or a document that is not a mapping.
        pydantic.ValidationError: when the content fails schema validation.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix in _YAML:
        data: Any = yaml.safe_load(text)
    elif suffix in _JSON:
        data = json.loads(text)
    else:
        raise ValueError(f"unsupported config extension {suffix!r}: use .yaml, .yml or .json")
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the config must be a mapping at the top level")
    return ExperimentConfig.model_validate(data)


def dump_config(config: ExperimentConfig, path: str | Path) -> None:
    """Write ``config`` as YAML or JSON, chosen by the file extension."""
    path = Path(path)
    data = config.model_dump(mode="json")
    suffix = path.suffix.lower()
    if suffix in _YAML:
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    elif suffix in _JSON:
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    else:
        raise ValueError(f"unsupported config extension {suffix!r}: use .yaml, .yml or .json")
    path.write_text(text, encoding="utf-8")


def config_hash(config: ExperimentConfig) -> str:
    """SHA-256 of the canonical JSON form; equal configs always give equal hashes."""
    canonical = json.dumps(
        config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()
