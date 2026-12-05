"""Configuration loaded from YAML.

Every number used by the pipeline lives in ``configs/default.yaml`` and
reaches the code through :class:`Cfg`, a read-only nested namespace. A missing
key raises ``AttributeError`` so a typo cannot fall back to a silent default.
Adapted from the loader pattern of the author's earlier ``pcm-bayescal`` project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "configs" / "default.yaml"


class Cfg:
    """Read-only attribute access to a nested mapping."""

    def __init__(self, data: dict[str, Any]) -> None:
        object.__setattr__(self, "_d", data)

    def __getattr__(self, key: str) -> Any:
        d = object.__getattribute__(self, "_d")
        if key not in d:
            raise AttributeError(f"config has no key '{key}'")
        v = d[key]
        return Cfg(v) if isinstance(v, dict) else v

    def __getitem__(self, key: str) -> Any:
        return self.__getattr__(key)

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError("config is read-only")

    def __contains__(self, key: str) -> bool:
        return key in object.__getattribute__(self, "_d")

    def keys(self) -> list[str]:
        return list(object.__getattribute__(self, "_d").keys())

    def to_dict(self) -> dict[str, Any]:
        return object.__getattribute__(self, "_d")


def load(path: str | Path | None = None) -> Cfg:
    """Load the YAML config (default ``configs/default.yaml``)."""
    p = Path(path) if path else DEFAULT_CONFIG
    with p.open() as f:
        return Cfg(yaml.safe_load(f))
