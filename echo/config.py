"""Path and YAML helpers.

Everything resolves relative to the repository, so calibration runs from a fresh
clone with no editing. The upstream scripts hardcoded absolute paths on one
machine, which is why they only ever ran on that machine.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# .../ECHO/echo/config.py -> .../ECHO
REPO_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = REPO_ROOT / "calibration"
CONFIG_DIR = CALIBRATION_DIR / "config"

#: Calibration results are machine-specific and gitignored. Override with
#: ECHO_CALIBRATION_OUTPUT to keep results outside the repo entirely.
OUTPUT_DIR = Path(
    os.environ.get("ECHO_CALIBRATION_OUTPUT", CALIBRATION_DIR / "output")
).expanduser()


def default_encoder_endpoints_path() -> Path:
    """Where glove encoder endpoints are written by default."""
    return OUTPUT_DIR / "glove_encoder_endpoints.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping, returning {} for a missing or non-mapping file."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    """Write a YAML mapping, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
