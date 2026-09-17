"""Package entry point: locates the project root and loads ``config.yaml``.

Every script reads its paths, split boundaries and model settings from the one
YAML file, so the only thing this module has to get right is finding it.
"""

from __future__ import annotations

from pathlib import Path

import yaml

# src/volume_forecast/__init__.py -> src/volume_forecast -> src -> project root.
# Anchoring on the file rather than the working directory lets the scripts be
# launched from anywhere (Make, Docker, an IDE) and still resolve data/ and
# results/ the same way.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Parse the run configuration, defaulting to the project's ``config.yaml``."""
    cfg_path = Path(path) if path is not None else PROJECT_ROOT / "config.yaml"
    with cfg_path.open() as fh:
        return yaml.safe_load(fh)
