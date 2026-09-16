from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path is not None else PROJECT_ROOT / "config.yaml"
    with cfg_path.open() as fh:
        return yaml.safe_load(fh)
