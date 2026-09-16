from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from volume_forecast import PROJECT_ROOT, load_config


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser


def setup(args: argparse.Namespace) -> dict[str, Any]:
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return load_config(args.config)


def seed_of(cfg: dict[str, Any], default: int = 42) -> int:
    """Read the run seed, tolerating the `noseed` spelling used in config.yaml."""
    for key in ("seed", "noseed"):
        if key in cfg:
            return int(cfg[key])
    return default


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def artifacts_dir(cfg: dict[str, Any]) -> Path:
    directory = resolve(cfg["paths"]["artifacts"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def results_dir(cfg: dict[str, Any]) -> Path:
    directory = resolve(cfg["paths"]["results"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def tables_dir(cfg: dict[str, Any]) -> Path:
    """Where the result CSVs live: ``<results>/tables``."""
    directory = results_dir(cfg) / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def plots_dir(cfg: dict[str, Any]) -> Path:
    """Where the figures live: ``<results>/plots``."""
    directory = results_dir(cfg) / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_features(cfg: dict[str, Any]) -> pd.DataFrame:
    path = artifacts_dir(cfg) / "features.parquet"
    if not path.exists():
        frame = build_all_features(cfg)
        frame.to_parquet(path)
        return frame
    return pd.read_parquet(path)


def build_all_features(cfg: dict[str, Any]) -> pd.DataFrame:
    from volume_forecast.data import align_vix, load_prices, load_vix
    from volume_forecast.features import build_from_config

    prices = load_prices(cfg["paths"]["raw_csv"])
    vix = None
    if cfg.get("features", {}).get("include_vix", True):
        vix = align_vix(load_vix(cfg["paths"]["vix_csv"]), prices.index)
    return build_from_config(prices, cfg, vix=vix)
