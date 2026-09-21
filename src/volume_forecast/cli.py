"""Shared plumbing for the numbered pipeline scripts.

Each stage under ``scripts/`` is a standalone entry point, but they all need the
same four things: a parser with ``--config``/``--quiet``, logging set up the same
way, paths resolved against the project root, and the feature matrix. Keeping
that here is what makes the stages runnable in any order from a clean checkout.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from volume_forecast import PROJECT_ROOT, load_config


def base_parser(description: str) -> argparse.ArgumentParser:
    """An argument parser carrying the flags every stage understands."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--train-start", default=None, metavar="YYYY-MM-DD",
        help="override split.train_start: drop training rows before this date",
    )
    return parser


def setup(args: argparse.Namespace) -> dict[str, Any]:
    """Configure logging from ``--quiet`` and return the parsed config."""
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        # Time only: the stages are minutes long and the date adds noise to
        # every line of an otherwise readable run log.
        datefmt="%H:%M:%S",
    )
    cfg = load_config(args.config)
    # Applied here rather than in each stage: every stage builds its parser from
    # `base_parser`, so one override reaches all of them and they cannot drift
    # into disagreeing about which rows are in the training period.
    train_start = getattr(args, "train_start", None)
    if train_start:
        cfg["split"] = {**cfg["split"], "train_start": str(train_start)}
        logging.getLogger("cli").info("train_start overridden to %s", train_start)
    return cfg


def seed_of(cfg: dict[str, Any], default: int = 42) -> int:
    """Read the run seed from config.yaml."""
    if "seed" in cfg:
        return int(cfg["seed"])
    return default


def resolve(path: str | Path) -> Path:
    """Interpret a config path relative to the project root unless absolute.

    Config paths are written as ``data/...`` and ``results``; anchoring them here
    means the stages behave identically however they were launched.
    """
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def artifacts_dir(cfg: dict[str, Any]) -> Path:
    """Where the intermediate parquet/JSON hand-offs between stages live."""
    directory = resolve(cfg["paths"]["artifacts"])
    # Created on access so a fresh clone needs no mkdir step before `make all`.
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def results_dir(cfg: dict[str, Any]) -> Path:
    """Root of the reportable output tree."""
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
    """Return the feature matrix, building and caching it if stage 2 has not run.

    The cache is what lets stages 3, 4 and 7 be re-run in isolation without
    rebuilding features — and what makes them agree on the exact same matrix.
    """
    path = artifacts_dir(cfg) / "features.parquet"
    if not path.exists():
        frame = build_all_features(cfg)
        frame.to_parquet(path)
        return frame
    return pd.read_parquet(path)


def build_all_features(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load the raw inputs and build the configured feature matrix from scratch."""
    # Imported lazily: this pulls in the whole feature stack, which the scripts
    # that only need `resolve` or `tables_dir` should not pay for.
    from volume_forecast.data import align_vix, load_prices, load_vix
    from volume_forecast.features import build_from_config

    prices = load_prices(cfg["paths"]["raw_csv"])
    vix = None
    # The VIX block is optional so the ablation in stage 7 can rebuild the same
    # matrix without it and keep everything else identical.
    if cfg.get("features", {}).get("include_vix", True):
        vix = align_vix(load_vix(cfg["paths"]["vix_csv"]), prices.index)
    return build_from_config(prices, cfg, vix=vix)
