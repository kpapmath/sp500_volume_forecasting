#!/usr/bin/env python3
"""Stage 2: build the feature matrix and freeze it for the stages that follow.

The matrix is written once to `artifacts/features.parquet` and read by stages 3,
4 and 7, so all of them are guaranteed to be working from identical rows. The
three tables written alongside it document the result: what the matrix contains,
how the predictors are grouped, and where the cross-validation folds fall.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import cli, results  # noqa: E402
from volume_forecast.data import align_vix, load_prices, load_vix  # noqa: E402
from volume_forecast.features import (  # noqa: E402
    TARGET_DATE,
    build_from_config,
    feature_columns,
    feature_groups,
)
from volume_forecast.split import expanding_folds, train_test_split  # noqa: E402

log = logging.getLogger("features")


def main() -> int:
    """Build the matrix, document it in three tables, and cache it as parquet."""
    args = cli.base_parser("Build the version-3 feature matrix.").parse_args()
    cfg = cli.setup(args)
    artifacts = cli.artifacts_dir(cfg)
    tables = cli.tables_dir(cfg)

    prices = load_prices(cfg["paths"]["raw_csv"])
    vix = None
    if cfg.get("features", {}).get("include_vix", True):
        vix = align_vix(load_vix(cfg["paths"]["vix_csv"]), prices.index)
    frame = build_from_config(prices, cfg, vix=vix)

    columns = feature_columns(frame)
    groups = feature_groups(columns)
    split = train_test_split(frame, cfg)
    # `Split.__repr__` spells out the date span of each side — the cheapest
    # place to catch a boundary that has drifted.
    log.info("%s", split)

    # Row counts with their date ranges: the difference between the raw sessions
    # and the complete feature rows is the warm-up the longest window costs.
    shape = pd.DataFrame([
        {"quantity": "raw sessions", "value": len(prices),
         "start": str(prices.index.min().date()), "end": str(prices.index.max().date())},
        {"quantity": "complete feature rows", "value": len(frame),
         "start": str(frame[TARGET_DATE].min().date()),
         "end": str(frame[TARGET_DATE].max().date())},
        {"quantity": "predictors", "value": len(columns), "start": "", "end": ""},
        {"quantity": "training rows", "value": len(split.train),
         "start": str(split.train[TARGET_DATE].min().date()),
         "end": str(split.train[TARGET_DATE].max().date())},
        {"quantity": "test rows", "value": len(split.test),
         "start": str(split.test[TARGET_DATE].min().date()),
         "end": str(split.test[TARGET_DATE].max().date())},
    ])
    results.write(tables, "feature_matrix.csv", shape)

    membership = pd.DataFrame(
        [{"group": g, "feature": c} for g, members in groups.items() for c in members]
    )
    results.write(tables, "feature_groups.csv", membership)
    counts = (
        membership.groupby("group", as_index=False)
        .size()
        .rename(columns={"size": "n_features"})
        .sort_values("n_features", ascending=False)
    )
    # A total row, so the table can be read on its own without summing it.
    counts.loc[len(counts)] = {"group": "total", "n_features": len(columns)}
    results.write(tables, "feature_group_counts.csv", counts)

    # The folds are materialised here purely to document them; stage 3 rebuilds
    # them from the same config, so the two cannot disagree.
    folds = pd.DataFrame([
        {"validation_year": year, "fit_rows": len(fit), "validation_rows": len(val),
         "fit_start": str(fit[TARGET_DATE].min().date()),
         "fit_end": str(fit[TARGET_DATE].max().date()),
         "validation_start": str(val[TARGET_DATE].min().date()),
         "validation_end": str(val[TARGET_DATE].max().date())}
        for year, fit, val in expanding_folds(
            split.train, cfg["split"]["cv_validation_years"]
        )
    ])
    results.write(tables, "cv_folds.csv", folds)

    # Parquet, not CSV: it round-trips the datetime and float dtypes exactly,
    # which a re-parsed CSV would not.
    path = artifacts / "features.parquet"
    frame.to_parquet(path)
    for name, members in groups.items():
        log.info("%-12s %2d features", name, len(members))
    log.info("wrote %d rows x %d predictors to %s", len(frame), len(columns), path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
