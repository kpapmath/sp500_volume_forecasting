#!/usr/bin/env python3
"""Render the explanatory figures for the result tables into results/plots."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import cli, plots  # noqa: E402
from volume_forecast.data import load_prices  # noqa: E402

log = logging.getLogger("plots")

def read(tables: Path, name: str, **kwargs) -> pd.DataFrame:
    path = tables / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run the pipeline (make explore features cv test) first"
        )
    return pd.read_csv(path, **kwargs)


def main() -> int:
    args = cli.base_parser("Render the result figures.").parse_args()
    cfg = cli.setup(args)
    # Helvetica has no semibold face; the 700 fallback is what we want anyway.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    tables = cli.tables_dir(cfg)
    out = cli.plots_dir(cfg)
    plots.apply_style()

    test_start = cfg["split"]["test_start"]
    prices = load_prices(cfg["paths"]["raw_csv"])
    predictions = read(tables, "predictions.csv", parse_dates=["target_date"])
    test_metrics = read(tables, "test_metrics.csv")

    figures = {
        "01_volume_history": lambda: plots.volume_history(prices, test_start=test_start),
        "02_log_volume_acf": lambda: plots.log_volume_acf(
            read(tables, "log_volume_acf.csv")
        ),
        "03_calendar_effects": lambda: plots.calendar_effects(
            read(tables, "event_profile.csv"), read(tables, "weekday_profile.csv")
        ),
        "04_cv_one_se_rule": lambda: plots.one_se_rule(
            read(tables, "cv_config_scores.csv")
        ),
        "05_cv_vs_test": lambda: plots.cv_vs_test(
            read(tables, "cv_selected.csv"), test_metrics
        ),
        "06_test_accuracy": lambda: plots.test_accuracy(test_metrics),
        "07_accuracy_by_year": lambda: plots.accuracy_by_year(
            read(tables, "test_metrics_by_year.csv")
        ),
        "08_forecast_vs_actual": lambda: plots.forecast_vs_actual(predictions),
        "09_forecast_scatter": lambda: plots.forecast_scatter(
            predictions, test_metrics=test_metrics
        ),
        "10_m4_feature_importance": lambda: plots.feature_importance(
            read(tables, "m4_feature_importance.csv")
        ),
        "11_m3_coefficients": lambda: plots.m3_coefficients(
            read(tables, "m3_coefficients.csv")
        ),
    }

    root = cli.resolve(cfg["paths"]["results"]).parent
    for name in plots.CAPTIONS:
        path = plots.save(figures[name.removesuffix(".png")](), out / name)
        log.info("wrote %s", path.relative_to(root))

    plots.write_index(out, list(plots.CAPTIONS))
    log.info("rendered %d figures into %s", len(plots.CAPTIONS), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
