#!/usr/bin/env python3
"""Stage 5: render the explanatory figures for the result tables.

A thin driver. Every figure is a function in `volume_forecast.plots` that takes
one or two result tables and returns a matplotlib figure; this stage only says
which table feeds which figure, and where the output goes.

Figures 16 and 17 are not built here — they belong to the optional VIX ablation
in stage 7, which renders them itself. The caption index is rebuilt from
whatever PNGs are on disk, so it covers both sets whichever stage ran last.
"""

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
    """Load a result table, with a message that names the stage to run.

    A missing file here means an earlier stage has not run, which is a far more
    useful thing to say than a bare `FileNotFoundError` on a CSV path.
    """
    path = tables / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run the required earlier pipeline stage first"
        )
    return pd.read_csv(path, **kwargs)


def read_selection(tables: Path, name: str) -> pd.DataFrame:
    """Read a selection table from either supported cross-validation backend.

    The hand-written grid writes ``cv_*`` while the Ray Tune path used by
    ``make all`` writes ``tune_*``.  Prefer the grid table when both exist so a
    standalone ``make plots`` preserves the historical behaviour; fall back to
    Tune when the current run did not execute stage 3.
    """
    candidates = (f"cv_{name}.csv", f"tune_{name}.csv")
    for candidate in candidates:
        path = tables / candidate
        if path.exists():
            log.info("using %s for cross-validation plots", candidate)
            return pd.read_csv(path)
    expected = " or ".join(str(tables / candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"neither {expected} exists; run `make cv` or `make tune` first"
    )


def main() -> int:
    """Render every figure and rewrite the caption index."""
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

    # Each entry is a thunk, so a table is only read when its figure is built
    # and a failure points at the figure that needed it.
    figures = {
        "01_volume_history": lambda: plots.volume_history(prices, test_start=test_start),
        "02_log_volume_acf": lambda: plots.log_volume_acf(
            read(tables, "log_volume_acf.csv")
        ),
        "03_calendar_effects": lambda: plots.calendar_effects(
            read(tables, "event_profile.csv"), read(tables, "weekday_profile.csv")
        ),
        "04_cv_one_se_rule": lambda: plots.one_se_rule(
            read_selection(tables, "config_scores")
        ),
        "05_cv_vs_test": lambda: plots.cv_vs_test(
            read_selection(tables, "selected"), test_metrics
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
        "12_m4_shap_beeswarm": lambda: plots.shap_beeswarm(
            read(tables, "m4_shap_values.csv", parse_dates=["date"]),
            read(tables, "m4_shap_summary.csv"),
            cli.load_features(cfg),
        ),
        "13_m4_shap_by_group": lambda: plots.shap_by_group(
            read(tables, "m4_shap_by_group.csv")
        ),
        "14_m4_shap_vs_gain": lambda: plots.shap_vs_gain(
            read(tables, "m4_shap_vs_gain.csv")
        ),
        "15_m4_shap_waterfall": lambda: plots.shap_waterfall(
            read(tables, "m4_shap_session.csv", parse_dates=["date", "target_date"])
        ),
    }

    root = cli.resolve(cfg["paths"]["results"]).parent
    for name, build in figures.items():
        path = plots.save(build(), out / f"{name}.png")
        log.info("wrote %s", path.relative_to(root))

    # Indexed from the directory rather than from this stage's list, so the
    # ablation's figures keep their entries when only stage 5 is re-run.
    plots.write_index(out)
    log.info("rendered %d figures into %s", len(figures), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
