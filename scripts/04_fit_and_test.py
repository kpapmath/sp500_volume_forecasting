#!/usr/bin/env python3
"""Stage 4: refit the selected models on all training data and score 2017-2018.

The test period is touched exactly here and nowhere else. Every configuration
was fixed by stage 3 on the training years alone, so this stage only fits and
measures — no selection of any kind happens below.

Besides the accuracy tables it writes the artefacts that explain the winner:
Diebold-Mariano tests for every model pair, M3's coefficients, and M4's gain
importance and SHAP decomposition.
"""

from __future__ import annotations

import json
import logging
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import cli, explain, results  # noqa: E402
from volume_forecast.evaluate import by_period, diebold_mariano, metric_table  # noqa: E402
from volume_forecast.features import TARGET_DATE, feature_columns  # noqa: E402
from volume_forecast.models.base import Forecaster  # noqa: E402
from volume_forecast.models.baselines import Persistence, SmootherBlend  # noqa: E402
from volume_forecast.models.boosting import boosting_from_selected  # noqa: E402
from volume_forecast.models.linear import OlsLogModel, lag_columns  # noqa: E402
from volume_forecast.models.timeseries import DEFAULT_EXOG, ArxLogVolume  # noqa: E402
from volume_forecast.split import train_test_split  # noqa: E402

log = logging.getLogger("fit")


def build_ladder(
    frame: pd.DataFrame, columns: list[str], selected: dict[str, Any],
    seed: int, n_seeds: int, n_jobs: int,
) -> list[Forecaster]:
    """Instantiate M0-M4 from the cross-validated configurations.

    The fallbacks are the configurations stage 3 selected on the shipped data,
    so this stage still produces a sensible ladder if run before stage 3 — it
    just is not reading that run's choices.
    """
    smoother = selected.get("M1_smoother", {"halflife": 20, "lam": 0.65})
    ols = selected.get("M2_ols_lags", {"max_lag": 3})
    arx = selected.get("M3_arx", {"p": 3, "use_exog": True})
    return [
        Persistence(),
        SmootherBlend(halflife=int(smoother["halflife"]), lam=float(smoother["lam"])),
        OlsLogModel(lag_columns(frame, max_lag=int(ols["max_lag"])), name="M2_ols_lags"),
        ArxLogVolume(p=int(arx["p"]), exog=DEFAULT_EXOG if arx.get("use_exog", True) else None),
        # Only here does M4 get its full seed ensemble; the search in stage 3
        # ran one seed per candidate to keep the cost down.
        boosting_from_selected(
            columns, selected.get("M4_xgboost"),
            seeds=tuple(range(seed, seed + n_seeds)), n_jobs=n_jobs,
        ),
    ]


def main() -> int:
    """Fit the ladder on the training years and write every test-period table."""
    args = cli.base_parser("Fit the selected models and score them on 2017-2018.").parse_args()
    cfg = cli.setup(args)
    artifacts = cli.artifacts_dir(cfg)
    tables = cli.tables_dir(cfg)

    frame = cli.load_features(cfg)
    columns = feature_columns(frame)
    split = train_test_split(frame, cfg)

    selected_path = artifacts / "selected_params.json"
    selected = json.loads(selected_path.read_text()) if selected_path.exists() else {}
    if not selected:
        log.warning("no selected_params.json found; using defaults (run 02 first)")

    m4cfg = cfg["models"]["m4"]
    models = build_ladder(
        frame, columns, selected, cli.seed_of(cfg),
        int(m4cfg.get("n_seeds", 5)), int(m4cfg.get("n_jobs", 4)),
    )

    # `v_next` is the realised volume being forecast; `v_today` is what M0
    # would predict, and therefore the reference every skill score is against.
    actual = split.test["v_next"].to_numpy(dtype=float)
    reference = split.test["v_today"].to_numpy(dtype=float)
    dates = split.test[TARGET_DATE]

    predictions = pd.DataFrame({"target_date": dates.to_numpy(), "actual": actual})
    rows: list[dict[str, Any]] = []
    yearly: list[pd.DataFrame] = []

    for model in models:
        # Fitted on the whole training period, not on a fold: the model being
        # scored is the one that would have been shipped at the end of 2016.
        model.fit(split.train)
        predicted = model.predict(split.test)
        predictions[model.name] = predicted

        metrics = metric_table(actual, predicted, reference)
        # Argument order matters: with the model second, a positive statistic
        # means the model beats persistence.
        stat, pvalue = diebold_mariano(actual, predicted, reference)
        metrics["dm_stat_vs_persistence"] = stat
        metrics["dm_pvalue_vs_persistence"] = pvalue
        rows.append({"model": model.name, "family": model.family, **metrics})
        log.info("%-16s R2=%+.4f  skill=%+.4f  RMSE=%.3fbn",
                 model.name, metrics["r2"], metrics["skill_vs_persistence"],
                 metrics["rmse"] / 1e9)

        table = by_period(
            pd.Series(actual, index=dates), pd.Series(predicted, index=dates),
            pd.Series(reference, index=dates),
        )
        table.insert(0, "model", model.name)
        yearly.append(table)

    metrics_frame = pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)
    results.write(tables, "test_metrics.csv", metrics_frame)
    results.write(tables, "test_metrics_by_year.csv", pd.concat(yearly, ignore_index=True))
    results.write(tables, "predictions.csv", predictions)

    # Every unordered pair, so the ladder can be read as a set of pairwise
    # verdicts rather than just a column of R-squareds.
    dm_rows = []
    names = [m.name for m in models]
    for a, b in combinations(names, 2):
        stat, pvalue = diebold_mariano(
            actual, predictions[a].to_numpy(), predictions[b].to_numpy()
        )
        dm_rows.append({"model_a": a, "model_b": b, "dm_stat": stat, "dm_pvalue": pvalue})
    results.write(tables, "dm_tests.csv", pd.DataFrame(dm_rows))

    by_name = {m.name: m for m in models}
    results.write(tables, "m3_coefficients.csv", by_name["M3_arx"].coefficient_table())
    gain = by_name["M4_xgboost"].feature_importance()
    results.write(tables, "m4_feature_importance.csv", gain)

    # --- SHAP -------------------------------------------------------------
    # Exact TreeSHAP over the test period, averaged across the seed ensemble.
    boosted = by_name["M4_xgboost"]
    shap = boosted.shap_table(split.test)
    error = explain.additivity_error(shap, boosted.margin(split.test))
    log.info("SHAP: %d sessions x %d features, additivity error %.2e",
             len(shap), shap.shape[1] - 1, error)
    if error > 1e-3:
        log.warning("SHAP contributions do not sum to the model margin "
                    "(max gap %.2e); treat the breakdown with caution", error)

    # Both dates are kept: `date` is the session the features came from,
    # `target_date` the session being forecast. Without the pair, a per-session
    # contribution is ambiguous by one day.
    shap_out = shap.reset_index().rename(columns={"Date": "date"})
    shap_out.insert(1, "target_date", split.test[TARGET_DATE].to_numpy())
    results.write(tables, "m4_shap_values.csv", shap_out)

    summary = explain.summary_table(shap)
    results.write(tables, "m4_shap_summary.csv", summary)
    results.write(tables, "m4_shap_by_group.csv", explain.group_table(summary))
    results.write(tables, "m4_shap_vs_gain.csv", explain.compare_with_gain(summary, gain))

    # The one session worth walking through: the day the features pushed the
    # forecast furthest from the base value. Picked from the data rather than
    # named here, so the figure stays interesting whatever the model selects.
    session = explain.most_moved_row(shap)
    breakdown = explain.session_breakdown(shap, split.test, session)
    # The date the breakdown belongs to travels in the table; without it the
    # rows are an anonymous waterfall.
    breakdown.insert(0, "date", pd.Timestamp(session))
    breakdown.insert(1, "target_date", split.test.loc[session, TARGET_DATE])
    results.write(tables, "m4_shap_session.csv", breakdown)
    log.info("SHAP breakdown for %s: margin %+.3f from a base of %+.3f",
             pd.Timestamp(session).date(), float(breakdown["cumulative"].iloc[-1]),
             float(breakdown["shap"].iloc[0]))

    # Parquet copies for anything that wants the frames back with their dtypes.
    shap.to_parquet(artifacts / "m4_shap.parquet")
    predictions.to_parquet(artifacts / "predictions.parquet", index=False)
    best = metrics_frame.iloc[0]["model"]
    log.info("best model: %s (R2 %.4f vs persistence %.4f)", best,
             float(metrics_frame.iloc[0]["r2"]),
             float(metrics_frame.loc[metrics_frame.model == "M0_persistence", "r2"].iloc[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
