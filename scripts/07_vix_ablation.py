#!/usr/bin/env python3
"""Does the VIX block earn its place? An ablation of M4, with M0-M3 as control.

Five experiments, in increasing order of how much they let the no-VIX model
defend itself:

1. control      - M0-M3 never read a vix_ column, so their forecasts must be
                  bit-identical across variants. If they are not, the harness
                  is broken and nothing below is meaningful.
2. seed sweep   - the selected M4 configuration, fitted with and without the
                  block over many seeds. Paired by seed, so it separates the
                  feature effect from ensemble randomisation.
3. test period  - the shipped 5-seed ensemble, both variants, scored on
                  2017-2018 and compared with a Diebold-Mariano test.
4. cv folds     - the same comparison inside the training period, paired by
                  validation year, which asks whether the gap is consistent
                  rather than a property of 2017-2018.
5. re-tuned     - M4 re-selected from scratch without the block, in case the
                  borrowed hyperparameters were handicapping it.

The verdict reported at the end is the Diebold-Mariano one: the other tests ask
whether the gap is reliable, only that one asks whether it is a forecasting
improvement on data the models never saw.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import ablation, cli, plots, results  # noqa: E402
from volume_forecast.features import TARGET_DATE, feature_columns  # noqa: E402
from volume_forecast.models.baselines import Persistence, SmootherBlend  # noqa: E402
from volume_forecast.models.linear import OlsLogModel, lag_columns  # noqa: E402
from volume_forecast.models.timeseries import DEFAULT_EXOG, ArxLogVolume  # noqa: E402
from volume_forecast.split import expanding_folds, train_test_split  # noqa: E402

log = logging.getLogger("ablation")

CONTROL_MODELS = ("M0_persistence", "M1_smoother", "M2_ols_lags", "M3_arx")


def load_cv_script():
    """Reuse script 03's M4 search rather than reimplementing it."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "03_cross_validate.py"
    spec = importlib.util.spec_from_file_location("cv_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def control_models(frame: pd.DataFrame, selected: dict[str, Any]) -> list:
    """M0-M3 at their selected configurations, for the control experiment.

    Deliberately a near-copy of `build_ladder` in stage 4 minus M4: the point is
    to reproduce exactly the models that are supposed to be unaffected.
    """
    smoother = selected.get("M1_smoother", {"halflife": 20, "lam": 0.65})
    ols = selected.get("M2_ols_lags", {"max_lag": 3})
    arx = selected.get("M3_arx", {"p": 3, "use_exog": True})
    return [
        Persistence(),
        SmootherBlend(halflife=int(smoother["halflife"]), lam=float(smoother["lam"])),
        OlsLogModel(lag_columns(frame, max_lag=int(ols["max_lag"])), name="M2_ols_lags"),
        ArxLogVolume(p=int(arx["p"]), exog=DEFAULT_EXOG if arx.get("use_exog", True) else None),
    ]


def main() -> int:
    """Run the five experiments, write seven tables and two figures."""
    parser = cli.base_parser("Ablate the VIX feature block and test its contribution.")
    # 40 seeds is enough for the paired t-test to resolve a difference well
    # below the effect being looked for; the sweep is the stage's main cost.
    parser.add_argument("--n-seeds", type=int, default=40,
                        help="seeds in the paired sweep (default 40)")
    parser.add_argument("--skip-retune", action="store_true",
                        help="skip experiment 4, which re-runs the full M4 search")
    args = parser.parse_args()
    cfg = cli.setup(args)
    # Helvetica has no semibold face; the 700 fallback is what we want anyway.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    artifacts = cli.artifacts_dir(cfg)
    tables = cli.tables_dir(cfg)
    seed = cli.seed_of(cfg)
    m4cfg = cfg["models"]["m4"]
    n_jobs = int(m4cfg.get("n_jobs", 4))
    ensemble_seeds = tuple(range(seed, seed + int(m4cfg.get("n_seeds", 5))))

    frame = cli.load_features(cfg)
    columns = feature_columns(frame)
    variants = ablation.variant_columns(columns)
    block = ablation.block_columns(columns)
    if not block:
        log.error("no vix_ columns in the feature matrix; set features.include_vix "
                  "to true and re-run stage 2")
        return 1
    log.info("ablating %d columns: %s", len(block), ", ".join(block))

    split = train_test_split(frame, cfg)
    actual = split.test["v_next"].to_numpy(dtype=float)
    reference = split.test["v_today"].to_numpy(dtype=float)
    selected_path = artifacts / "selected_params.json"
    selected = json.loads(selected_path.read_text()) if selected_path.exists() else {}
    m4_params = dict(selected.get("M4_xgboost", {}))
    if not m4_params:
        log.warning("no M4 parameters in %s; run stage 3 first", selected_path.name)
    log.info("M4 configuration under test: %s", m4_params)

    # -- 1. control ---------------------------------------------------------
    predictions = pd.DataFrame({"target_date": split.test[TARGET_DATE].to_numpy(),
                                "actual": actual})
    for variant, cols in variants.items():
        # The frames are physically narrowed rather than the models simply being
        # told to ignore the block: if a control model did read a `vix_` column,
        # this would raise instead of quietly proving the point.
        usable = [c for c in cols]
        sub_train = split.train[usable + ["y", "v_next", "v_today", TARGET_DATE]]
        sub_test = split.test[usable + ["y", "v_next", "v_today", TARGET_DATE]]
        for model in control_models(sub_train, selected):
            model.fit(sub_train)
            predictions[f"{model.name}__{variant}"] = model.predict(sub_test)
    control = ablation.control_table(predictions, CONTROL_MODELS)
    results.write(tables, "vix_control.csv", control)
    # A hard stop: if the models that cannot see the block still moved, then
    # something other than the block differs between the two runs, and every
    # measurement below would be attributing that difference to the VIX.
    if not control["identical"].all():
        log.error("control models moved under the ablation; the harness is wrong")
        return 1
    log.info("control passed: M0-M3 forecasts identical across both variants")

    # -- 2. paired seed sweep ----------------------------------------------
    sweep_seeds = list(range(seed, seed + int(args.n_seeds)))
    sweep_rows: list[dict[str, Any]] = []
    sweep_forecasts: dict[str, np.ndarray] = {}
    for variant, cols in variants.items():
        forecasts = ablation.seed_sweep(
            cols, m4_params, split.train, split.test, seeds=sweep_seeds, n_jobs=n_jobs
        )
        sweep_forecasts[variant] = forecasts
        for s, row in zip(sweep_seeds, forecasts, strict=True):
            sweep_rows.append({"variant": variant, "seed": s,
                               **ablation.metrics(actual, row, reference)})
    sweep = pd.DataFrame(sweep_rows)
    results.write(tables, "vix_seed_scores.csv", sweep)

    # Pivoting on seed is what makes the test paired: each difference compares
    # two fits that shared a subsampling draw, cancelling the ensemble noise.
    wide = sweep.pivot(index="seed", columns="variant", values="r2")
    delta = (wide[ablation.WITH] - wide[ablation.WITHOUT]).to_numpy()
    seed_test = ablation.paired_t(delta)
    log.info("seed sweep: mean dR2 = %+.5f (95%% CI %+.5f..%+.5f), t = %.2f, p = %.2g",
             seed_test["mean"], seed_test["ci_low"], seed_test["ci_high"],
             seed_test["t_stat"], seed_test["p_value"])

    # -- 3. test period, shipped ensemble -----------------------------------
    test_rows: list[dict[str, Any]] = []
    ensemble: dict[str, np.ndarray] = {}
    for variant, cols in variants.items():
        forecast = ablation.fit_predict(
            cols, m4_params, split.train, split.test,
            seeds=ensemble_seeds, n_jobs=n_jobs,
        )
        # The shipped ensemble this time, not one seed per fit: this is the
        # comparison between the two models as they would actually be used.
        ensemble[variant] = forecast
        predictions[f"M4_xgboost__{variant}"] = forecast
        test_rows.append({
            "model": "M4_xgboost", "variant": variant, "n_features": len(cols),
            "tuning": "selected with VIX",
            **ablation.metrics(actual, forecast, reference),
        })
    results.write(tables, "vix_predictions.csv", predictions)

    dm = ablation.dm_comparison(actual, ensemble[ablation.WITHOUT], ensemble[ablation.WITH])
    log.info("Diebold-Mariano (without vs with): stat = %.3f, p = %.4g",
             dm["dm_stat"], dm["dm_pvalue"])

    # The HAC lag is a judgement call, so show the verdict does not hinge on it.
    lag_rows = [
        {"comparison": "without_vix vs with_vix", "hac_lag": lag,
         **ablation.dm_comparison(actual, ensemble[ablation.WITHOUT],
                                  ensemble[ablation.WITH], lag=lag)}
        for lag in (0, 1, 2, 5, 10)
    ]
    results.write(tables, "vix_dm_lags.csv", pd.DataFrame(lag_rows))

    # -- 4. per-fold cross-validation comparison ----------------------------
    fold_rows: list[dict[str, Any]] = []
    years = cfg["split"]["cv_validation_years"]
    for year, fit_frame, val_frame in expanding_folds(split.train, years):
        val_actual = val_frame["v_next"].to_numpy(dtype=float)
        val_reference = val_frame["v_today"].to_numpy(dtype=float)
        scores = {}
        for variant, cols in variants.items():
            forecast = ablation.fit_predict(
                cols, m4_params, fit_frame, val_frame,
                seeds=ensemble_seeds, n_jobs=n_jobs,
            )
            scores[variant] = ablation.metrics(val_actual, forecast, val_reference)
            fold_rows.append({"validation_year": year, "variant": variant,
                              "n_rows": len(val_frame), **scores[variant]})
        log.info("fold %d: with %.4f  without %.4f  delta %+.4f", year,
                 scores[ablation.WITH]["r2"], scores[ablation.WITHOUT]["r2"],
                 scores[ablation.WITH]["r2"] - scores[ablation.WITHOUT]["r2"])
    folds = pd.DataFrame(fold_rows)
    results.write(tables, "vix_fold_scores.csv", folds)

    fold_wide = folds.pivot(index="validation_year", columns="variant", values="r2")
    fold_delta = (fold_wide[ablation.WITH] - fold_wide[ablation.WITHOUT]).to_numpy()
    fold_test = ablation.paired_t(fold_delta)

    # -- 5. re-tuned without the block --------------------------------------
    # The fairest version of the question: the no-VIX model has been wearing
    # hyperparameters chosen with the block present, so give it its own search.
    retuned: dict[str, Any] = {}
    if not args.skip_retune:
        cv = load_cv_script()
        folds_list = list(expanding_folds(split.train, years))
        retuned, _, _ = cv.tune_boosting(
            variants[ablation.WITHOUT], folds_list, seed, m4cfg
        )
        log.info("re-tuned without VIX: %s", retuned)
        forecast = ablation.fit_predict(
            variants[ablation.WITHOUT], retuned, split.train, split.test,
            seeds=ensemble_seeds, n_jobs=n_jobs,
        )
        predictions["M4_xgboost__without_vix_retuned"] = forecast
        test_rows.append({
            "model": "M4_xgboost", "variant": "without_vix_retuned",
            "n_features": len(variants[ablation.WITHOUT]),
            "tuning": "re-selected without VIX",
            **ablation.metrics(actual, forecast, reference),
        })
        results.write(tables, "vix_predictions.csv", predictions)
        (artifacts / "vix_retuned_params.json").write_text(
            json.dumps(retuned, indent=2, default=str)
        )

    test_metrics = pd.DataFrame(test_rows)
    results.write(tables, "vix_test_metrics.csv", test_metrics)

    # -- summary ------------------------------------------------------------
    # Every estimate is a difference in R-squared (with VIX minus without) so the
    # three tests are on one scale. DM is computed on squared-error loss, which
    # is the same quantity up to the constant variance of the actuals.
    test_wide = test_metrics.set_index("variant")["r2"]
    dm_delta = float(test_wide[ablation.WITH] - test_wide[ablation.WITHOUT])
    summary = pd.DataFrame([
        {"test": "seed sweep (paired by seed)", "statistic": "t",
         "n": seed_test["n"], "delta_r2": seed_test["mean"],
         "ci_low": seed_test["ci_low"], "ci_high": seed_test["ci_high"],
         "stat_value": seed_test["t_stat"], "p_value": seed_test["p_value"],
         "significant_at_5pct": bool(seed_test["p_value"] < 0.05),
         "question": "is the gap larger than seed-to-seed noise?"},
        {"test": "cross-validation folds (paired by year)", "statistic": "t",
         "n": fold_test["n"], "delta_r2": fold_test["mean"],
         "ci_low": fold_test["ci_low"], "ci_high": fold_test["ci_high"],
         "stat_value": fold_test["t_stat"], "p_value": fold_test["p_value"],
         "significant_at_5pct": bool(fold_test["p_value"] < 0.05),
         "question": "is the gap consistent across validation years?"},
        {"test": "Diebold-Mariano on 2017-2018", "statistic": "DM",
         "n": float(len(actual)), "delta_r2": dm_delta,
         "ci_low": float("nan"), "ci_high": float("nan"),
         "stat_value": dm["dm_stat"], "p_value": dm["dm_pvalue"],
         "significant_at_5pct": bool(dm["dm_pvalue"] < 0.05),
         "question": "do the two forecasts differ in out-of-sample accuracy?"},
    ])
    results.write(tables, "vix_significance.csv", summary)

    # Phrased in terms of forecast accuracy, not of the R-squared gap: a
    # difference can be perfectly repeatable across seeds and still be too small
    # to count as a better forecast.
    verdict = "SIGNIFICANT" if bool(dm["dm_pvalue"] < 0.05) else "NOT significant"
    log.info("verdict: the VIX block changes M4 test R-squared by %+.4f, which is "
             "%s as a forecast improvement (DM p = %.3f)",
             dm_delta, verdict, dm["dm_pvalue"])

    # -- figures ------------------------------------------------------------
    out = cli.plots_dir(cfg)
    plots.apply_style()
    plots.save(plots.vix_ablation(sweep, summary), out / "16_vix_ablation.png")
    plots.save(
        plots.vix_by_period(folds, test_metrics), out / "17_vix_by_period.png"
    )
    # No filename list, so the index picks up the figures stage 6 rendered as
    # well as these two, whichever stage ran last.
    plots.write_index(out)

    log.info("wrote 7 ablation tables to %s and 2 figures to %s", tables, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
