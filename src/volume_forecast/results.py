"""Writing a result table and keeping the machine-readable index in step.

Every CSV under `results/tables/` goes out through `write`, which also refreshes
`index.csv` — a manifest listing each table's LaTeX label, caption, shape and
columns. The point is that the tables stay self-describing: a reader picking up
`cv_config_scores.csv` on its own can find out what it is, and a write-up can
pull a table in with its caption already attached.

The captions live here rather than in the stage that produces each table so the
whole set reads as one document and the report order is defined in one place.
`plots.CAPTIONS` mirrors this for the figures.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TABLE_INDEX = "index.csv"

# filename -> (label, caption), in report order. The order is load-bearing:
# `_update_index` sorts the manifest by it, so a table's position in this dict
# is its position in the index however the stages happen to run.
CAPTIONS: dict[str, tuple[str, str]] = {
    "data_summary.csv": (
        "tab:data_summary",
        "S&P 500 traded volume by calendar year over the raw sample.",
    ),
    "event_profile.csv": (
        "tab:event_profile",
        "Average traded volume on scheduled-event sessions, relative to the "
        "trailing 20-session mean.",
    ),
    "weekday_profile.csv": (
        "tab:weekday_profile",
        "Average traded volume by weekday, relative to the trailing 20-session mean.",
    ),
    "log_volume_acf.csv": (
        "tab:log_volume_acf",
        "Autocorrelation of log traded volume at lags 1 to 40.",
    ),
    "feature_matrix.csv": (
        "tab:feature_matrix",
        "Shape of the version-3 feature matrix and of the chronological split.",
    ),
    "feature_groups.csv": (
        "tab:feature_groups",
        "Every version-3 predictor and the group it belongs to.",
    ),
    "feature_group_counts.csv": (
        "tab:feature_group_counts",
        "Number of version-3 predictors in each feature group.",
    ),
    "cv_folds.csv": (
        "tab:cv_folds",
        "Expanding-window cross-validation folds inside the training period.",
    ),
    "cv_fold_scores.csv": (
        "tab:cv_fold_scores",
        "Raw-scale R-squared and skill of every candidate configuration on every fold.",
    ),
    "cv_config_scores.csv": (
        "tab:cv_config_scores",
        "Fold-averaged cross-validation score of every candidate configuration.",
    ),
    "cv_selected.csv": (
        "tab:cv_selected",
        "Configuration chosen for each model by the one-standard-error rule.",
    ),
    "selected_params.csv": (
        "tab:selected_params",
        "Selected hyperparameters of each model, one row per parameter.",
    ),
    "m4_early_stopping.csv": (
        "tab:m4_early_stopping",
        "Tree count set by early stopping for each M4 objective-anchor pair.",
    ),
    "tune_early_stopping.csv": (
        "tab:tune_early_stopping",
        "Tree count set by early stopping for each M4 objective-anchor pair, "
        "before the Ray Tune search.",
    ),
    "tune_fold_scores.csv": (
        "tab:tune_fold_scores",
        "Per-fold score of every Ray Tune trial, including trials ASHA stopped early.",
    ),
    "tune_config_scores.csv": (
        "tab:tune_config_scores",
        "Fold-averaged score of every Ray Tune trial, with the pruned trials flagged.",
    ),
    "tune_selected.csv": (
        "tab:tune_selected",
        "Configuration chosen by the one-standard-error rule from the Ray Tune search.",
    ),
    "test_metrics.csv": (
        "tab:test_metrics",
        "Out-of-sample accuracy on the 2017-2018 test period, raw volume scale.",
    ),
    "test_metrics_by_year.csv": (
        "tab:test_metrics_by_year",
        "Out-of-sample accuracy split by calendar year of the test period.",
    ),
    "predictions.csv": (
        "tab:predictions",
        "Per-session realised volume and each model's forecast over the test period.",
    ),
    "dm_tests.csv": (
        "tab:dm_tests",
        "Diebold-Mariano tests of equal squared-error accuracy between model pairs.",
    ),
    "m3_coefficients.csv": (
        "tab:m3_coefficients",
        "Fitted M3 AR(p)-X coefficients with HAC standard errors.",
    ),
    "m4_feature_importance.csv": (
        "tab:m4_feature_importance",
        "M4 XGBoost gain importance, averaged over the seed ensemble.",
    ),
    "m4_shap_summary.csv": (
        "tab:m4_shap_summary",
        "M4 features ranked by mean absolute TreeSHAP contribution over the test "
        "period, in log points.",
    ),
    "m4_shap_by_group.csv": (
        "tab:m4_shap_by_group",
        "M4 SHAP contributions rolled up to the five feature groups.",
    ),
    "m4_shap_vs_gain.csv": (
        "tab:m4_shap_vs_gain",
        "M4 SHAP ranking against XGBoost's own split-gain ranking, feature by feature.",
    ),
    "m4_shap_session.csv": (
        "tab:m4_shap_session",
        "SHAP breakdown of the single test-period forecast the features moved "
        "furthest, from the base value to the model margin.",
    ),
    "m4_shap_values.csv": (
        "tab:m4_shap_values",
        "Per-session TreeSHAP contribution of every M4 feature over the test "
        "period, with the base value.",
    ),
    "vix_control.csv": (
        "tab:vix_control",
        "Control check that M0-M3 forecasts are unchanged when the VIX block is removed.",
    ),
    "vix_seed_scores.csv": (
        "tab:vix_seed_scores",
        "M4 test accuracy with and without VIX, paired over individual random seeds.",
    ),
    "vix_test_metrics.csv": (
        "tab:vix_test_metrics",
        "M4 test accuracy with VIX, without VIX, and after re-tuning without VIX.",
    ),
    "vix_predictions.csv": (
        "tab:vix_predictions",
        "Per-session forecasts used by the VIX feature-block ablation.",
    ),
    "vix_fold_scores.csv": (
        "tab:vix_fold_scores",
        "M4 accuracy with and without VIX on each expanding validation fold.",
    ),
    "vix_dm_lags.csv": (
        "tab:vix_dm_lags",
        "Sensitivity of the VIX ablation's Diebold-Mariano test to the HAC lag.",
    ),
    "vix_significance.csv": (
        "tab:vix_significance",
        "Seed, validation-fold, and test-period significance checks for the VIX block.",
    ),
    "residual_summary.csv": (
        "tab:residual_summary",
        "Shape of each model's test-period residual distribution, with a "
        "HAC unbiasedness test, Durbin-Watson and lag-1 autocorrelation.",
    ),
    "residual_acf.csv": (
        "tab:residual_acf",
        "Autocorrelation and partial autocorrelation of each model's residuals to "
        "lag 40, with the autocorrelation of their squares and absolute values.",
    ),
    "residual_ljung_box.csv": (
        "tab:residual_ljung_box",
        "Ljung-Box tests at six lags on the residuals and on their squares; the "
        "latter is the McLeod-Li test for ARCH effects.",
    ),
    "residual_arch_lm.csv": (
        "tab:residual_arch_lm",
        "Engle ARCH-LM tests for conditional heteroscedasticity at four lag orders.",
    ),
    "residual_heteroscedasticity.csv": (
        "tab:residual_heteroscedasticity",
        "Breusch-Pagan, White and tercile-variance-ratio tests of whether the "
        "residual variance depends on the size of the forecast.",
    ),
    "residual_variance_profile.csv": (
        "tab:residual_variance_profile",
        "Residual spread within each quintile of the forecast, which is the shape "
        "behind the heteroscedasticity tests.",
    ),
    "residual_normality.csv": (
        "tab:residual_normality",
        "Jarque-Bera, Shapiro-Wilk, D'Agostino and Anderson-Darling normality "
        "tests on each model's standardised residuals.",
    ),
    "residual_stationarity.csv": (
        "tab:residual_stationarity",
        "ADF and KPSS tests on each model's residuals, whose null hypotheses are "
        "opposites.",
    ),
    "residual_by_year.csv": (
        "tab:residual_by_year",
        "Residual mean, spread and worst miss within each year of the test period.",
    ),
    "residual_extremes.csv": (
        "tab:residual_extremes",
        "The ten largest log-scale misses per model, with their dates.",
    ),
    "residual_verdicts.csv": (
        "tab:residual_verdicts",
        "Which residual diagnostics each model passes, with the number of lags at "
        "which each portmanteau test rejects.",
    ),
    "residuals.csv": (
        "tab:residuals",
        "Per-session forecast error of every model on both the raw and the log "
        "scale, over the test period.",
    ),
}


def write(directory: Path, filename: str, frame: pd.DataFrame) -> Path:
    """Write a result table and update the caption index alongside it.

    The single entry point for every table, so no CSV can reach `results/` with
    no manifest entry.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    # index=False throughout: every table carries its keys as real columns, so
    # a pandas index would only add an unnamed column to parse around.
    frame.to_csv(path, index=False)
    _update_index(directory, filename, frame)
    return path


def _update_index(directory: Path, filename: str, frame: pd.DataFrame) -> None:
    """Insert or replace this table's row in `index.csv`, in report order."""
    path = directory / TABLE_INDEX
    # An uncaptioned table still gets an entry — with a derived label and an
    # empty caption — rather than being left out of the manifest entirely.
    label, caption = CAPTIONS.get(filename, (f"tab:{Path(filename).stem}", ""))
    row = {
        "table_id": Path(filename).stem,
        "file": filename,
        "label": label,
        "caption": caption,
        # Shape and column list let a reader check they have the table they
        # think they have without opening a 200k-row CSV.
        "n_rows": len(frame),
        "n_columns": frame.shape[1],
        "columns": ";".join(str(c) for c in frame.columns),
    }
    # Read-modify-write rather than append: stages get re-run, and the index has
    # to end up with one row per table either way.
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=list(row))
    # A different pipeline backend may have populated the same directory on an
    # earlier run. Drop manifest rows whose files have since been removed so a
    # clean reference run cannot advertise stale experimental outputs.
    if not existing.empty:
        existing = existing.loc[
            existing["file"].map(lambda name: (directory / str(name)).exists())
        ]
    existing = existing[existing["file"] != filename]
    updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    # Sorting by CAPTIONS position keeps the manifest in report order no matter
    # which stage wrote last. Anything uncaptioned sorts to the end, then
    # alphabetically among itself.
    order = list(CAPTIONS)
    updated["_rank"] = updated["file"].apply(
        lambda f: order.index(f) if f in order else len(order)
    )
    updated = updated.sort_values(["_rank", "file"]).drop(columns="_rank")
    updated.to_csv(path, index=False)
