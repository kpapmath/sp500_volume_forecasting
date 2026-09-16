from __future__ import annotations

from pathlib import Path

import pandas as pd

TABLE_INDEX = "index.csv"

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
}


def write(directory: Path, filename: str, frame: pd.DataFrame) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    frame.to_csv(path, index=False)
    _update_index(directory, filename, frame)
    return path


def _update_index(directory: Path, filename: str, frame: pd.DataFrame) -> None:
    path = directory / TABLE_INDEX
    label, caption = CAPTIONS.get(filename, (f"tab:{Path(filename).stem}", ""))
    row = {
        "table_id": Path(filename).stem,
        "file": filename,
        "label": label,
        "caption": caption,
        "n_rows": len(frame),
        "n_columns": frame.shape[1],
        "columns": ";".join(str(c) for c in frame.columns),
    }
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=list(row))
    existing = existing[existing["file"] != filename]
    updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    order = list(CAPTIONS)
    updated["_rank"] = updated["file"].apply(
        lambda f: order.index(f) if f in order else len(order)
    )
    updated = updated.sort_values(["_rank", "file"]).drop(columns="_rank")
    updated.to_csv(path, index=False)
