#!/usr/bin/env python3
"""Ray Tune + MLflow fine-tuning of the model ladder.

Same folds and same one-standard-error selection rule as script 03; the grid is
replaced by an adaptive search and every trial is recorded in MLflow.

    python3 scripts/05_ray_tune.py --models M4_xgboost --promote

This is the selection stage used by `make all`. Its output lands in `tune_*.csv`
and `selected_params_ray.json` rather than overwriting stage 3's files; only
`--promote` moves a result into the file stage 4 reads (`make all` supplies it).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import cli, results, tune_ray  # noqa: E402
from volume_forecast.features import feature_columns  # noqa: E402
from volume_forecast.split import expanding_folds, train_test_split  # noqa: E402

log = logging.getLogger("tune")

ALL_MODELS = ("M1_smoother", "M2_ols_lags", "M3_arx", "M4_xgboost")


def parse_args() -> Any:
    """The base flags plus the four this stage adds."""
    parser = cli.base_parser("Ray Tune search over M1-M4, logged to MLflow.")
    parser.add_argument(
        "--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS),
        help="subset of the ladder to tune (default: all tunable models)",
    )
    parser.add_argument(
        "--num-samples", type=int, default=None,
        help="override tuning.num_samples for this run",
    )
    parser.add_argument(
        "--promote", action="store_true",
        help="also write artifacts/selected_params.json, so script 04 fits these params",
    )
    parser.add_argument(
        "--mlflow-uri", default=None,
        help="override tuning.mlflow_tracking_uri (env MLFLOW_TRACKING_URI also works)",
    )
    return parser.parse_args()


def _tuning_config(cfg: dict[str, Any], args: Any) -> dict[str, Any]:
    """Merge the `tuning:` config block with the command-line overrides.

    Precedence runs flag, then environment, then config — the usual order, and
    the one the Docker setup depends on, since it supplies the tracking URI
    through the environment.
    """
    import os

    # Copied so the overrides below cannot leak back into the parsed config.
    tcfg = dict(cfg.get("tuning", {}))
    uri = args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI") or tcfg.get(
        "mlflow_tracking_uri"
    )
    tcfg["mlflow_tracking_uri"] = uri
    if args.num_samples is not None:
        tcfg["num_samples"] = args.num_samples
    if args.quiet:
        tcfg["verbose"] = 0  # --quiet silences Ray's live trial table too
    return tcfg


def _init_ray(tcfg: dict[str, Any]) -> None:
    """Attach to a Ray cluster if one is configured, otherwise start a local one."""
    import os

    import ray

    # Re-running inside one process — a notebook, a test — must not try to start
    # a second runtime.
    if ray.is_initialized():
        return
    address = os.environ.get("RAY_ADDRESS") or tcfg.get("ray_address")
    if address:
        log.info("connecting to Ray cluster at %s", address)
        ray.init(address=str(address), ignore_reinit_error=True)
        return
    # Local runtime: null in the config means "use every core". The dashboard
    # is off and worker logs are kept out of the driver so the stage's own
    # logging stays readable.
    num_cpus = tcfg.get("num_cpus")
    ray.init(
        num_cpus=int(num_cpus) if num_cpus else None,
        include_dashboard=False,
        ignore_reinit_error=True,
        log_to_driver=False,
    )


def _log_summary_run(
    tcfg: dict[str, Any], selected: dict[str, dict[str, Any]],
    scores: pd.DataFrame, artifacts: Path, tables: Path,
) -> None:
    """One MLflow run holding the outcome of the whole search."""
    uri = tcfg.get("mlflow_tracking_uri")
    if not uri:
        log.info("no MLflow tracking URI configured; skipping summary run")
        return
    import mlflow

    mlflow.set_tracking_uri(str(uri))
    mlflow.set_experiment(str(tcfg.get("mlflow_experiment", "volume_forecast")))
    with mlflow.start_run(run_name="ray-tune-selection") as run:
        mlflow.set_tags({"project": "volume_forecast", "stage": "selection"})
        for model, params in selected.items():
            for key, value in params.items():
                mlflow.log_param(f"{model}.{key}", value)
        for _, row in scores.iterrows():
            mlflow.log_metric(f"{row['model']}.mean_r2", float(row["mean_r2"]))
            mlflow.log_metric(f"{row['model']}.mean_skill", float(row["mean_skill"]))
        for name in ("tune_selected.csv", "tune_config_scores.csv", "tune_fold_scores.csv"):
            path = tables / name
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="tables")
        mlflow.log_artifact(str(artifacts / "selected_params_ray.json"), artifact_path="params")
        log.info("MLflow selection run: %s", run.info.run_id)


def main() -> int:
    """Run the configured searches, write the tune tables, optionally promote."""
    args = parse_args()
    cfg = cli.setup(args)
    artifacts = cli.artifacts_dir(cfg)
    tables = cli.tables_dir(cfg)
    tcfg = _tuning_config(cfg, args)
    seed = cli.seed_of(cfg)

    frame = cli.load_features(cfg)
    columns = feature_columns(frame)
    split = train_test_split(frame, cfg)
    folds = list(expanding_folds(split.train, cfg["split"]["cv_validation_years"]))
    log.info("%d folds, %d training rows, %d predictors",
             len(folds), len(split.train), len(columns))

    _init_ray(tcfg)

    mcfg = cfg["models"]
    num_samples = int(tcfg.get("num_samples", 40))
    storage = str(cli.resolve(tcfg.get("storage_path", "artifacts/ray_results")))
    Path(storage).mkdir(parents=True, exist_ok=True)

    # Built in ladder order so the tables come out in the same order as stage 3's.
    specs: list[tune_ray.SearchSpec] = []
    if "M1_smoother" in args.models:
        specs.append(tune_ray.smoother_spec(mcfg, num_samples))
    if "M2_ols_lags" in args.models:
        specs.append(tune_ray.ols_spec(mcfg, num_samples))
    if "M3_arx" in args.models:
        specs.append(tune_ray.arx_spec(mcfg, num_samples))
    if "M4_xgboost" in args.models:
        m4cfg = mcfg["m4"]
        n_jobs = int(tcfg.get("cpus_per_trial", m4cfg.get("n_jobs", 4)))
        # The tree budget is probed once, up front, and then held fixed for
        # every trial — exactly as in stage 3, so the two searches stay
        # comparable rather than differing in what they searched over.
        trees, probes = tune_ray.early_stopping_probe(columns, folds, m4cfg, seed, n_jobs)
        results.write(tables, "tune_early_stopping.csv", probes)
        specs.append(
            tune_ray.boosting_spec(m4cfg, columns, trees, seed, num_samples, n_jobs)
        )

    selected: dict[str, dict[str, Any]] = {}
    fold_tables: list[pd.DataFrame] = []
    config_tables: list[pd.DataFrame] = []

    for spec in specs:
        params, fold_frame, config_frame = tune_ray.tune_model(
            spec, folds, tcfg, seed, storage
        )
        selected[spec.model] = tune_ray.json_safe(params)
        fold_tables.append(fold_frame)
        config_tables.append(config_frame)

    fold_scores = pd.concat(fold_tables, ignore_index=True)
    config_scores = pd.concat(config_tables, ignore_index=True)
    results.write(tables, "tune_fold_scores.csv", fold_scores)
    results.write(tables, "tune_config_scores.csv", config_scores)

    keep = ["model", "family", "stage", "config", "complexity", "mean_r2", "sd_r2",
            "se_r2", "mean_skill", "n_folds"]
    chosen = config_scores[config_scores["selected"]][keep]
    # An adaptive sampler can draw the same configuration twice; one row per model.
    chosen = (
        chosen.drop_duplicates(subset=["model", "stage", "config"])
        .sort_values("mean_r2", ascending=False)
        .reset_index(drop=True)
    )
    results.write(tables, "tune_selected.csv", chosen)

    # Always written under its own name, so a search can be inspected without
    # disturbing what stage 4 would fit.
    (artifacts / "selected_params_ray.json").write_text(
        json.dumps(selected, indent=2, default=str)
    )
    if args.promote:
        target = artifacts / "selected_params.json"
        # Merged, not replaced: tuning M4 alone must leave stage 3's choices for
        # M1-M3 in place.
        merged = json.loads(target.read_text()) if target.exists() else {}
        merged.update(selected)
        target.write_text(json.dumps(merged, indent=2, default=str))
        log.info("promoted %s into %s", ", ".join(selected), target)

    _log_summary_run(tcfg, selected, chosen, artifacts, tables)

    log.info("tuned configurations:\n%s",
             chosen[["model", "config", "mean_r2"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
