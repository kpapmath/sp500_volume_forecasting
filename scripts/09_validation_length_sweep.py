#!/usr/bin/env python3
"""Stage 9: does the length of a validation fold change which M4 gets selected?

For each candidate block length the stage runs a full Ray Tune search over the
same span of validation data, then asks two separate questions of the winner:

* how it scores on a *common* yardstick — the one-year folds — because a mean
  R-squared computed over half-year blocks and one computed over two-year blocks
  are not the same number and cannot be ranked against each other directly;
* how it scores on the 2017-2018 test period, which is reported for every block
  length but never used to choose between them.

That split is the point of the stage. Selecting the block length on the test
period would spend the only clean out-of-sample estimate in the project on a
tuning decision, so the choice is made on the reference folds and the test
column is there to be read afterwards.

    python3 scripts/09_validation_length_sweep.py --train-start 2008-01-01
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
from volume_forecast.evaluate import r2, skill_score  # noqa: E402
from volume_forecast.features import feature_columns  # noqa: E402
from volume_forecast.models.boosting import boosting_from_selected  # noqa: E402
from volume_forecast.split import train_test_split, validation_blocks  # noqa: E402
from volume_forecast.tuning import CandidateResult, score_candidate, select_one_se  # noqa: E402

log = logging.getLogger("sweep")

MODEL = "M4_xgboost"


def parse_args() -> Any:
    """The base flags plus the four this stage adds."""
    parser = cli.base_parser("Sweep validation-fold length for M4, logged to MLflow.")
    parser.add_argument(
        "--block-months", nargs="+", type=int, default=[6, 12, 24],
        help="validation block lengths to compare (default: 6 12 24)",
    )
    parser.add_argument(
        "--reference-block", type=int, default=12,
        help="block length used as the common yardstick for selection (default: 12)",
    )
    parser.add_argument(
        "--num-samples", type=int, default=None,
        help="override tuning.num_samples for every search in the sweep",
    )
    parser.add_argument(
        "--mlflow-uri", default=None,
        help="override tuning.mlflow_tracking_uri (env MLFLOW_TRACKING_URI also works)",
    )
    return parser.parse_args()


def _tuning_config(cfg: dict[str, Any], args: Any) -> dict[str, Any]:
    """Merge the `tuning:` block with the overrides — flag, then env, then config."""
    import os

    tcfg = dict(cfg.get("tuning", {}))
    tcfg["mlflow_tracking_uri"] = (
        args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI")
        or tcfg.get("mlflow_tracking_uri")
    )
    if args.num_samples is not None:
        tcfg["num_samples"] = args.num_samples
    if args.quiet:
        tcfg["verbose"] = 0
    return tcfg


def _score_on_test(
    params: dict[str, Any], columns: list[str], split: Any, seed: int, m4cfg: dict[str, Any]
) -> dict[str, float]:
    """Refit the selected configuration the way stage 4 would, and score 2017-2018.

    The full seed ensemble, not the single seed the search runs on: the number
    being compared has to be the one this configuration would actually ship.
    """
    n_seeds = int(m4cfg.get("n_seeds", 5))
    model = boosting_from_selected(
        columns, dict(params), seeds=tuple(range(seed, seed + n_seeds)),
        n_jobs=int(m4cfg.get("n_jobs", 4)),
    )
    model.fit(split.train)
    predicted = model.predict(split.test)
    actual = split.test["v_next"].to_numpy(dtype=float)
    reference = split.test["v_today"].to_numpy(dtype=float)
    return {"test_r2": r2(actual, predicted), "test_skill": skill_score(
        actual, predicted, reference
    )}


def _score_on_reference(
    params: dict[str, Any], columns: list[str], folds: Any, seed: int, m4cfg: dict[str, Any]
) -> CandidateResult:
    """Re-score one configuration on the common folds, so block lengths compare.

    A single seed, matching what the searches themselves used — the comparison
    is between configurations, and giving this one an ensemble the candidates
    never had would flatter it.
    """
    def factory(p: dict[str, Any]) -> Any:
        return boosting_from_selected(
            columns, dict(p), seeds=(seed,), n_jobs=int(m4cfg.get("n_jobs", 4))
        )

    return score_candidate(factory, params, folds)


def _log_sweep_run(tcfg: dict[str, Any], table: pd.DataFrame, tables: Path) -> None:
    """One MLflow run holding the sweep's comparison table."""
    uri = tcfg.get("mlflow_tracking_uri")
    if not uri:
        log.info("no MLflow tracking URI configured; skipping sweep run")
        return
    import mlflow

    mlflow.set_tracking_uri(str(uri))
    mlflow.set_experiment(str(tcfg.get("mlflow_experiment", "volume_forecast")))
    with mlflow.start_run(run_name="validation-length-sweep") as run:
        mlflow.set_tags({"project": "volume_forecast", "stage": "validation_sweep"})
        for _, row in table.iterrows():
            tag = f"block{int(row['block_months'])}m"
            for metric in ("cv_r2_own", "cv_r2_ref", "test_r2", "test_skill"):
                mlflow.log_metric(f"{tag}.{metric}", float(row[metric]))
        path = tables / "validation_length_sweep.csv"
        if path.exists():
            mlflow.log_artifact(str(path), artifact_path="tables")
        log.info("MLflow sweep run: %s", run.info.run_id)


def main() -> int:
    """Tune M4 once per block length, then compare the winners like for like."""
    args = parse_args()
    cfg = cli.setup(args)
    artifacts = cli.artifacts_dir(cfg)
    tables = cli.tables_dir(cfg)
    tcfg = _tuning_config(cfg, args)
    seed = cli.seed_of(cfg)

    frame = cli.load_features(cfg)
    columns = feature_columns(frame)
    split = train_test_split(frame, cfg)
    years = list(cfg["split"]["cv_validation_years"])
    m4cfg = cfg["models"]["m4"]
    n_jobs = int(tcfg.get("cpus_per_trial", m4cfg.get("n_jobs", 4)))
    num_samples = int(tcfg.get("num_samples", 40))

    log.info("train %s, test %s", len(split.train), len(split.test))
    log.info("sweeping block lengths %s over validation years %s", args.block_months, years)

    reference_folds = list(validation_blocks(split.train, years, args.reference_block))
    if not reference_folds:
        raise SystemExit("reference folds are empty; check --train-start against the data")

    import ray

    if not ray.is_initialized():
        num_cpus = tcfg.get("num_cpus")
        ray.init(
            num_cpus=int(num_cpus) if num_cpus else None, include_dashboard=False,
            ignore_reinit_error=True, log_to_driver=False,
        )

    storage = str(cli.resolve(tcfg.get("storage_path", "artifacts/ray_results")))
    Path(storage).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    chosen: dict[int, dict[str, Any]] = {}
    reference_results: list[CandidateResult] = []
    fold_frames: list[pd.DataFrame] = []

    for months in args.block_months:
        folds = list(validation_blocks(split.train, years, months))
        if not folds:
            log.warning("block length %dm yields no folds; skipping", months)
            continue
        log.info("--- %dm blocks: %d folds (%s)", months, len(folds),
                 ", ".join(str(f[0]) for f in folds))

        trees, _ = tune_ray.early_stopping_probe(columns, folds, m4cfg, seed, n_jobs)
        # A distinct stage name per block length keeps the Ray run directories
        # and the MLflow trial names from colliding across the sweep.
        spec = tune_ray.boosting_spec(m4cfg, columns, trees, seed, num_samples, n_jobs)
        spec = replace_stage(spec, f"ray-{months}m")
        params, fold_frame, config_frame = tune_ray.tune_model(
            spec, folds, tcfg, seed, storage
        )

        selected_row = config_frame[config_frame["selected"]].iloc[0]
        reference = _score_on_reference(params, columns, reference_folds, seed, m4cfg)
        reference_results.append(reference)
        test = _score_on_test(params, columns, split, seed, m4cfg)

        fold_frame = fold_frame.assign(block_months=months)
        fold_frames.append(fold_frame)
        chosen[months] = params
        rows.append({
            "block_months": months,
            "scheme": {6: "6-month", 12: "1-year", 24: "2-year"}.get(months, f"{months}-month"),
            "n_folds": len(folds),
            "folds": " ".join(str(f[0]) for f in folds),
            "config": selected_row["config"],
            # Its own folds: what the search itself optimised. Not comparable
            # across block lengths, and kept only to show the gap.
            "cv_r2_own": float(selected_row["mean_r2"]),
            "se_r2_own": float(selected_row["se_r2"]),
            # The common yardstick, and the only column selection reads.
            "cv_r2_ref": reference.mean_r2,
            "se_r2_ref": reference.se_r2,
            "cv_skill_ref": reference.mean_skill,
            **test,
        })

    if not rows:
        raise SystemExit("no block length produced any folds")

    table = pd.DataFrame(rows)
    # One-SE rule again, now across block lengths, with "simpler" read as the
    # longer block: fewer, larger validation windows is the less elaborate
    # scheme, so a tie goes to it rather than to the most finely cut one.
    for result, months in zip(reference_results, table["block_months"], strict=True):
        result.complexity = -float(months)
    winner = select_one_se(reference_results)
    winning_months = int(-winner.complexity)

    table["picked_by_cv"] = table["block_months"] == winning_months
    table["picked_by_test"] = table["test_r2"] == table["test_r2"].max()
    table = table.sort_values("block_months").reset_index(drop=True)

    results.write(tables, "validation_length_sweep.csv", table)
    folds_table = pd.concat(fold_frames, ignore_index=True)
    results.write(tables, "validation_length_fold_scores.csv", folds_table)

    # Written under its own name. Promoting into selected_params.json is a
    # separate, deliberate step, exactly as with the Ray Tune stage.
    (artifacts / "selected_params_validation_sweep.json").write_text(
        json.dumps({MODEL: chosen[winning_months], "_block_months": winning_months},
                   indent=2, default=str)
    )

    _log_sweep_run(tcfg, table, tables)

    shown = ["scheme", "n_folds", "cv_r2_own", "cv_r2_ref", "test_r2",
             "picked_by_cv", "picked_by_test"]
    log.info("validation-length sweep:\n%s", table[shown].round(4).to_string(index=False))
    if not bool(table.loc[table["picked_by_cv"], "picked_by_test"].iloc[0]):
        best_test = table.loc[table["test_r2"].idxmax(), "scheme"]
        log.info("note: %s scored best on the test period but %s was selected on CV; "
                 "the test column is reported, not optimised",
                 best_test, table.loc[table["picked_by_cv"], "scheme"].iloc[0])
    return 0


def replace_stage(spec: tune_ray.SearchSpec, stage: str) -> tune_ray.SearchSpec:
    """A copy of the spec under a different stage name."""
    from dataclasses import replace

    return replace(spec, stage=stage)


if __name__ == "__main__":
    raise SystemExit(main())
