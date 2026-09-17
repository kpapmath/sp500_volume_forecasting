#!/usr/bin/env python3
"""Stage 3: choose each model's configuration by expanding-window cross-validation.

One tuning function per model, all of them going through `tuning.cross_validate`
so that every configuration is scored on the same folds and selected by the same
one-standard-error rule.

M4 is the exception and is searched in three passes: an early-stopping probe
fixes the tree budget, a first grid settles the three modelling switches
(objective, anchor, recency decay), and a random search then tunes the ordinary
hyperparameters with those switches held fixed. Searching all of it at once
would need an order of magnitude more fits to cover the space as well.

The chosen configurations are written to `artifacts/selected_params.json`, which
is the only thing stage 4 needs from this one.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import cli, results  # noqa: E402
from volume_forecast.features import feature_columns  # noqa: E402
from volume_forecast.models.baselines import SmootherBlend  # noqa: E402
from volume_forecast.models.boosting import BoostedLogVolume  # noqa: E402
from volume_forecast.models.linear import OlsLogModel, lag_columns  # noqa: E402
from volume_forecast.models.timeseries import DEFAULT_EXOG, ArxLogVolume  # noqa: E402
from volume_forecast.split import expanding_folds, train_test_split  # noqa: E402
from volume_forecast.tuning import cross_validate, random_search_grid  # noqa: E402

log = logging.getLogger("cv")

# How aggressive each recency half-life is, for the complexity tie-break.
# 0 means no decay and is the simplest; 4 years is the strongest.
HALFLIFE_COMPLEXITY = {0: 0, 8: 1, 4: 2}


def _halflife(value: float | int) -> float | None:
    """`0` is the grid's spelling of "no decay"; the model wants `None`."""
    return float(value) if value else None


def _anchor(value: str) -> str | None:
    """Likewise `"none"` for the absent anchor, which keeps the grid labels readable."""
    return None if value == "none" else value


def switch_complexity(p: dict[str, Any]) -> float:
    """Count how far an M4 configuration departs from the plainest one.

    Each switch away from the default costs a point, so the one-SE rule falls
    back on plain squared error with no anchor and no decay unless a departure
    actually earns its place.
    """
    return (
        (p.get("anchor", "none") != "none")
        + (p.get("objective", "squarederror") != "squarederror")
        + HALFLIFE_COMPLEXITY[int(p.get("recency_halflife", 0))]
    )


def tune_smoother(folds: list, halflives: list[int]) -> tuple[dict[str, Any], list]:
    """M1: sweep the EWMA half-life and the blend weight exhaustively.

    Complexity is `1 - lam`, so a tie is broken towards persistence.
    """
    grid = [
        {"halflife": halflife, "lam": round(float(lam), 2)}
        for halflife in halflives
        for lam in np.arange(0.0, 1.01, 0.05)
    ]
    selected, fold_table, config_table = cross_validate(
        "M1_smoother", "smoother",
        lambda p: SmootherBlend(halflife=p["halflife"], lam=p["lam"]),
        grid, folds, complexity_of=lambda p: 1.0 - p["lam"],
    )
    return selected.params, [fold_table, config_table]


def tune_ols_lags(folds: list, frame: pd.DataFrame, lags: list[int]) -> tuple[dict, list]:
    """M2: choose how many volume lags to regress on; fewer lags is simpler."""
    grid = [{"max_lag": lag} for lag in lags]
    selected, fold_table, config_table = cross_validate(
        "M2_ols_lags", "linear",
        lambda p: OlsLogModel(lag_columns(frame, max_lag=p["max_lag"]), name="M2_ols_lags"),
        grid, folds, complexity_of=lambda p: p["max_lag"],
    )
    return selected.params, [fold_table, config_table]


def tune_arx(folds: list, orders: list[int]) -> tuple[dict[str, Any], list]:
    """M3: autoregressive order crossed with whether the calendar block is used.

    Carrying the exogenous block counts as one point of complexity, so the
    calendar has to pay for itself against a pure AR of the same order.
    """
    grid = [{"p": p, "use_exog": use} for p in orders for use in (True, False)]
    selected, fold_table, config_table = cross_validate(
        "M3_arx", "timeseries",
        lambda p: ArxLogVolume(p=p["p"], exog=DEFAULT_EXOG if p["use_exog"] else None),
        grid, folds, complexity_of=lambda p: p["p"] + (1 if p["use_exog"] else 0),
    )
    return selected.params, [fold_table, config_table]


def tune_boosting(
    columns: list[str], folds: list, seed: int, mcfg: dict[str, Any]
) -> tuple[dict[str, Any], list, pd.DataFrame]:
    """M4 in three passes: tree-count probe, then switches, then hyperparameters.

    Returns the winning configuration, the four CV tables the two passes
    produced, and the probe's own results.
    """
    objectives = list(mcfg["objectives"])
    anchors = list(mcfg["anchors"])
    halflives = [int(h) for h in mcfg["recency_halflives"]]
    reference = dict(mcfg["reference"])
    n_jobs = int(mcfg.get("n_jobs", 4))

    def make(p: dict[str, Any]) -> BoostedLogVolume:
        """One candidate; used unchanged by both search passes."""
        # The switches are constructor arguments rather than XGBoost
        # hyperparameters, so they are separated out here.
        params = {k: v for k, v in p.items()
                  if k not in ("objective", "anchor", "recency_halflife")}
        return BoostedLogVolume(
            # A single seed during the search: the full ensemble is five times
            # the cost for a distinction the one-SE band would absorb anyway.
            columns, params=params, seeds=(seed,), objective=p["objective"],
            anchor=_anchor(p["anchor"]), recency_halflife=_halflife(p["recency_halflife"]),
            n_jobs=n_jobs,
        )

    # --- pass 1: how many trees does each objective/anchor pair want? -----
    # Early stopping answers this far more cheaply than adding `n_estimators`
    # to the grid, and the answer genuinely differs by pair — a raw-scale
    # objective converges on a different schedule from a log-scale one.
    trees: dict[tuple[str, str], int] = {}
    probe_rows: list[dict[str, Any]] = []
    for objective in objectives:
        for anchor in anchors:
            probe = BoostedLogVolume(
                columns, seeds=(seed,), objective=objective,
                anchor=_anchor(anchor), n_jobs=n_jobs,
            )
            best = [probe.best_iteration(fit, val) for _, fit, val in folds]
            # Median over the folds so one late-stopping year cannot set the
            # budget; the 10% margin leaves room for the stronger regularisation
            # the next pass may pick.
            trees[(objective, anchor)] = int(np.median(best) * 1.1)
            probe_rows.append({
                "objective": objective, "anchor": anchor,
                "median_best_iteration": float(np.median(best)),
                "n_estimators": trees[(objective, anchor)],
                "per_fold": ";".join(str(b) for b in best),
            })
            log.info("early stopping (%s, anchor=%s): %d trees, folds %s",
                     objective, anchor, trees[(objective, anchor)], best)

    # --- pass 2: the three modelling switches, at the reference tree shape ---
    # A full product, not a sample: 18 combinations, and each one is a genuinely
    # different model rather than a different setting of the same one.
    stage_a = [
        {**reference, "n_estimators": trees[(objective, anchor)],
         "objective": objective, "anchor": anchor, "recency_halflife": hl}
        for objective in objectives for anchor in anchors for hl in halflives
    ]
    switches, folds_a, configs_a = cross_validate(
        "M4_xgboost", "boosting", make, stage_a, folds,
        stage="switches", complexity_of=switch_complexity,
    )
    chosen = switches.params
    n_estimators = int(chosen["n_estimators"])

    # --- pass 3: ordinary hyperparameters, switches now fixed ---------------
    # Tuples are sampled uniformly; the callables draw from a continuous range.
    # `reg_lambda` is drawn log-uniformly because it spans two decades and what
    # matters is its order of magnitude.
    space: dict[str, Any] = {
        "max_depth": (2, 3, 4, 5, 6),
        "min_child_weight": (1, 5, 10, 20, 50),
        "subsample": lambda rng: round(float(rng.uniform(0.6, 1.0)), 2),
        "colsample_bytree": lambda rng: round(float(rng.uniform(0.5, 1.0)), 2),
        "reg_lambda": lambda rng: round(float(10 ** rng.uniform(-1, 1)), 3),
        "reg_alpha": (0.0, 0.1, 1.0),
        "gamma": (0.0, 0.1, 0.5),
        "learning_rate": (0.02, 0.05, 0.1),
    }
    fixed = {k: chosen[k] for k in ("objective", "anchor", "recency_halflife")}
    stage_b = [
        {**draw, "n_estimators": n_estimators, **fixed}
        for draw in random_search_grid(space, n_iter=int(mcfg["n_iter"]), seed=seed)
    ]
    # Depth is the complexity measure now: with the switches settled, tree depth
    # is what decides how much the model can memorise.
    selected, folds_b, configs_b = cross_validate(
        "M4_xgboost", "boosting", make, stage_b, folds,
        stage="hyperparameters", complexity_of=lambda p: p["max_depth"],
    )
    return (
        selected.params,
        [folds_a, configs_a, folds_b, configs_b],
        pd.DataFrame(probe_rows),
    )


def main() -> int:
    """Tune M1-M4, write the CV tables, and save the chosen configurations."""
    args = cli.base_parser("Expanding-window cross-validation of M0-M4.").parse_args()
    cfg = cli.setup(args)
    artifacts = cli.artifacts_dir(cfg)
    tables = cli.tables_dir(cfg)

    frame = cli.load_features(cfg)
    columns = feature_columns(frame)
    split = train_test_split(frame, cfg)
    folds = list(expanding_folds(split.train, cfg["split"]["cv_validation_years"]))
    log.info("%d folds, %d training rows, %d predictors",
             len(folds), len(split.train), len(columns))

    mcfg = cfg["models"]
    fold_tables: list[pd.DataFrame] = []
    config_tables: list[pd.DataFrame] = []
    selected: dict[str, dict[str, Any]] = {}

    def collect(staged: list[pd.DataFrame]) -> None:
        """Sort each returned table into the per-fold or per-config pile.

        Told apart by their columns rather than by position, so a tuner that
        returns two tables and one that returns four are handled identically.
        """
        for table in staged:
            (fold_tables if "validation_year" in table.columns else config_tables).append(table)

    selected["M1_smoother"], staged = tune_smoother(folds, list(mcfg["m1_halflives"]))
    collect(staged)
    selected["M2_ols_lags"], staged = tune_ols_lags(folds, frame, list(mcfg["m2_max_lags"]))
    collect(staged)
    selected["M3_arx"], staged = tune_arx(folds, list(mcfg["m3_orders"]))
    collect(staged)
    selected["M4_xgboost"], staged, probes = tune_boosting(
        columns, folds, cli.seed_of(cfg), mcfg["m4"]
    )
    collect(staged)

    fold_scores = pd.concat(fold_tables, ignore_index=True)
    config_scores = pd.concat(config_tables, ignore_index=True)
    results.write(tables, "cv_fold_scores.csv", fold_scores)
    results.write(tables, "cv_config_scores.csv", config_scores)
    results.write(tables, "m4_early_stopping.csv", probes)

    # M0 is absent from all of this: persistence has nothing to tune.
    chosen = config_scores[config_scores["selected"]]
    keep = ["model", "family", "stage", "config", "complexity", "mean_r2", "sd_r2",
            "se_r2", "mean_skill", "n_folds"]
    results.write(tables, "cv_selected.csv",
                  chosen[keep].sort_values("mean_r2", ascending=False).reset_index(drop=True))

    params_rows = [
        {"model": model, "parameter": key, "value": value}
        for model, params in selected.items() for key, value in params.items()
    ]
    # Listed anyway, so the table covers the whole ladder and a reader is not
    # left wondering whether M0 was forgotten.
    params_rows.append({"model": "M0_persistence", "parameter": "none", "value": ""})
    results.write(tables, "selected_params.csv", pd.DataFrame(params_rows))

    # The hand-off to stage 4. `default=str` catches any numpy scalar that
    # survived the grid, which json cannot serialise on its own.
    (artifacts / "selected_params.json").write_text(
        json.dumps(selected, indent=2, default=str)
    )
    log.info("selected configurations:\n%s",
             chosen[["model", "stage", "config", "mean_r2"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
