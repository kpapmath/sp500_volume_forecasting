"""Ray Tune search over the model ladder, with every trial logged to MLflow.

The procedure keeps the methodology of ``scripts/03_cross_validate.py``: each
candidate is scored on the same expanding-window folds, and the configuration
handed downstream is chosen by the one-standard-error rule, not by raw best
mean R-squared. Ray Tune replaces the hand-written grid with an adaptive
sampler, and reports after every fold so that ASHA can stop a hopeless
configuration before it has burned through all six folds.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.evaluate import r2, skill_score
from volume_forecast.models.base import Forecaster
from volume_forecast.models.baselines import SmootherBlend
from volume_forecast.models.boosting import BoostedLogVolume
from volume_forecast.models.linear import OlsLogModel, lag_columns
from volume_forecast.models.timeseries import DEFAULT_EXOG, ArxLogVolume
from volume_forecast.tuning import CandidateResult, label_of, select_one_se

log = logging.getLogger(__name__)

# The fold key is a label, not necessarily a year: sub-annual blocks are
# named `2011H1`, multi-year ones `2011-2012`.
Folds = Sequence[tuple[Any, pd.DataFrame, pd.DataFrame]]
Factory = Callable[[dict[str, Any], pd.DataFrame], Forecaster]

METRIC = "mean_r2"
MODE = "max"
# The "time" axis ASHA prunes along. Folds, not epochs: a trial's progress here
# is how many validation years it has been scored on.
FOLD_ATTR = "folds_done"

# Recency decay ranked by how aggressive it is — no decay is the simplest, a
# four-year half-life the strongest. Mirrors the ordering script 03 uses so the
# two searches penalise the same switch identically.
HALFLIFE_COMPLEXITY = {0: 0, 8: 1, 4: 2}


def _is_numeric(value: Any) -> bool:
    """Whether a fold label is a plain year, and so safe to log as a metric."""
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def report_metrics(metrics: dict[str, Any]) -> None:
    """Report one fold's running scores, across Ray's two reporting APIs."""
    try:
        from ray.tune import report
    except ImportError:  # Ray < 2.43
        from ray.train import report
    report(metrics)


INTEGER_PARAMS = frozenset({
    "halflife", "max_lag", "p", "max_depth", "min_child_weight",
    "n_estimators", "recency_halflife",
})


def clean_config(config: dict[str, Any]) -> dict[str, Any]:
    """Normalise one sampled configuration.

    ``tune.quniform`` returns values such as 0.6000000000000001, which would
    otherwise reach the model, the trial label and the saved parameters all
    slightly different from one another. Rounding here, before the config is
    used for anything, keeps the scored config and the reported config identical.
    """
    out: dict[str, Any] = {}
    for key, value in config.items():
        if isinstance(value, np.generic):
            value = value.item()
        if key in INTEGER_PARAMS and isinstance(value, (int, float)) and not isinstance(
            value, bool
        ):
            value = int(round(float(value)))
        elif isinstance(value, float):
            value = round(value, 6)
        out[key] = value
    return out


# --------------------------------------------------------------------------
# search spaces
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchSpec:
    """Everything Ray needs to tune one model of the ladder."""

    model: str
    family: str
    space: dict[str, Any]
    factory: Factory
    complexity_of: Callable[[dict[str, Any]], float]
    num_samples: int
    stage: str = "ray"
    # Adds parameters that were derived rather than sampled, so that the saved
    # configuration is enough on its own to rebuild the model.
    finalize: Callable[[dict[str, Any]], dict[str, Any]] | None = None


def _anchor(value: str | None) -> str | None:
    """Map the sampled `"none"` sentinel onto a real `None`.

    Search spaces and JSON both need a string; the model constructor wants None.
    """
    return None if value in ("none", None) else str(value)


def _halflife(value: float | int | None) -> float | None:
    """Same idea for recency decay, where `0` is the "no decay" spelling."""
    return float(value) if value else None


def switch_complexity(p: dict[str, Any]) -> float:
    """Penalise the M4 modelling switches exactly as script 03 does."""
    return (
        (p.get("anchor", "none") != "none")
        + (p.get("objective", "squarederror") != "squarederror")
        + HALFLIFE_COMPLEXITY[int(p.get("recency_halflife", 0))]
    )


def smoother_spec(mcfg: dict[str, Any], num_samples: int) -> SearchSpec:
    """M1 search space: EWMA half-life and the blend weight.

    Complexity is `1 - lam`, so ties break towards leaning on today's volume —
    the closer the blend sits to plain persistence, the simpler it is.
    """
    # Imported inside each spec so the module can be imported, and the rest of
    # the pipeline run, without Ray installed.
    from ray import tune

    return SearchSpec(
        model="M1_smoother",
        family="smoother",
        space={
            "halflife": tune.choice([int(h) for h in mcfg["m1_halflives"]]),
            "lam": tune.quniform(0.0, 1.0, 0.05),
        },
        factory=lambda p, _frame: SmootherBlend(
            halflife=int(p["halflife"]), lam=float(p["lam"])
        ),
        complexity_of=lambda p: 1.0 - float(p["lam"]),
        num_samples=num_samples,
    )


def ols_spec(mcfg: dict[str, Any], num_samples: int) -> SearchSpec:
    """M2 search space: how many volume lags to regress on.

    The lag count is itself the complexity measure, so the one-SE rule prefers
    the shortest specification that scores competitively.
    """
    from ray import tune

    lags = [int(v) for v in mcfg["m2_max_lags"]]
    return SearchSpec(
        model="M2_ols_lags",
        family="linear",
        space={"max_lag": tune.choice(lags)},
        factory=lambda p, frame: OlsLogModel(
            lag_columns(frame, max_lag=int(p["max_lag"])), name="M2_ols_lags"
        ),
        complexity_of=lambda p: float(p["max_lag"]),
        # A one-dimensional grid; never sample more points than it contains.
        num_samples=min(num_samples, len(lags)),
    )


def arx_spec(mcfg: dict[str, Any], num_samples: int) -> SearchSpec:
    """M3 search space: autoregressive order, and whether to include the calendar.

    Two dimensions, one of them binary, hence the `2 * len(orders)` cap on the
    sample count — the space is finite and small.
    """
    from ray import tune

    orders = [int(v) for v in mcfg["m3_orders"]]
    return SearchSpec(
        model="M3_arx",
        family="timeseries",
        space={"p": tune.choice(orders), "use_exog": tune.choice([True, False])},
        factory=lambda p, _frame: ArxLogVolume(
            p=int(p["p"]), exog=DEFAULT_EXOG if p["use_exog"] else None
        ),
        complexity_of=lambda p: float(p["p"]) + (1.0 if p["use_exog"] else 0.0),
        num_samples=min(num_samples, 2 * len(orders)),
    )


def boosting_spec(
    mcfg: dict[str, Any],
    columns: Sequence[str],
    trees: dict[tuple[str, str], int],
    seed: int,
    num_samples: int,
    n_jobs: int,
) -> SearchSpec:
    """M4 search space.

    ``n_estimators`` is not sampled: it is read from the early-stopping probe
    for the sampled (objective, anchor) pair, which is how script 03 fixes the
    tree budget before searching the remaining hyperparameters.
    """
    from ray import tune

    columns = list(columns)

    def factory(p: dict[str, Any], _frame: pd.DataFrame) -> BoostedLogVolume:
        """Build one M4 candidate from a sampled configuration."""
        objective = str(p["objective"])
        anchor = str(p["anchor"])
        # The three switches are constructor arguments, not XGBoost
        # hyperparameters, so they are filtered out of what is passed through.
        params = {
            k: v
            for k, v in p.items()
            if k not in ("objective", "anchor", "recency_halflife", "n_estimators")
        }
        params["n_estimators"] = int(p.get("n_estimators") or trees[(objective, anchor)])
        return BoostedLogVolume(
            columns,
            params=params,
            # One seed per trial: the search compares hundreds of candidates,
            # and a five-seed ensemble each time would cost five times as much
            # for a comparison the one-SE rule already treats as noisy.
            seeds=(seed,),
            objective=objective,
            anchor=_anchor(anchor),
            recency_halflife=_halflife(p["recency_halflife"]),
            n_jobs=n_jobs,
        )

    space = {
        "objective": tune.choice([str(o) for o in mcfg["objectives"]]),
        "anchor": tune.choice([str(a) for a in mcfg["anchors"]]),
        "recency_halflife": tune.choice([int(h) for h in mcfg["recency_halflives"]]),
        "max_depth": tune.randint(2, 7),
        "min_child_weight": tune.choice([1, 5, 10, 20, 50]),
        "subsample": tune.quniform(0.6, 1.0, 0.01),
        "colsample_bytree": tune.quniform(0.5, 1.0, 0.01),
        "reg_lambda": tune.loguniform(0.1, 10.0),
        "reg_alpha": tune.choice([0.0, 0.1, 1.0]),
        "gamma": tune.choice([0.0, 0.1, 0.5]),
        "learning_rate": tune.choice([0.02, 0.05, 0.1]),
    }
    def finalize(p: dict[str, Any]) -> dict[str, Any]:
        """Add the tree budget back into the winning configuration."""
        # The trial never sampled n_estimators, so record the probe's budget for
        # the chosen (objective, anchor) pair; script 04 refits from this alone.
        return {**p, "n_estimators": int(trees[(str(p["objective"]), str(p["anchor"]))])}

    return SearchSpec(
        model="M4_xgboost",
        family="boosting",
        space=space,
        factory=factory,
        # Depth drives capacity; the switches carry their own penalty on top.
        complexity_of=lambda p: float(p["max_depth"]) + switch_complexity(p),
        num_samples=num_samples,
        finalize=finalize,
    )


def early_stopping_probe(
    columns: Sequence[str],
    folds: Folds,
    mcfg: dict[str, Any],
    seed: int,
    n_jobs: int,
) -> tuple[dict[tuple[str, str], int], pd.DataFrame]:
    """Median early-stopping tree count for every (objective, anchor) pair."""
    trees: dict[tuple[str, str], int] = {}
    rows: list[dict[str, Any]] = []
    for objective in mcfg["objectives"]:
        for anchor in mcfg["anchors"]:
            probe = BoostedLogVolume(
                list(columns), seeds=(seed,), objective=str(objective),
                anchor=_anchor(anchor), n_jobs=n_jobs,
            )
            best = [probe.best_iteration(fit, val) for _, fit, val in folds]
            # Median rather than mean, so one fold that stopped very late does
            # not set the budget; the 10% margin leaves the search a little room
            # above it, since regularisation is being tuned at the same time.
            trees[(str(objective), str(anchor))] = int(np.median(best) * 1.1)
            rows.append({
                "objective": objective, "anchor": anchor,
                "median_best_iteration": float(np.median(best)),
                "n_estimators": trees[(str(objective), str(anchor))],
                "per_fold": ";".join(str(b) for b in best),
            })
            log.info("early stopping (%s, anchor=%s): %d trees, folds %s",
                     objective, anchor, trees[(str(objective), str(anchor))], best)
    return trees, pd.DataFrame(rows)


# --------------------------------------------------------------------------
# trainable
# --------------------------------------------------------------------------


def run_folds(
    config: dict[str, Any], factory: Factory, folds: Folds
) -> None:
    """Score one configuration fold by fold, reporting after each one.

    Reporting the running mean is what lets ASHA terminate a configuration
    early. Folds are chronological, so an early fold is a fair, if noisy,
    first look at a candidate.
    """
    config = clean_config(config)
    fold_r2: list[float] = []
    fold_skill: list[float] = []
    for index, (year, fit_frame, val_frame) in enumerate(folds, start=1):
        model = factory(config, fit_frame)
        model.fit(fit_frame)
        predicted = model.predict(val_frame)
        actual = val_frame["v_next"].to_numpy(dtype=float)
        reference = val_frame["v_today"].to_numpy(dtype=float)
        fold_r2.append(r2(actual, predicted))
        fold_skill.append(skill_score(actual, predicted, reference))
        # Scalars only: MLflow coerces anything else into a nonsense metric,
        # so a label like `2011H1` is carried by position (FOLD_ATTR) and
        # resolved back to its name in `_trial_frames` instead of reported here.
        # The per-fold history is recovered from Ray's own result history.
        report_metrics({
            FOLD_ATTR: index,
            "validation_year": float(year) if _is_numeric(year) else float(index),
            METRIC: float(np.mean(fold_r2)),
            "mean_skill": float(np.mean(fold_skill)),
            "fold_r2": fold_r2[-1],
            "fold_skill": fold_skill[-1],
            "completed": float(index == len(folds)),
        })


# --------------------------------------------------------------------------
# tuning driver
# --------------------------------------------------------------------------


def _search_algorithm(name: str, seed: int) -> Any:
    """Build the sampler.

    Neither the sampler nor the scheduler is given `metric`/`mode`: Ray refuses
    the run if they are set in two places, so `TuneConfig` owns them.
    """
    if name == "random":
        from ray.tune.search.basic_variant import BasicVariantGenerator

        return BasicVariantGenerator(random_state=seed)
    if name == "optuna":
        from ray.tune.search.optuna import OptunaSearch

        return OptunaSearch(seed=seed)
    raise ValueError(f"unknown search algorithm {name!r} (use 'optuna' or 'random')")


def _scheduler(tcfg: dict[str, Any], n_folds: int) -> Any:
    """ASHA, or a plain FIFO queue when early stopping is switched off.

    ASHA halves the field at each rung, so a weak candidate is dropped after a
    couple of folds. `grace_period` is the floor on that: with chronological
    folds the first year or two is a noisy read, and a configuration that suits
    later regimes should not be killed on it.
    """
    from ray.tune.schedulers import ASHAScheduler, FIFOScheduler

    # FIFO scores every trial on every fold — slower, but the only way to get a
    # complete, comparable grid when that is what is wanted.
    if not tcfg.get("asha", True):
        return FIFOScheduler()
    return ASHAScheduler(
        time_attr=FOLD_ATTR,
        max_t=n_folds,
        grace_period=int(tcfg.get("grace_period", 2)),
        reduction_factor=int(tcfg.get("reduction_factor", 2)),
    )


def _mlflow_callbacks(tcfg: dict[str, Any], experiment: str) -> list[Any]:
    """MLflow logging for the run, or nothing when no tracking URI is set.

    Logging is optional by design: the search has to work on a machine with no
    tracking server, and an unreachable URI should not cost a tuning run.
    """
    uri = tcfg.get("mlflow_tracking_uri")
    if not uri:
        return []
    try:
        from ray.air.integrations.mlflow import MLflowLoggerCallback
    except ImportError:  # older Ray layout
        from ray.tune.integration.mlflow import MLflowLoggerCallback

    return [
        MLflowLoggerCallback(
            tracking_uri=str(uri),
            experiment_name=experiment,
            save_artifact=bool(tcfg.get("mlflow_save_artifact", True)),
            tags={"project": "volume_forecast", "stage": "ray_tune"},
        )
    ]


def _trial_frames(
    spec: SearchSpec, results: Any, n_folds: int, labels: Sequence[Any] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, list[CandidateResult]]:
    """Turn a Ray ResultGrid into the per-fold / per-config tables of script 03.

    Only trials that finished every fold are eligible for selection: a config
    ASHA pruned at fold two has no comparable mean.
    """
    fold_rows: list[dict[str, Any]] = []
    config_rows: list[dict[str, Any]] = []
    candidates: list[CandidateResult] = []

    for result in results:
        config = clean_config(result.config or {})
        label = label_of(config)
        history = result.metrics_dataframe
        if history is not None and "fold_r2" in history:
            scores = [float(v) for v in history["fold_r2"]]
            skills = [float(v) for v in history["fold_skill"]]
            # By position when the caller supplied the labels, which is the
            # only way a `2011H1` survives the round-trip through a metric.
            if labels is not None:
                years = [labels[i] for i in range(min(len(scores), len(labels)))]
            else:
                years = [int(y) for y in history["validation_year"]]
        else:  # a trial that errored before its first report
            scores, skills, years = [], [], []
        # The completeness test, and the reason `zip(..., strict=False)` below
        # is right: a pruned trial legitimately has fewer scores than folds.
        complete = len(scores) == n_folds

        candidate = CandidateResult(
            params=config, fold_r2=scores, fold_skill=skills,
            complexity=float(spec.complexity_of(config)),
        )
        if complete:
            candidates.append(candidate)

        for year, fold_r2, fold_skill in zip(years, scores, skills, strict=False):
            fold_rows.append({
                "model": spec.model, "family": spec.family, "stage": spec.stage,
                "config": label, "validation_year": year, "r2": fold_r2,
                "skill": fold_skill, "trial_id": result.path.rsplit("/", 1)[-1],
                **config,
            })
        config_rows.append({
            "model": spec.model, "family": spec.family, "stage": spec.stage,
            "config": label, "complexity": candidate.complexity,
            "mean_r2": candidate.mean_r2 if scores else float("nan"),
            "sd_r2": candidate.sd_r2, "se_r2": candidate.se_r2,
            "mean_skill": candidate.mean_skill if skills else float("nan"),
            "n_folds": len(scores), "pruned": not complete,
            "trial_id": result.path.rsplit("/", 1)[-1],
            **config,
        })
    return pd.DataFrame(fold_rows), pd.DataFrame(config_rows), candidates


def tune_model(
    spec: SearchSpec,
    folds: Folds,
    tcfg: dict[str, Any],
    seed: int,
    storage_path: str,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run one Ray Tune search and apply the one-standard-error rule to it."""
    from ray import tune

    n_folds = len(folds)
    trainable = tune.with_parameters(
        lambda config, factory=spec.factory, folds=folds: run_folds(config, factory, folds),
        folds=list(folds),
    )
    # More than one CPU per trial only helps because XGBoost itself threads;
    # Ray uses this to decide how many trials can run side by side.
    resources = {"cpu": float(tcfg.get("cpus_per_trial", 1))}
    experiment = f"{tcfg.get('mlflow_experiment', 'volume_forecast')}"

    tuner = tune.Tuner(
        tune.with_resources(trainable, resources),
        param_space=spec.space,
        tune_config=tune.TuneConfig(
            metric=METRIC,
            mode=MODE,
            num_samples=spec.num_samples,
            search_alg=_search_algorithm(str(tcfg.get("search_alg", "optuna")), seed),
            scheduler=_scheduler(tcfg, n_folds),
            # 0 in the config means "let Ray size it from the cluster", which
            # the API spells as None.
            max_concurrent_trials=int(tcfg.get("max_concurrent_trials", 0)) or None,
        ),
        run_config=tune.RunConfig(
            name=f"{spec.model}-{spec.stage}",
            storage_path=storage_path,
            callbacks=_mlflow_callbacks(tcfg, experiment),
            verbose=int(tcfg.get("verbose", 1)),
        ),
    )
    results = tuner.fit()

    fold_frame, config_frame, candidates = _trial_frames(
        spec, results, n_folds, labels=[fold[0] for fold in folds]
    )
    if not candidates:
        raise RuntimeError(
            f"{spec.model}: no trial completed all {n_folds} folds; "
            "lower asha.reduction_factor or raise grace_period"
        )

    selected = select_one_se(candidates)
    selected_label = label_of(selected.params)
    for frame in (fold_frame, config_frame):
        if not frame.empty:
            frame["selected"] = frame["config"] == selected_label

    log.info(
        "%s: selected %s (mean R2 %.4f; %d/%d trials completed all folds)",
        spec.model, selected_label, selected.mean_r2, len(candidates), len(config_frame),
    )
    params = spec.finalize(selected.params) if spec.finalize else selected.params
    return params, fold_frame, config_frame


def json_safe(params: dict[str, Any]) -> dict[str, Any]:
    """Selected parameters, ready for json.dumps and for the model constructors."""
    return clean_config(params)
