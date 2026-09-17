"""Feature-block ablation: what does a group of predictors actually buy?

The VIX block is the motivating case. Only M4 consumes it -- M0-M3 are built
from explicit column lists that contain no ``vix_`` column -- so an honest
ablation has to say that first, use M0-M3 as a control that must not move, and
then put the weight of the analysis on the boosted model.

Dropping a block changes nothing else about the matrix: ``build_features``
joins the VIX columns on and never feeds them back into another feature, so the
with- and without- variants share their rows, index and targets exactly. That
makes every comparison here properly paired.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from volume_forecast.evaluate import diebold_mariano, mae, r2, rmse, skill_score
from volume_forecast.models.boosting import boosting_from_selected

# Variant keys and the column prefix that defines the block. Named constants
# because they are also the suffixes of the prediction columns the tables key on.
WITH = "with_vix"
WITHOUT = "without_vix"
BLOCK_PREFIX = "vix_"


def block_columns(columns: Sequence[str], prefix: str = BLOCK_PREFIX) -> list[str]:
    """The columns belonging to the ablated block."""
    return [c for c in columns if c.startswith(prefix)]


def variant_columns(
    columns: Sequence[str], prefix: str = BLOCK_PREFIX
) -> dict[str, list[str]]:
    """Full column list and the same list with the block removed."""
    full = list(columns)
    return {WITH: full, WITHOUT: [c for c in full if not c.startswith(prefix)]}


def fit_predict(
    columns: Sequence[str], params: dict[str, Any], train: pd.DataFrame,
    frame: pd.DataFrame, *, seeds: Sequence[int], n_jobs: int = 4,
) -> np.ndarray:
    """Fit one boosted model and return its raw-scale forecasts for ``frame``."""
    # Rebuilt from the selected parameters each call so the two variants differ
    # in their column list and in nothing else.
    model = boosting_from_selected(list(columns), dict(params), seeds=seeds, n_jobs=n_jobs)
    model.fit(train)
    return model.predict(frame)


def seed_sweep(
    columns: Sequence[str], params: dict[str, Any], train: pd.DataFrame,
    test: pd.DataFrame, *, seeds: Sequence[int], n_jobs: int = 4,
) -> np.ndarray:
    """One single-seed model per seed; returns an (n_seeds, n_rows) forecast array."""
    # One seed per fit, deliberately unlike the shipped ensemble: the sweep is
    # measuring the seed-to-seed spread, which averaging would hide. Running the
    # same seeds for both variants is what makes the comparison paired.
    return np.vstack([
        fit_predict(columns, params, train, test, seeds=(seed,), n_jobs=n_jobs)
        for seed in seeds
    ])


def metrics(actual: np.ndarray, predicted: np.ndarray,
            reference: np.ndarray) -> dict[str, float]:
    """The ablation's metric row — `evaluate.metric_table` minus the log-scale
    and percentage figures, which add nothing to a with/without comparison."""
    return {
        "r2": r2(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mae": mae(actual, predicted),
        "skill_vs_persistence": skill_score(actual, predicted, reference),
    }


def paired_t(delta: np.ndarray) -> dict[str, float]:
    """Paired t-test of ``delta`` against zero, with a 95% interval.

    Used for the seed sweep and the per-fold comparison. Note what it does and
    does not test: it asks whether the with/without gap is reliable across the
    randomisation it is paired on, holding the data fixed. It is not a test of
    forecast accuracy on new data -- that is what the Diebold-Mariano test on
    the test period is for.
    """
    values = np.asarray(delta, dtype=float)
    # A fold that failed to score should shrink the sample, not turn the whole
    # test into nan.
    values = values[np.isfinite(values)]
    n = values.size
    if n < 2:
        return {"n": float(n), "mean": float(values.mean()) if n else float("nan"),
                "sd": float("nan"), "se": float("nan"), "t_stat": float("nan"),
                "p_value": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan")}
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    se = sd / np.sqrt(n)
    # A constant difference does not come out of floating point at exactly zero
    # variance, and dividing by a 1e-18 standard error would report a spurious
    # p of ~0. Treat a negligible spread as degenerate and say so.
    if not np.isfinite(se) or se <= 1e-12 * max(abs(mean), 1.0):
        return {"n": float(n), "mean": mean, "sd": sd, "se": float(se),
                "t_stat": float("nan"), "p_value": float("nan"),
                "ci_low": mean, "ci_high": mean}
    t_stat = mean / se
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    half = float(stats.t.ppf(0.975, df=n - 1) * se)
    return {
        "n": float(n), "mean": mean, "sd": sd, "se": float(se),
        "t_stat": float(t_stat), "p_value": p_value,
        "ci_low": mean - half, "ci_high": mean + half,
    }


def dm_comparison(
    actual: np.ndarray, without: np.ndarray, with_block: np.ndarray, *, lag: int = 1
) -> dict[str, float]:
    """Diebold-Mariano of the ablated model against the full one.

    ``pred_a`` is the model without the block, so a **positive** statistic means
    the ablated model carries the larger squared-error loss -- that is, the
    block helps.
    """
    stat, pvalue = diebold_mariano(actual, without, with_block, lag=lag)
    return {"dm_stat": stat, "dm_pvalue": pvalue}


def control_table(
    predictions: pd.DataFrame, models: Sequence[str]
) -> pd.DataFrame:
    """Confirm the models that never see the block are untouched by the ablation."""
    rows = []
    for name in models:
        a = predictions[f"{name}__{WITH}"].to_numpy(dtype=float)
        b = predictions[f"{name}__{WITHOUT}"].to_numpy(dtype=float)
        # These should be bit-identical. `max_abs_difference` is reported as
        # well as the equality flag so a near-miss is visible rather than just
        # failing the check — it would mean the two runs differ somewhere else.
        rows.append({
            "model": name,
            "uses_block": False,
            "max_abs_difference": float(np.abs(a - b).max()),
            "identical": bool(np.array_equal(a, b)),
        })
    return pd.DataFrame(rows)
