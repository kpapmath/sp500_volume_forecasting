"""Accuracy metrics and the significance test used to compare models.

Two deliberate choices run through this module. First, everything is scored on
the *raw* share count, because that is the quantity the assignment asks for and
because a model can look excellent in logs while missing the high-volume days
that matter. Second, a headline metric is never enough on its own: R-squared
and skill say how much better a model is, Diebold-Mariano says whether that gap
survives the fact that daily forecast errors are serially correlated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def r2(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Out-of-sample R-squared against the mean of the *evaluated* window."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = float(np.sum((actual - predicted) ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error, in shares."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error, in shares — far less spike-driven than RMSE."""
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute percentage error. Safe here: volume is strictly positive."""
    actual = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs((actual - np.asarray(predicted)) / actual)) * 100.0)


def skill_score(actual: np.ndarray, predicted: np.ndarray, reference: np.ndarray) -> float:
    """Fraction of the reference model's squared error removed.

    The reference is always M0 persistence, which is the number worth beating:
    an R-squared near 0.8 sounds strong until you learn yesterday's volume
    already gets most of the way there.
    """
    mse_model = float(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2))
    mse_ref = float(np.mean((np.asarray(actual) - np.asarray(reference)) ** 2))
    return 1.0 - mse_model / mse_ref


def metric_table(
    actual: np.ndarray, predicted: np.ndarray, reference: np.ndarray | None = None
) -> dict[str, float]:
    """The full metric row for one model, as written to `test_metrics.csv`."""
    out = {
        "r2": r2(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mae": mae(actual, predicted),
        "mape": mape(actual, predicted),
        # Reported alongside the raw-scale figure because the two disagree by
        # construction: raw R-squared is dominated by the busiest sessions,
        # log R-squared weights a quiet day and a spike day equally. The clip
        # guards the log against a model that predicted a non-positive volume.
        "r2_log": r2(np.log(actual), np.log(np.clip(predicted, 1.0, None))),
    }
    if reference is not None:
        out["skill_vs_persistence"] = skill_score(actual, predicted, reference)
    return out


def diebold_mariano(
    actual: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, *, lag: int = 1
) -> tuple[float, float]:
    """Test equal squared-error accuracy of two forecasts; returns (stat, p).

    A positive statistic means ``pred_b`` has the lower loss. The variance uses
    a Newey-West (Bartlett) estimator because the daily loss differential is
    itself autocorrelated — treating the days as independent would shrink the
    standard error and manufacture significance.
    """
    actual = np.asarray(actual, dtype=float)
    loss_a = (actual - np.asarray(pred_a)) ** 2
    loss_b = (actual - np.asarray(pred_b)) ** 2
    diff = loss_a - loss_b
    # Two effectively identical forecasts give a degenerate differential; the
    # test is undefined there, so return nan rather than a spurious verdict.
    scale = float(max(loss_a.mean(), loss_b.mean()))
    if scale > 0 and float(np.abs(diff).max()) <= 1e-9 * scale:
        return float("nan"), float("nan")
    n = diff.size
    mean = diff.mean()
    centred = diff - mean
    var = float(np.dot(centred, centred) / n)
    for k in range(1, lag + 1):
        cov = float(np.dot(centred[k:], centred[:-k]) / n)
        # Bartlett weights taper the autocovariances so the long-run variance
        # cannot come out negative for a well-behaved series.
        var += 2.0 * (1.0 - k / (lag + 1)) * cov
    # It still can in small samples with strong negative autocovariance, and a
    # negative variance has no square root — report nan instead of crashing.
    if var <= 0:
        return float("nan"), float("nan")
    stat = mean / np.sqrt(var / n)
    pvalue = 2.0 * (1.0 - stats.norm.cdf(abs(stat)))
    return float(stat), float(pvalue)


def by_period(
    actual: pd.Series, predicted: pd.Series, reference: pd.Series, freq: str = "YE"
) -> pd.DataFrame:
    """Recompute R-squared and skill within each period of the test window.

    A single headline number can hide a model that is excellent in a calm year
    and useless in a volatile one, which is exactly the failure mode that
    matters here — so the test period is also reported year by year.
    """
    frame = pd.DataFrame(
        {"actual": actual.to_numpy(), "predicted": predicted.to_numpy(),
         "reference": reference.to_numpy()},
        index=pd.DatetimeIndex(actual.index),
    )
    rows = []
    for period, part in frame.groupby(pd.Grouper(freq=freq)):
        # A stub period — a few sessions at the edge of the window — gives an
        # R-squared driven entirely by its own tiny variance. Drop it.
        if len(part) < 5:
            continue
        label = pd.Timestamp(period)
        rows.append({
            # Yearly buckets are labelled by the integer year so the CSV reads
            # as 2017 rather than 2017-12-31.
            "period": label.year if freq.startswith("Y") else label,
            "n": len(part),
            "r2": r2(part["actual"], part["predicted"]),
            "skill_vs_persistence": skill_score(
                part["actual"], part["predicted"], part["reference"]
            ),
        })
    return pd.DataFrame(rows)
