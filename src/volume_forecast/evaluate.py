from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def r2(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = float(np.sum((actual - predicted) ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs((actual - np.asarray(predicted)) / actual)) * 100.0)


def skill_score(actual: np.ndarray, predicted: np.ndarray, reference: np.ndarray) -> float:
    mse_model = float(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2))
    mse_ref = float(np.mean((np.asarray(actual) - np.asarray(reference)) ** 2))
    return 1.0 - mse_model / mse_ref


def metric_table(
    actual: np.ndarray, predicted: np.ndarray, reference: np.ndarray | None = None
) -> dict[str, float]:
    out = {
        "r2": r2(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mae": mae(actual, predicted),
        "mape": mape(actual, predicted),
        "r2_log": r2(np.log(actual), np.log(np.clip(predicted, 1.0, None))),
    }
    if reference is not None:
        out["skill_vs_persistence"] = skill_score(actual, predicted, reference)
    return out


def diebold_mariano(
    actual: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, *, lag: int = 1
) -> tuple[float, float]:
    actual = np.asarray(actual, dtype=float)
    loss_a = (actual - np.asarray(pred_a)) ** 2
    loss_b = (actual - np.asarray(pred_b)) ** 2
    diff = loss_a - loss_b
    scale = float(max(loss_a.mean(), loss_b.mean()))
    if scale > 0 and float(np.abs(diff).max()) <= 1e-9 * scale:
        return float("nan"), float("nan")
    n = diff.size
    mean = diff.mean()
    centred = diff - mean
    var = float(np.dot(centred, centred) / n)
    for k in range(1, lag + 1):
        cov = float(np.dot(centred[k:], centred[:-k]) / n)
        var += 2.0 * (1.0 - k / (lag + 1)) * cov
    if var <= 0:
        return float("nan"), float("nan")
    stat = mean / np.sqrt(var / n)
    pvalue = 2.0 * (1.0 - stats.norm.cdf(abs(stat)))
    return float(stat), float(pvalue)


def by_period(
    actual: pd.Series, predicted: pd.Series, reference: pd.Series, freq: str = "YE"
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"actual": actual.to_numpy(), "predicted": predicted.to_numpy(),
         "reference": reference.to_numpy()},
        index=pd.DatetimeIndex(actual.index),
    )
    rows = []
    for period, part in frame.groupby(pd.Grouper(freq=freq)):
        if len(part) < 5:
            continue
        label = pd.Timestamp(period)
        rows.append({
            "period": label.year if freq.startswith("Y") else label,
            "n": len(part),
            "r2": r2(part["actual"], part["predicted"]),
            "skill_vs_persistence": skill_score(
                part["actual"], part["predicted"], part["reference"]
            ),
        })
    return pd.DataFrame(rows)
