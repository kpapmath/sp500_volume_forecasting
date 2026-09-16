from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from volume_forecast import weights as w
from volume_forecast.features import TARGET, TARGET_DATE
from volume_forecast.models.base import LogTargetForecaster

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
}

OBJECTIVES = ("squarederror", "raw_squarederror", "tweedie")
DEFAULT_ANCHOR = "log_v_ewm20"


def raw_squared_error(
    y_true: np.ndarray, margin: np.ndarray, sample_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    mu = np.exp(np.clip(margin, -20.0, 20.0))
    grad = 2.0 * (mu - y_true) * mu
    hess = 2.0 * mu * mu + 1e-6
    if sample_weight is not None:
        grad = grad * sample_weight
        hess = hess * sample_weight
    return grad, hess


def raw_rmse(y_true: np.ndarray, margin: np.ndarray) -> float:
    mu = np.exp(np.clip(margin, -20.0, 20.0))
    return float(np.sqrt(np.mean((y_true - mu) ** 2)))


class BoostedLogVolume(LogTargetForecaster):
    name = "M4_xgboost"
    family = "boosting"

    def __init__(
        self,
        columns: Sequence[str],
        *,
        params: dict[str, Any] | None = None,
        seeds: Sequence[int] = (0, 1, 2, 3, 4),
        objective: str = "squarederror",
        anchor: str | None = None,
        recency_halflife: float | None = None,
        correction: str = "smearing",
        n_jobs: int = 4,
    ) -> None:
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        super().__init__(correction=correction if objective == "squarederror" else "naive")
        self.columns = list(columns)
        self.hyperparams = {**DEFAULT_PARAMS, **(params or {})}
        self.seeds = list(seeds)
        self.objective = objective
        self.anchor = anchor
        self.recency_halflife = recency_halflife
        self.n_jobs = n_jobs
        self.models: list[XGBRegressor] = []
        self._scale: float | None = None

    def _offset(self, frame: pd.DataFrame) -> np.ndarray:
        if self.anchor is None:
            return np.zeros(len(frame))
        return frame[self.anchor].to_numpy(dtype=float)

    def _fit_target(self, frame: pd.DataFrame) -> np.ndarray:
        log_dev = frame[TARGET].to_numpy(dtype=float) - self._offset(frame)
        if self.objective == "squarederror":
            return log_dev
        raw = np.exp(log_dev)
        if self._scale is None:
            self._scale = float(raw.mean())
        return raw / self._scale

    def _to_log(self, raw_output: np.ndarray) -> np.ndarray:
        if self.objective == "squarederror":
            return raw_output
        if self.objective == "raw_squarederror":
            return raw_output + np.log(self._scale)
        return np.log(np.clip(raw_output, 1e-12, None)) + np.log(self._scale)

    def _sample_weight(self, train: pd.DataFrame) -> np.ndarray | None:
        if self.recency_halflife is None:
            return None
        return w.recency_weights(train[TARGET_DATE], self.recency_halflife)

    def _objective_kwargs(self, y: np.ndarray) -> dict[str, Any]:
        if self.objective == "squarederror":
            return {"objective": "reg:squarederror"}
        if self.objective == "tweedie":
            return {"objective": "reg:tweedie", "tweedie_variance_power": 1.5}
        return {"objective": raw_squared_error, "base_score": float(np.log(y.mean()))}

    def _make_model(self, seed: int, y: np.ndarray, **extra: Any) -> XGBRegressor:
        kwargs: dict[str, Any] = {
            **self.hyperparams,
            **self._objective_kwargs(y),
            "random_state": seed,
            "n_jobs": self.n_jobs,
            "verbosity": 0,
            **extra,
        }
        return XGBRegressor(**kwargs)

    def _fit_log(self, train: pd.DataFrame) -> None:
        x = train[self.columns].to_numpy(dtype=float)
        self._scale = None
        y = self._fit_target(train)
        weight = self._sample_weight(train)
        self.models = []
        for seed in self.seeds:
            model = self._make_model(seed, y)
            model.fit(x, y, sample_weight=weight)
            self.models.append(model)

    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise RuntimeError(f"{self.name} is not fitted")
        x = frame[self.columns].to_numpy(dtype=float)
        deviation = np.mean([self._to_log(m.predict(x)) for m in self.models], axis=0)
        return deviation + self._offset(frame)

    def predict_spread(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.columns].to_numpy(dtype=float)
        return np.std([self._to_log(m.predict(x)) for m in self.models], axis=0)

    def best_iteration(
        self, train: pd.DataFrame, valid: pd.DataFrame, *, rounds: int = 100
    ) -> int:
        y = self._fit_target(train)
        metric = raw_rmse if self.objective == "raw_squarederror" else "rmse"
        model = self._make_model(
            self.seeds[0], y, n_estimators=3000, early_stopping_rounds=rounds,
            eval_metric=metric,
        )
        model.fit(
            train[self.columns].to_numpy(dtype=float), y,
            sample_weight=self._sample_weight(train),
            eval_set=[(valid[self.columns].to_numpy(dtype=float), self._fit_target(valid))],
            verbose=False,
        )
        return int(model.best_iteration) + 1

    def feature_importance(self, kind: str = "gain") -> pd.DataFrame:
        if not self.models:
            raise RuntimeError(f"{self.name} is not fitted")
        scores = np.zeros(len(self.columns))
        for model in self.models:
            booster = model.get_booster()
            booster.feature_names = list(self.columns)
            mapping = booster.get_score(importance_type=kind)
            scores += np.array([mapping.get(c, 0.0) for c in self.columns])
        scores /= len(self.models)
        frame = pd.DataFrame({"feature": self.columns, kind: scores})
        total = scores.sum()
        frame["share"] = scores / total if total else 0.0
        return frame.sort_values(kind, ascending=False).reset_index(drop=True)

    def params(self) -> dict[str, Any]:
        return {
            **self.hyperparams, "n_seeds": len(self.seeds), "objective": self.objective,
            "anchor": self.anchor or "none", "recency_halflife": self.recency_halflife or 0,
        }


def boosting_from_selected(
    columns: Sequence[str], selected: dict[str, Any] | None, seeds: Sequence[int],
    n_jobs: int = 4,
) -> BoostedLogVolume:
    chosen = dict(selected or {})
    objective = str(chosen.pop("objective", "squarederror"))
    anchor = chosen.pop("anchor", "none")
    halflife = chosen.pop("recency_halflife", 0) or None
    return BoostedLogVolume(
        columns, params=chosen, seeds=seeds, objective=objective,
        anchor=None if anchor in ("none", None) else str(anchor),
        recency_halflife=float(halflife) if halflife else None, n_jobs=n_jobs,
    )
