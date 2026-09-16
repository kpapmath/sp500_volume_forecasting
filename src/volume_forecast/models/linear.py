from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from volume_forecast.features import TARGET
from volume_forecast.models.base import LogTargetForecaster


class OlsLogModel(LogTargetForecaster):
    family = "linear"

    def __init__(
        self,
        columns: Sequence[str],
        *,
        name: str = "M2_ols_lags",
        correction: str = "smearing",
    ) -> None:
        super().__init__(correction=correction)
        self.name = name
        self.columns = list(columns)
        self.pipeline: Pipeline | None = None

    def _fit_log(self, train: pd.DataFrame) -> None:
        self.pipeline = Pipeline(
            [("scale", StandardScaler()), ("model", LinearRegression())]
        )
        y = train[TARGET].to_numpy(dtype=float)
        self.pipeline.fit(train[self.columns].to_numpy(dtype=float), y)

    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return self.pipeline.predict(frame[self.columns].to_numpy(dtype=float))

    def coefficients(self) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError(f"{self.name} is not fitted")
        coef = pd.Series(self.pipeline.named_steps["model"].coef_, index=self.columns)
        return coef.reindex(coef.abs().sort_values(ascending=False).index)

    def params(self) -> dict[str, Any]:
        return {"n_features": len(self.columns)}


def lag_columns(frame: pd.DataFrame, max_lag: int = 5) -> list[str]:
    cols = ["log_v"] + [f"log_v_lag{i}" for i in range(1, max_lag + 1)]
    return [c for c in cols if c in frame.columns]
