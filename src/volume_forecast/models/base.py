from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.features import TARGET
from volume_forecast.transforms import LogInverter


class Forecaster(ABC):
    name: str = "forecaster"
    family: str = "other"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> Forecaster:
        ...

    @abstractmethod
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        ...

    def params(self) -> dict[str, Any]:
        return {}


class LogTargetForecaster(Forecaster):
    def __init__(self, *, correction: str = "smearing") -> None:
        self.correction = correction
        self.inverter: LogInverter | None = None

    @abstractmethod
    def _fit_log(self, train: pd.DataFrame) -> None:
        ...

    @abstractmethod
    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        ...

    def fit(self, train: pd.DataFrame) -> LogTargetForecaster:
        self._fit_log(train)
        residuals = train[TARGET].to_numpy(dtype=float) - self._predict_log(train)
        self.inverter = LogInverter.fit(residuals, kind=self.correction)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.inverter is None:
            raise RuntimeError(f"{self.name} must be fitted before predicting")
        return self.inverter(self._predict_log(frame))
