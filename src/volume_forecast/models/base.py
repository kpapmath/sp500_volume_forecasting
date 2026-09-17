"""The contract every model in the ladder satisfies.

`Forecaster` is deliberately tiny — fit, predict, params — so that a one-line
persistence rule and a seed-ensembled XGBoost can be handed to the same
cross-validation loop and scored the same way.

`LogTargetForecaster` adds the half of the problem that is easy to get wrong.
Models are fitted on log volume but must *predict* raw volume, and the naive
back-transform is biased low. Putting the fit-residuals-then-invert sequence in
the base class means no subclass can forget it: a subclass implements the two
log-scale methods and inherits a correctly de-biased `predict`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.features import TARGET
from volume_forecast.transforms import LogInverter


class Forecaster(ABC):
    """Fit on a training frame, predict raw next-day volume for any frame."""

    name: str = "forecaster"
    # Used to group models in the result tables and figures.
    family: str = "other"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> Forecaster:
        """Fit in place and return self, so `Model(...).fit(train)` chains."""
        ...

    @abstractmethod
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Raw-scale volume forecasts, one per row of `frame`."""
        ...

    def params(self) -> dict[str, Any]:
        """The hyperparameters to record for this fit; empty for fixed models."""
        return {}


class LogTargetForecaster(Forecaster):
    """Base for models fitted on log volume and scored on the raw scale."""

    def __init__(self, *, correction: str = "smearing") -> None:
        self.correction = correction
        # None until fitted; `predict` uses it as the fitted/not-fitted flag.
        self.inverter: LogInverter | None = None

    @abstractmethod
    def _fit_log(self, train: pd.DataFrame) -> None:
        """Fit the model against `TARGET`, which is log volume on t+1."""
        ...

    @abstractmethod
    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        """Predictions on the log scale, before the back-transform."""
        ...

    def fit(self, train: pd.DataFrame) -> LogTargetForecaster:
        """Fit the log-scale model, then the retransformation from its residuals."""
        self._fit_log(train)
        # In-sample residuals, by construction: the smearing factor estimates
        # E[exp(error)], and only the training rows may be used to estimate it.
        residuals = train[TARGET].to_numpy(dtype=float) - self._predict_log(train)
        self.inverter = LogInverter.fit(residuals, kind=self.correction)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Log-scale prediction, exponentiated and bias-corrected."""
        if self.inverter is None:
            raise RuntimeError(f"{self.name} must be fitted before predicting")
        return self.inverter(self._predict_log(frame))
