"""M2: ordinary least squares on log-volume lags.

The first model that is actually estimated from data, and the first that has to
handle the log/raw round trip. Its job in the ladder is to answer one question —
how much of the gap between persistence and a boosted tree is just a linear
combination of recent volume? — so it is kept to lags alone.
"""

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
    """OLS on an arbitrary column subset, fitted on log volume.

    Generic in `columns` rather than hard-wired to the lags, so the same class
    can serve a wider specification without a second implementation.
    """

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
        # Rebuilt per fit so a refit on a new fold cannot inherit the previous
        # fold's scaler statistics.
        self.pipeline = Pipeline(
            [("scale", StandardScaler()), ("model", LinearRegression())]
        )
        y = train[TARGET].to_numpy(dtype=float)
        self.pipeline.fit(train[self.columns].to_numpy(dtype=float), y)

    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(f"{self.name} is not fitted")
        # Indexing by name means a frame whose columns are ordered differently
        # still lines up with the fitted design.
        return self.pipeline.predict(frame[self.columns].to_numpy(dtype=float))

    def coefficients(self) -> pd.Series:
        """Fitted coefficients, largest absolute value first.

        These are on the standardised scale — the lags are collinear and share
        one unit, so their relative size is the readable part.
        """
        if self.pipeline is None:
            raise RuntimeError(f"{self.name} is not fitted")
        coef = pd.Series(self.pipeline.named_steps["model"].coef_, index=self.columns)
        # Reindexing by the sorted absolute values keeps the signs intact, which
        # sorting on the values themselves would scramble.
        return coef.reindex(coef.abs().sort_values(ascending=False).index)

    def params(self) -> dict[str, Any]:
        return {"n_features": len(self.columns)}


def lag_columns(frame: pd.DataFrame, max_lag: int = 5) -> list[str]:
    """Today's log volume plus the first `max_lag` lags, as present in `frame`.

    `max_lag` is what stage 3 cross-validates for M2, and the intersection lets
    a request for more lags than the feature matrix carries degrade quietly.
    """
    cols = ["log_v"] + [f"log_v_lag{i}" for i in range(1, max_lag + 1)]
    return [c for c in cols if c in frame.columns]
