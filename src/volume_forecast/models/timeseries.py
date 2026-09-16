from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from volume_forecast.features import TARGET
from volume_forecast.models.base import LogTargetForecaster

DEFAULT_EXOG = (
    "next_is_half_day",
    "today_is_half_day",
    "next_is_triple_witching",
    "next_is_opex",
    "next_is_after_holiday",
    "next_is_month_end",
    "next_is_quarter_end",
    "next_is_russell_recon",
    "next_is_fomc",
    "next_is_msci_review",
    "next_is_holiday_week",
    "next_is_before_holiday",
    "next_dow_1",
    "next_dow_2",
    "next_dow_3",
    "next_dow_4",
)


class ArxLogVolume(LogTargetForecaster):
    name = "M4a_arx"
    family = "timeseries"

    def __init__(
        self,
        p: int = 5,
        *,
        exog: Sequence[str] | None = DEFAULT_EXOG,
        correction: str = "smearing",
    ) -> None:
        super().__init__(correction=correction)
        self.p = p
        self.exog = list(exog) if exog else []
        self.result: Any = None
        self._columns: list[str] = []

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        lags = ["log_v"] + [f"log_v_lag{i}" for i in range(1, self.p)]
        self._columns = [c for c in lags if c in frame.columns] + [
            c for c in self.exog if c in frame.columns
        ]
        return sm.add_constant(frame[self._columns].to_numpy(dtype=float), has_constant="add")

    def _fit_log(self, train: pd.DataFrame) -> None:
        design = self._design(train)
        self.result = sm.OLS(train[TARGET].to_numpy(dtype=float), design).fit(
            cov_type="HAC", cov_kwds={"maxlags": 5}
        )

    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        if self.result is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return np.asarray(self.result.predict(self._design(frame)), dtype=float)

    def coefficient_table(self) -> pd.DataFrame:
        if self.result is None:
            raise RuntimeError(f"{self.name} is not fitted")
        names = ["const", *self._columns]
        return pd.DataFrame({
            "term": names,
            "coefficient": np.asarray(self.result.params, dtype=float),
            "std_error": np.asarray(self.result.bse, dtype=float),
            "t_stat": np.asarray(self.result.tvalues, dtype=float),
            "p_value": np.asarray(self.result.pvalues, dtype=float),
        })

    def bic(self) -> float:
        return float(self.result.bic)

    def params(self) -> dict[str, Any]:
        return {"p": self.p, "use_exog": bool(self.exog), "n_exog": len(self.exog)}
