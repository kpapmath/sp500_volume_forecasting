"""M3: an AR(p)-X on log volume — autoregressive lags plus calendar dummies.

The step up from M2 is the X. M2 asks what recent volume implies about
tomorrow; M3 adds the things about tomorrow that are already on the calendar —
an expiry, a half day, an FOMC announcement, the weekday. It stays linear and
fully interpretable, so its coefficient table is the project's statement of how
large each scheduled effect is, with standard errors attached.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from volume_forecast.features import TARGET
from volume_forecast.models.base import LogTargetForecaster

# The exogenous block: event flags for tomorrow, a couple for today, and the
# weekday dummies. `next_dow_0` is deliberately absent — with a constant in the
# design, all five weekday dummies would be perfectly collinear, so Monday is
# the omitted reference category and the other four read as deviations from it.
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
    """AR(p) in log volume with the calendar block as exogenous regressors."""

    name = "M3_arx"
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
        # `exog=None` drops the block entirely, which is how the cross-validation
        # measures what the calendar is worth on top of the lags alone.
        self.exog = list(exog) if exog else []
        self.result: Any = None
        self._columns: list[str] = []

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        """Build the regressor matrix and remember its column order.

        `p` counts today's log volume as the first lag, so an AR(3) is `log_v`
        plus `log_v_lag1` and `log_v_lag2`. Recording `_columns` here is what
        lets `coefficient_table` label the fitted parameters.
        """
        lags = ["log_v"] + [f"log_v_lag{i}" for i in range(1, self.p)]
        # Both lists are intersected with the frame so a feature matrix built
        # without the VIX or FOMC block still yields a fittable design.
        self._columns = [c for c in lags if c in frame.columns] + [
            c for c in self.exog if c in frame.columns
        ]
        # has_constant="add" forces the intercept even when a slice happens to
        # contain an all-constant dummy, keeping the design width stable across
        # folds — otherwise the fitted coefficients would not line up.
        return sm.add_constant(frame[self._columns].to_numpy(dtype=float), has_constant="add")

    def _fit_log(self, train: pd.DataFrame) -> None:
        design = self._design(train)
        # HAC (Newey-West) standard errors over a trading week. The point
        # estimates are the plain OLS ones; what changes is their uncertainty,
        # and daily volume residuals are far too autocorrelated for the
        # textbook standard errors to be believable.
        self.result = sm.OLS(train[TARGET].to_numpy(dtype=float), design).fit(
            cov_type="HAC", cov_kwds={"maxlags": 5}
        )

    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        if self.result is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return np.asarray(self.result.predict(self._design(frame)), dtype=float)

    def coefficient_table(self) -> pd.DataFrame:
        """Coefficients with HAC standard errors — written as `m3_coefficients.csv`."""
        if self.result is None:
            raise RuntimeError(f"{self.name} is not fitted")
        # `add_constant` prepends the intercept, so the names must too.
        names = ["const", *self._columns]
        return pd.DataFrame({
            "term": names,
            "coefficient": np.asarray(self.result.params, dtype=float),
            "std_error": np.asarray(self.result.bse, dtype=float),
            "t_stat": np.asarray(self.result.tvalues, dtype=float),
            "p_value": np.asarray(self.result.pvalues, dtype=float),
        })

    def bic(self) -> float:
        """In-sample BIC, an order-selection cross-check on the validation folds."""
        return float(self.result.bic)

    def params(self) -> dict[str, Any]:
        return {"p": self.p, "use_exog": bool(self.exog), "n_exog": len(self.exog)}
