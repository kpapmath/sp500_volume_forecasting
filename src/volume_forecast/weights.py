from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def recency_weights(dates: pd.Series, halflife_years: float | None) -> np.ndarray:
    n = len(dates)
    if halflife_years is None or n == 0:
        return np.ones(n)
    stamps = pd.to_datetime(pd.Series(dates).to_numpy())
    age_years = (stamps.max() - stamps).days / 365.25
    weights = np.power(0.5, age_years.to_numpy() / float(halflife_years))
    return weights / weights.mean()
