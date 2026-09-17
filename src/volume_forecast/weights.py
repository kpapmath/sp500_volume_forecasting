"""Exponential recency weights for the training rows.

Volume regimes drift — the 2008 crisis sessions look nothing like 2016 — so the
fitted models can be told to lean on recent history. A half-life in *years* is
the natural dial here because the sample spans nearly two decades.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def recency_weights(dates: pd.Series, halflife_years: float | None) -> np.ndarray:
    """Sample weights that halve every ``halflife_years``, mean-normalised to 1.

    ``None`` (or an empty frame) means "weight every row equally", which is how
    the no-decay arm of the hyperparameter grid is expressed.
    """
    n = len(dates)
    if halflife_years is None or n == 0:
        return np.ones(n)
    # Age is measured from the newest row in the *given* slice, not from today,
    # so a cross-validation fold weights its own end, not the end of the sample.
    stamps = pd.to_datetime(pd.Series(dates).to_numpy())
    age_years = (stamps.max() - stamps).days / 365.25
    weights = np.power(0.5, age_years.to_numpy() / float(halflife_years))
    # Normalising to mean 1 keeps the effective sample size — and therefore any
    # regularisation strength expressed in those units — comparable across
    # half-lives, so only the *shape* of the decay is being tuned.
    return weights / weights.mean()
