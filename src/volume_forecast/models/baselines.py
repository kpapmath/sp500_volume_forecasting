"""The two reference models the rest of the ladder has to beat.

M0 is "tomorrow looks like today". It sounds trivial, but log volume has an
autocorrelation near 0.9 at lag 1, so it already explains most of the variance —
which is exactly why it is the reference for every skill score in the project.

M1 is the cheapest possible improvement on it: blend today's volume with an
exponentially-weighted average of recent volume. Neither model is fitted on the
training data in any meaningful sense; M1's two dials are picked on the
validation folds instead, by `best_blend`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.evaluate import r2
from volume_forecast.models.base import Forecaster


class Persistence(Forecaster):
    """M0: predict today's traded volume for tomorrow."""

    name = "M0_persistence"
    family = "reference"

    def fit(self, train: pd.DataFrame) -> Persistence:
        """Nothing to estimate — defined only to satisfy the interface."""
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        # Straight off the raw-scale column, so no log/exp round trip and no
        # retransformation bias to correct for.
        return frame["v_today"].to_numpy(dtype=float)


class SmootherBlend(Forecaster):
    """M1: `lam` of today's volume plus `1 - lam` of an EWMA of recent volume.

    The blend spans the two obvious naive forecasts — `lam = 1` is persistence,
    `lam = 0` is the smoother alone — so the fitted weight reports how much of
    tomorrow is yesterday's news versus the prevailing level.
    """

    name = "M1_smoother"
    family = "smoother"

    def __init__(self, halflife: int = 5, lam: float = 0.7) -> None:
        self.halflife = halflife
        self.lam = lam

    @staticmethod
    def _ewma(frame: pd.DataFrame, halflife: int) -> np.ndarray:
        """Read the pre-computed EWMA column and undo the log.

        Reusing the feature matrix rather than smoothing here guarantees the
        model sees exactly the causal, warm-up-trimmed series everything else
        does — recomputing on a validation slice would restart the filter.
        """
        column = f"log_v_ewm{halflife}"
        if column in frame.columns:
            return np.exp(frame[column].to_numpy(dtype=float))
        # A missing column means the config and the requested half-life have
        # drifted apart; say so rather than silently falling back.
        raise KeyError(f"feature {column} not available; add {halflife} to ewma_halflives")

    def fit(self, train: pd.DataFrame) -> SmootherBlend:
        """No-op: the two dials come from `best_blend`, not from this frame."""
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        # Blended on the raw scale, which keeps the weights interpretable as
        # shares of predicted volume and again avoids any log-bias correction.
        today = frame["v_today"].to_numpy(dtype=float)
        return self.lam * today + (1.0 - self.lam) * self._ewma(frame, self.halflife)

    def params(self) -> dict[str, Any]:
        return {"halflife": self.halflife, "lam": self.lam}


def best_blend(
    frames: list[tuple[pd.DataFrame, pd.DataFrame]],
    halflives: tuple[int, ...] = (5, 20),
    lambdas: tuple[float, ...] = tuple(np.round(np.arange(0.0, 1.01, 0.05), 2)),
) -> tuple[int, float]:
    """Pick `(halflife, lam)` by mean validation R-squared across the folds.

    An exhaustive sweep of a two-dimensional grid — 42 combinations, and the
    model costs nothing to evaluate, so there is no reason to be cleverer.
    """
    # Seeded with -inf so the first candidate always wins; the stored score is
    # only used for the comparison and is dropped on return.
    best = (halflives[0], 1.0, -np.inf)
    for halflife in halflives:
        for lam in lambdas:
            model = SmootherBlend(halflife=halflife, lam=float(lam))
            # The fit frames are ignored: there is nothing to estimate, so a
            # candidate is scored on the validation halves alone.
            scores = [
                r2(val["v_next"].to_numpy(dtype=float), model.predict(val))
                for _, val in frames
            ]
            mean_score = float(np.mean(scores))
            # Strict `>` so ties keep the earlier — and so shorter-half-life,
            # lower-lambda — candidate.
            if mean_score > best[2]:
                best = (halflife, float(lam), mean_score)
    return best[0], best[1]
