from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.evaluate import r2
from volume_forecast.models.base import Forecaster


class Persistence(Forecaster):
    name = "M0_persistence"
    family = "reference"

    def fit(self, train: pd.DataFrame) -> Persistence:
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["v_today"].to_numpy(dtype=float)


class SmootherBlend(Forecaster):
    name = "M1_smoother"
    family = "smoother"

    def __init__(self, halflife: int = 5, lam: float = 0.7) -> None:
        self.halflife = halflife
        self.lam = lam

    @staticmethod
    def _ewma(frame: pd.DataFrame, halflife: int) -> np.ndarray:
        column = f"log_v_ewm{halflife}"
        if column in frame.columns:
            return np.exp(frame[column].to_numpy(dtype=float))
        raise KeyError(f"feature {column} not available; add {halflife} to ewma_halflives")

    def fit(self, train: pd.DataFrame) -> SmootherBlend:
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        today = frame["v_today"].to_numpy(dtype=float)
        return self.lam * today + (1.0 - self.lam) * self._ewma(frame, self.halflife)

    def params(self) -> dict[str, Any]:
        return {"halflife": self.halflife, "lam": self.lam}


def best_blend(
    frames: list[tuple[pd.DataFrame, pd.DataFrame]],
    halflives: tuple[int, ...] = (5, 20),
    lambdas: tuple[float, ...] = tuple(np.round(np.arange(0.0, 1.01, 0.05), 2)),
) -> tuple[int, float]:
    best = (halflives[0], 1.0, -np.inf)
    for halflife in halflives:
        for lam in lambdas:
            model = SmootherBlend(halflife=halflife, lam=float(lam))
            scores = [
                r2(val["v_next"].to_numpy(dtype=float), model.predict(val))
                for _, val in frames
            ]
            mean_score = float(np.mean(scores))
            if mean_score > best[2]:
                best = (halflife, float(lam), mean_score)
    return best[0], best[1]
