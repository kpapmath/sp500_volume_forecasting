from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CorrectionKind = str


@dataclass(frozen=True)
class LogInverter:
    factor: float
    kind: CorrectionKind

    @classmethod
    def fit(cls, residuals: np.ndarray, kind: CorrectionKind = "smearing") -> LogInverter:
        resid = np.asarray(residuals, dtype=float)
        resid = resid[np.isfinite(resid)]
        if kind == "naive" or resid.size == 0:
            return cls(factor=1.0, kind="naive")
        if kind == "smearing":
            return cls(factor=float(np.mean(np.exp(resid))), kind="smearing")
        if kind == "lognormal":
            return cls(factor=float(np.exp(0.5 * np.var(resid, ddof=1))), kind="lognormal")
        raise ValueError(f"unknown correction kind: {kind!r}")

    def __call__(self, log_pred: np.ndarray) -> np.ndarray:
        return np.exp(np.asarray(log_pred, dtype=float)) * self.factor


def to_log(volume: np.ndarray) -> np.ndarray:
    return np.log(np.asarray(volume, dtype=float))
