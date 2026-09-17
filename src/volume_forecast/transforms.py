"""Moving between raw volume and log volume, and back again without bias.

Every model in the ladder is fitted on ``log(volume)`` — the series is strictly
positive, heavy-tailed and roughly log-normal, so the log scale is where the
residuals behave. But the assignment is scored on the raw share count, and
``exp(E[log y])`` is *not* ``E[y]``: naively exponentiating a log forecast gives
the conditional median and so systematically under-predicts. ``LogInverter``
carries the multiplicative correction that closes that gap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CorrectionKind = str


@dataclass(frozen=True)
class LogInverter:
    """A fitted back-transform: ``raw = exp(log_pred) * factor``.

    Frozen because the factor belongs to the training residuals it was fitted
    on; a model that is refitted gets a new inverter rather than a mutated one.
    """

    factor: float
    kind: CorrectionKind

    @classmethod
    def fit(cls, residuals: np.ndarray, kind: CorrectionKind = "smearing") -> LogInverter:
        """Estimate the retransformation factor from in-sample log residuals.

        ``smearing`` is Duan's non-parametric estimator, the default because it
        makes no distributional assumption; ``lognormal`` is the parametric
        ``exp(sigma^2 / 2)`` counterpart; ``naive`` disables the correction and
        exists so the grid can measure what the correction is worth.
        """
        resid = np.asarray(residuals, dtype=float)
        resid = resid[np.isfinite(resid)]
        # With nothing finite left to average there is no factor to estimate, so
        # fall back to the identity rather than propagating a nan into every
        # prediction the model will ever make.
        if kind == "naive" or resid.size == 0:
            return cls(factor=1.0, kind="naive")
        if kind == "smearing":
            return cls(factor=float(np.mean(np.exp(resid))), kind="smearing")
        if kind == "lognormal":
            return cls(factor=float(np.exp(0.5 * np.var(resid, ddof=1))), kind="lognormal")
        raise ValueError(f"unknown correction kind: {kind!r}")

    def __call__(self, log_pred: np.ndarray) -> np.ndarray:
        """Turn log-scale predictions back into raw traded volume."""
        return np.exp(np.asarray(log_pred, dtype=float)) * self.factor


def to_log(volume: np.ndarray) -> np.ndarray:
    """Target transform. Volume is strictly positive, so no offset is needed."""
    return np.log(np.asarray(volume, dtype=float))
