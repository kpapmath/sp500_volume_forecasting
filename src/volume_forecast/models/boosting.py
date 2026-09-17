"""M4: gradient-boosted trees on the full feature matrix.

Three design decisions separate this from a stock `XGBRegressor` call, and each
is a switch the cross-validation actually tunes:

*Anchor.* Instead of predicting log volume, the trees predict its deviation from
a slow EWMA that is passed through as an offset. Trees cannot extrapolate, so
asking them for a level means spending depth re-learning it and then failing
whenever the test period drifts outside the training range; asking for a
deviation makes the target roughly stationary.

*Objective.* The assignment is scored on raw share counts, but the model is
fitted in logs. `squarederror` accepts that mismatch and fixes it afterwards
with a smearing correction; `raw_squarederror` is a custom objective that puts
the squared error on the raw scale while still boosting a log margin; `tweedie`
targets the raw scale through a distribution shaped like volume. Which one wins
is an empirical question, so all three are on the grid.

*Seed ensemble.* Row and column subsampling make a single fit noticeably
seed-dependent — enough to swamp the differences being measured. Every fit is
therefore an average over several seeds, and `predict_spread` reports what that
disagreement was.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from xgboost import DMatrix, XGBRegressor

from volume_forecast import weights as w
from volume_forecast.features import TARGET, TARGET_DATE
from volume_forecast.models.base import LogTargetForecaster

# Starting point for the search in stage 3: shallow trees, a slow learning rate
# and a high `min_child_weight`, because with ~4,000 training rows and a strong
# autoregressive signal the real risk is memorising the noise around it.
DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
}

OBJECTIVES = ("squarederror", "raw_squarederror", "tweedie")
DEFAULT_ANCHOR = "log_v_ewm20"


def raw_squared_error(
    y_true: np.ndarray, margin: np.ndarray, sample_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Custom objective: squared error on the raw scale, boosted in logs.

    The margin is a log quantity, so `mu = exp(margin)` is the raw prediction
    and the loss is `(mu - y)^2`. Returns the gradient and Hessian with respect
    to the margin, which is what XGBoost optimises.
    """
    # exp overflows well before the boosting diverges, and a single inf poisons
    # the whole gradient array; clipping keeps a bad early round recoverable.
    mu = np.exp(np.clip(margin, -20.0, 20.0))
    # Chain rule through dmu/dmargin = mu.
    grad = 2.0 * (mu - y_true) * mu
    # The exact second derivative is 2*mu*(2*mu - y), which goes negative when
    # the model under-predicts badly — and a negative Hessian breaks XGBoost's
    # leaf-weight solve. This is the Gauss-Newton term, dropping the piece that
    # carries the sign; the epsilon keeps it non-zero for a leaf where mu ~ 0.
    hess = 2.0 * mu * mu + 1e-6
    if sample_weight is not None:
        # Applied here because a custom objective bypasses XGBoost's own
        # weighting of the gradient pair.
        grad = grad * sample_weight
        hess = hess * sample_weight
    return grad, hess


def raw_rmse(y_true: np.ndarray, margin: np.ndarray) -> float:
    """Evaluation metric matching `raw_squared_error`, for early stopping.

    Needed because XGBoost's built-in `rmse` would score the log margin against
    a raw target and stop on the wrong quantity.
    """
    mu = np.exp(np.clip(margin, -20.0, 20.0))
    return float(np.sqrt(np.mean((y_true - mu) ** 2)))


class BoostedLogVolume(LogTargetForecaster):
    """A seed-averaged XGBoost ensemble over the anchored log-volume target."""

    name = "M4_xgboost"
    family = "boosting"

    def __init__(
        self,
        columns: Sequence[str],
        *,
        params: dict[str, Any] | None = None,
        seeds: Sequence[int] = (0, 1, 2, 3, 4),
        objective: str = "squarederror",
        anchor: str | None = None,
        recency_halflife: float | None = None,
        correction: str = "smearing",
        n_jobs: int = 4,
    ) -> None:
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        # Only the log-scale objective needs the retransformation correction.
        # The other two are already fitted against the raw target, so applying
        # a smearing factor on top would inflate every forecast twice.
        super().__init__(correction=correction if objective == "squarederror" else "naive")
        self.columns = list(columns)
        self.hyperparams = {**DEFAULT_PARAMS, **(params or {})}
        self.seeds = list(seeds)
        self.objective = objective
        self.anchor = anchor
        self.recency_halflife = recency_halflife
        self.n_jobs = n_jobs
        self.models: list[XGBRegressor] = []
        self._scale: float | None = None

    def _offset(self, frame: pd.DataFrame) -> np.ndarray:
        """The anchor column, or zeros when no anchor is configured."""
        if self.anchor is None:
            return np.zeros(len(frame))
        return frame[self.anchor].to_numpy(dtype=float)

    def _fit_target(self, frame: pd.DataFrame) -> np.ndarray:
        """Turn the log target into whatever the configured objective expects."""
        log_dev = frame[TARGET].to_numpy(dtype=float) - self._offset(frame)
        if self.objective == "squarederror":
            return log_dev
        raw = np.exp(log_dev)
        # Fixed on first use — which is the training frame — and reused for
        # every validation and test frame afterwards. Rescaling per frame would
        # shift the target between fit and predict.
        if self._scale is None:
            self._scale = float(raw.mean())
        # Normalised to mean 1 so that `learning_rate`, `reg_lambda` and
        # `min_child_weight` mean the same thing across the three objectives.
        return raw / self._scale

    def _to_log(self, raw_output: np.ndarray) -> np.ndarray:
        """Invert `_fit_target`: booster output back to a log deviation."""
        if self.objective == "squarederror":
            return raw_output
        if self.objective == "raw_squarederror":
            # A custom objective makes XGBoost return the raw margin, which is
            # already the log deviation of the rescaled target.
            return raw_output + np.log(self._scale)
        # Tweedie predicts on the response scale, so it has to be logged. The
        # clip guards against a leaf value of exactly zero.
        return np.log(np.clip(raw_output, 1e-12, None)) + np.log(self._scale)

    def _sample_weight(self, train: pd.DataFrame) -> np.ndarray | None:
        """Recency weights, or None when the no-decay arm of the grid is active."""
        if self.recency_halflife is None:
            return None
        return w.recency_weights(train[TARGET_DATE], self.recency_halflife)

    def _objective_kwargs(self, y: np.ndarray) -> dict[str, Any]:
        """The XGBoost arguments that select the configured objective."""
        if self.objective == "squarederror":
            return {"objective": "reg:squarederror"}
        if self.objective == "tweedie":
            # 1.5 sits mid-range between Poisson (1) and gamma (2), the usual
            # choice for a positive, right-skewed, continuous target.
            return {"objective": "reg:tweedie", "tweedie_variance_power": 1.5}
        # The custom objective boosts a log margin, so the starting margin has
        # to be a log too — without this it would begin at 0.5 and spend its
        # first rounds climbing to the right order of magnitude.
        return {"objective": raw_squared_error, "base_score": float(np.log(y.mean()))}

    def _make_model(self, seed: int, y: np.ndarray, **extra: Any) -> XGBRegressor:
        """One booster. `extra` is how `best_iteration` bolts on early stopping."""
        kwargs: dict[str, Any] = {
            **self.hyperparams,
            **self._objective_kwargs(y),
            "random_state": seed,
            "n_jobs": self.n_jobs,
            "verbosity": 0,
            **extra,
        }
        return XGBRegressor(**kwargs)

    def _fit_log(self, train: pd.DataFrame) -> None:
        x = train[self.columns].to_numpy(dtype=float)
        # Cleared first so a refit recomputes the scale from the new training
        # rows rather than inheriting the previous fold's.
        self._scale = None
        y = self._fit_target(train)
        weight = self._sample_weight(train)
        self.models = []
        # Same data, same hyperparameters, different subsample/colsample draws:
        # the seed is the only thing that varies across the ensemble.
        for seed in self.seeds:
            model = self._make_model(seed, y)
            model.fit(x, y, sample_weight=weight)
            self.models.append(model)

    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise RuntimeError(f"{self.name} is not fitted")
        x = frame[self.columns].to_numpy(dtype=float)
        # Average in log space, after `_to_log`, so the mean is over comparable
        # quantities whichever objective produced them. The anchor goes back on
        # last, turning the deviation into a level again.
        deviation = np.mean([self._to_log(m.predict(x)) for m in self.models], axis=0)
        return deviation + self._offset(frame)

    def predict_spread(self, frame: pd.DataFrame) -> np.ndarray:
        """Cross-seed standard deviation — how much of a forecast is seed luck.

        Not an uncertainty interval: it measures the ensemble's internal
        disagreement, not the error against the realised volume.
        """
        x = frame[self.columns].to_numpy(dtype=float)
        return np.std([self._to_log(m.predict(x)) for m in self.models], axis=0)

    def best_iteration(
        self, train: pd.DataFrame, valid: pd.DataFrame, *, rounds: int = 100
    ) -> int:
        """Probe a sensible `n_estimators` by early stopping on one fold.

        Run once per objective/anchor pair before the grid search, so the tree
        count is set by the data instead of being another dimension to search.
        """
        y = self._fit_target(train)
        metric = raw_rmse if self.objective == "raw_squarederror" else "rmse"
        # A ceiling high enough that early stopping, not the cap, is what ends
        # the run — otherwise the probe would just return 3000.
        model = self._make_model(
            self.seeds[0], y, n_estimators=3000, early_stopping_rounds=rounds,
            eval_metric=metric,
        )
        model.fit(
            train[self.columns].to_numpy(dtype=float), y,
            sample_weight=self._sample_weight(train),
            # `_fit_target` on the validation frame reuses the scale fixed by
            # the training call above, so both sides are on one scale.
            eval_set=[(valid[self.columns].to_numpy(dtype=float), self._fit_target(valid))],
            verbose=False,
        )
        # `best_iteration` is a 0-based index; `n_estimators` is a count.
        return int(model.best_iteration) + 1

    def _matrix(self, frame: pd.DataFrame) -> DMatrix:
        """A DMatrix carrying the column names the booster API needs."""
        return DMatrix(
            frame[self.columns].to_numpy(dtype=float), feature_names=list(self.columns)
        )

    def margin(self, frame: pd.DataFrame) -> np.ndarray:
        """The ensemble margin, which is exactly what ``shap_values`` decomposes.

        This is the boosters' own output before ``_to_log`` and before the
        anchor offset, so it stays the right reference for the additivity check
        whatever objective or anchor is configured.
        """
        if not self.models:
            raise RuntimeError(f"{self.name} is not fitted")
        matrix = self._matrix(frame)
        return np.mean(
            [np.asarray(m.get_booster().predict(matrix, output_margin=True),
                        dtype=float) for m in self.models],
            axis=0,
        )

    def shap_values(self, frame: pd.DataFrame) -> np.ndarray:
        """Exact TreeSHAP contributions, averaged over the seed ensemble.

        Returns an ``(n_rows, n_columns + 1)`` array whose last column is the
        base value; every row sums to the model's margin for that row.

        Averaging across seeds is exact rather than an approximation: the
        ensemble margin is the mean of the individual margins, and SHAP is
        additive, so the mean of the per-booster contributions decomposes it.

        The margin is the model's own output scale. For ``squarederror`` that is
        log volume minus the anchor, so the contributions read directly as log
        points. For the raw-scale objectives ``_to_log`` is non-linear, so the
        contributions explain the margin rather than the log forecast.
        """
        if not self.models:
            raise RuntimeError(f"{self.name} is not fitted")
        matrix = self._matrix(frame)
        # +1 column for the base value TreeSHAP appends to every row.
        total = np.zeros((len(frame), len(self.columns) + 1))
        for model in self.models:
            booster = model.get_booster()
            # The booster was fitted from a bare numpy array, so its features
            # are named f0, f1, ...; restoring the real names keeps it aligned
            # with the DMatrix above.
            booster.feature_names = list(self.columns)
            total += np.asarray(booster.predict(matrix, pred_contribs=True), dtype=float)
        return total / len(self.models)

    def shap_table(self, frame: pd.DataFrame) -> pd.DataFrame:
        """``shap_values`` as a named frame, indexed like ``frame``."""
        values = self.shap_values(frame)
        return pd.DataFrame(
            values, index=frame.index, columns=[*self.columns, "base_value"]
        )

    def feature_importance(self, kind: str = "gain") -> pd.DataFrame:
        """Importance averaged over the ensemble, with each feature's share.

        Averaged across seeds for the same reason the predictions are: a single
        booster's ranking moves around with the subsampling draw.
        """
        if not self.models:
            raise RuntimeError(f"{self.name} is not fitted")
        scores = np.zeros(len(self.columns))
        for model in self.models:
            booster = model.get_booster()
            booster.feature_names = list(self.columns)
            mapping = booster.get_score(importance_type=kind)
            # `get_score` omits features that were never split on, so the
            # default fills them in as a genuine zero and keeps the vectors
            # the same length across seeds.
            scores += np.array([mapping.get(c, 0.0) for c in self.columns])
        scores /= len(self.models)
        frame = pd.DataFrame({"feature": self.columns, kind: scores})
        total = scores.sum()
        # Shares make the number comparable across fits; guard the degenerate
        # case of a model that never split at all.
        frame["share"] = scores / total if total else 0.0
        return frame.sort_values(kind, ascending=False).reset_index(drop=True)

    def params(self) -> dict[str, Any]:
        # The switches are flattened in alongside the XGBoost hyperparameters
        # so one row of `selected_params.csv` describes the whole configuration.
        # `None` is written as its JSON-safe sentinel, matching what
        # `boosting_from_selected` reads back.
        return {
            **self.hyperparams, "n_seeds": len(self.seeds), "objective": self.objective,
            "anchor": self.anchor or "none", "recency_halflife": self.recency_halflife or 0,
        }


def boosting_from_selected(
    columns: Sequence[str], selected: dict[str, Any] | None, seeds: Sequence[int],
    n_jobs: int = 4,
) -> BoostedLogVolume:
    """Rebuild the model from a `selected_params.json` entry.

    The inverse of `params()`: pull the three switches out of the flat dict and
    hand whatever is left to XGBoost as hyperparameters. Passing `None` falls
    back to `DEFAULT_PARAMS`, so stage 4 still runs before stage 3 has.
    """
    # Copied before popping — the caller's dict is often the parsed JSON that
    # other models are still being built from.
    chosen = dict(selected or {})
    objective = str(chosen.pop("objective", "squarederror"))
    anchor = chosen.pop("anchor", "none")
    # `0` is the JSON spelling of "no decay", and `or None` maps it back.
    halflife = chosen.pop("recency_halflife", 0) or None
    return BoostedLogVolume(
        columns, params=chosen, seeds=seeds, objective=objective,
        anchor=None if anchor in ("none", None) else str(anchor),
        recency_halflife=float(halflife) if halflife else None, n_jobs=n_jobs,
    )
