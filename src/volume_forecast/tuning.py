from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.evaluate import r2, skill_score
from volume_forecast.models.base import Forecaster

log = logging.getLogger(__name__)

ModelFactory = Callable[[dict[str, Any]], Forecaster]
Folds = Sequence[tuple[int, pd.DataFrame, pd.DataFrame]]

LABEL_SEP = "|"


@dataclass
class CandidateResult:
    params: dict[str, Any]
    fold_r2: list[float] = field(default_factory=list)
    fold_skill: list[float] = field(default_factory=list)
    complexity: float = 0.0

    @property
    def mean_r2(self) -> float:
        return float(np.mean(self.fold_r2))

    @property
    def se_r2(self) -> float:
        if len(self.fold_r2) < 2:
            return 0.0
        return float(np.std(self.fold_r2, ddof=1) / np.sqrt(len(self.fold_r2)))

    @property
    def sd_r2(self) -> float:
        if len(self.fold_r2) < 2:
            return 0.0
        return float(np.std(self.fold_r2, ddof=1))

    @property
    def mean_skill(self) -> float:
        return float(np.mean(self.fold_skill))


def score_candidate(
    factory: ModelFactory, params: dict[str, Any], folds: Folds, complexity: float = 0.0
) -> CandidateResult:
    result = CandidateResult(params=dict(params), complexity=complexity)
    for _, fit_frame, val_frame in folds:
        model = factory(params)
        model.fit(fit_frame)
        predicted = model.predict(val_frame)
        actual = val_frame["v_next"].to_numpy(dtype=float)
        reference = val_frame["v_today"].to_numpy(dtype=float)
        result.fold_r2.append(r2(actual, predicted))
        result.fold_skill.append(skill_score(actual, predicted, reference))
    return result


def select_one_se(candidates: Sequence[CandidateResult]) -> CandidateResult:
    if not candidates:
        raise ValueError("no candidates to select from")
    best = max(candidates, key=lambda c: c.mean_r2)
    threshold = best.mean_r2 - best.se_r2
    within = [c for c in candidates if c.mean_r2 >= threshold]
    return min(within, key=lambda c: (c.complexity, -c.mean_r2))


def label_of(params: dict[str, Any]) -> str:
    return LABEL_SEP.join(f"{k}={v}" for k, v in params.items()) or "default"


def cross_validate(
    model_name: str,
    family: str,
    factory: ModelFactory,
    grid: Sequence[dict[str, Any]],
    folds: Folds,
    *,
    stage: str = "single",
    complexity_of: Callable[[dict[str, Any]], float] | None = None,
) -> tuple[CandidateResult, pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    results: list[CandidateResult] = []

    for params in grid:
        complexity = complexity_of(params) if complexity_of else 0.0
        result = score_candidate(factory, params, folds, complexity)
        results.append(result)
        label = label_of(params)
        for (year, _, _), fold_r2, fold_skill in zip(
            folds, result.fold_r2, result.fold_skill, strict=True
        ):
            records.append({
                "model": model_name, "family": family, "stage": stage, "config": label,
                "validation_year": year, "r2": fold_r2, "skill": fold_skill,
                **params,
            })
        summaries.append({
            "model": model_name, "family": family, "stage": stage, "config": label,
            "complexity": complexity, "mean_r2": result.mean_r2, "sd_r2": result.sd_r2,
            "se_r2": result.se_r2, "mean_skill": result.mean_skill, "n_folds": len(folds),
            **params,
        })

    selected = select_one_se(results)
    selected_label = label_of(selected.params)

    folds_frame = pd.DataFrame(records)
    folds_frame["selected"] = folds_frame["config"] == selected_label
    summary_frame = pd.DataFrame(summaries)
    summary_frame["selected"] = summary_frame["config"] == selected_label

    log.info("%s [%s]: selected %s (mean R2 %.4f over %d configs)",
             model_name, stage, selected_label, selected.mean_r2, len(results))
    return selected, folds_frame, summary_frame


def random_search_grid(
    space: dict[str, Sequence[Any] | Callable[[np.random.Generator], Any]],
    n_iter: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    grid: list[dict[str, Any]] = []
    for _ in range(n_iter):
        draw: dict[str, Any] = {}
        for key, values in space.items():
            if callable(values):
                draw[key] = values(rng)
            else:
                draw[key] = values[int(rng.integers(len(values)))]
        grid.append(draw)
    return grid
