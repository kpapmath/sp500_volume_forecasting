"""Cross-validation over a candidate grid, and the rule that picks a winner.

Two things make this more than a `for` loop over hyperparameters.

The folds are expanding windows over calendar years, never random — see
`split.expanding_folds`. And the winner is not the highest mean score but the
*simplest* configuration within one standard error of it. With six folds, the
gap between the best configuration and the tenth-best is routinely smaller than
the fold-to-fold noise, so taking the maximum is largely fitting the validation
set. The one-standard-error rule spends that noise on simplicity instead, which
is the choice that tends to survive contact with the test period.

Candidates are scored on the raw volume scale, because that is what the project
is scored on.
"""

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

# A factory rather than a model: every fold needs its own unfitted instance.
ModelFactory = Callable[[dict[str, Any]], Forecaster]
Folds = Sequence[tuple[int, pd.DataFrame, pd.DataFrame]]

LABEL_SEP = "|"


@dataclass
class CandidateResult:
    """One configuration's per-fold scores, plus the summaries derived from them."""

    params: dict[str, Any]
    fold_r2: list[float] = field(default_factory=list)
    fold_skill: list[float] = field(default_factory=list)
    # Caller-supplied tie-breaker: lower means simpler. What "simpler" is
    # depends on the model, so the definition lives with the caller.
    complexity: float = 0.0

    @property
    def mean_r2(self) -> float:
        """Unweighted mean across folds — each validation year counts once."""
        return float(np.mean(self.fold_r2))

    @property
    def se_r2(self) -> float:
        """Standard error of the fold mean; the width of the selection band."""
        # ddof=1 needs at least two folds, and a single fold carries no
        # information about spread, so call it zero rather than nan.
        if len(self.fold_r2) < 2:
            return 0.0
        return float(np.std(self.fold_r2, ddof=1) / np.sqrt(len(self.fold_r2)))

    @property
    def sd_r2(self) -> float:
        """Spread across folds — reported, not used for selection."""
        if len(self.fold_r2) < 2:
            return 0.0
        return float(np.std(self.fold_r2, ddof=1))

    @property
    def mean_skill(self) -> float:
        """Mean improvement over persistence, the more readable companion to R2."""
        return float(np.mean(self.fold_skill))


def score_candidate(
    factory: ModelFactory, params: dict[str, Any], folds: Folds, complexity: float = 0.0
) -> CandidateResult:
    """Fit and score one configuration on every fold."""
    result = CandidateResult(params=dict(params), complexity=complexity)
    for _, fit_frame, val_frame in folds:
        # A fresh model per fold: reusing one would carry the previous fold's
        # fitted state, and with expanding windows that is future information.
        model = factory(params)
        model.fit(fit_frame)
        predicted = model.predict(val_frame)
        # Scored on raw volume against the same persistence reference the test
        # period uses, so a CV number and a test number mean the same thing.
        actual = val_frame["v_next"].to_numpy(dtype=float)
        reference = val_frame["v_today"].to_numpy(dtype=float)
        result.fold_r2.append(r2(actual, predicted))
        result.fold_skill.append(skill_score(actual, predicted, reference))
    return result


def select_one_se(candidates: Sequence[CandidateResult]) -> CandidateResult:
    """The simplest candidate scoring within one standard error of the best.

    The standard error is the *best* candidate's, not a pooled one: the band is
    "how precisely do we know the top score", which is what makes any candidate
    inside it statistically indistinguishable from the leader.
    """
    if not candidates:
        raise ValueError("no candidates to select from")
    best = max(candidates, key=lambda c: c.mean_r2)
    threshold = best.mean_r2 - best.se_r2
    within = [c for c in candidates if c.mean_r2 >= threshold]
    # Lowest complexity wins; `-mean_r2` breaks ties between equally simple
    # candidates in favour of the better-scoring one. With no complexity
    # function supplied this degenerates to plain argmax.
    return min(within, key=lambda c: (c.complexity, -c.mean_r2))


def label_of(params: dict[str, Any]) -> str:
    """A stable, readable identifier for a configuration, used as a CSV key."""
    # A model with nothing to tune has an empty dict, which would otherwise
    # produce an empty string and a nameless row in the tables.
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
    """Score a whole grid and apply the one-SE rule.

    Returns the winner plus two long-format frames — one row per
    configuration-fold, one row per configuration — which become
    `cv_fold_scores.csv` and `cv_config_scores.csv`. Every candidate is kept,
    not just the winner, so the selection can be audited and plotted.
    """
    records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    results: list[CandidateResult] = []

    for params in grid:
        complexity = complexity_of(params) if complexity_of else 0.0
        result = score_candidate(factory, params, folds, complexity)
        results.append(result)
        label = label_of(params)
        # strict=True so a fold that silently failed to score would raise here
        # rather than quietly truncating the record.
        for (year, _, _), fold_r2, fold_skill in zip(
            folds, result.fold_r2, result.fold_skill, strict=True
        ):
            # `**params` spreads the hyperparameters into their own columns as
            # well, so the tables can be filtered on a single dial.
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
    # Flagged by label rather than by row position so the mark survives the
    # sorting and filtering the figures do downstream.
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
    """Draw `n_iter` configurations from a search space.

    Random search rather than a full grid: M4 has nine dials, and a random draw
    covers each one's marginal range far better than an exhaustive product of a
    few levels for the same fitting budget. Each entry is either a list to
    sample from or a callable for a continuous range.
    """
    # Seeded so a re-run of stage 3 evaluates exactly the same candidates and
    # the CV tables stay comparable between runs.
    rng = np.random.default_rng(seed)
    grid: list[dict[str, Any]] = []
    for _ in range(n_iter):
        draw: dict[str, Any] = {}
        for key, values in space.items():
            if callable(values):
                draw[key] = values(rng)
            else:
                draw[key] = values[int(rng.integers(len(values)))]
        # Drawn independently, so duplicates are possible and simply cost one
        # redundant evaluation — cheaper than de-duplicating.
        grid.append(draw)
    return grid
