"""Chronological train/test split and the expanding-window validation folds.

Nothing here shuffles. The target is next session's volume, so any split that
lets a model see the future — even a future row's neighbour — inflates the score
in a way the out-of-sample period would never reproduce.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from volume_forecast.features import TARGET_DATE


@dataclass(frozen=True)
class Split:
    """The training frame and the held-out test frame, already date-filtered."""

    train: pd.DataFrame
    test: pd.DataFrame

    def __repr__(self) -> str:
        # Row counts alone hide an off-by-one in the boundaries, so the repr
        # spells out the date span it actually carved — it is what gets logged.
        def span(part: pd.DataFrame) -> str:
            return (
                f"{len(part)} rows [{part[TARGET_DATE].min():%Y-%m-%d}"
                f"..{part[TARGET_DATE].max():%Y-%m-%d}]"
            )

        return f"Split(train={span(self.train)}, test={span(self.test)})"


def train_test_split(frame: pd.DataFrame, cfg: Mapping[str, Any]) -> Split:
    """Cut the feature matrix at the boundaries in ``config.yaml``.

    Masks are built on the *target* date rather than the feature date: a row
    dated 2016-12-30 that predicts 2017-01-03 belongs to the test period.
    """
    scfg = cfg["split"]
    target = frame[TARGET_DATE]
    train_mask = target <= pd.Timestamp(scfg["train_end"])
    test_mask = (target >= pd.Timestamp(scfg["test_start"])) & (
        target <= pd.Timestamp(scfg["test_end"])
    )
    return Split(train=frame.loc[train_mask].copy(), test=frame.loc[test_mask].copy())


def expanding_folds(
    train: pd.DataFrame, validation_years: list[int]
) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Yield ``(year, fit, validate)`` triples, one per validation year.

    The fit window grows with each fold instead of sliding, mirroring how the
    final model is trained on everything up to the test period. Each fold is
    also a whole calendar year, so per-fold scores are directly comparable and
    a regime-driven year shows up as one bad fold rather than smearing.
    """
    target = train[TARGET_DATE]
    for year in validation_years:
        fit = train.loc[target < pd.Timestamp(year=year, month=1, day=1)]
        val = train.loc[target.dt.year == year]
        # The first configured year has no history in front of it once warm-up
        # lags are dropped; skip rather than score a model fitted on nothing.
        if len(fit) == 0 or len(val) == 0:
            continue
        yield year, fit.copy(), val.copy()
