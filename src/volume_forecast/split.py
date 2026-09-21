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
    # Optional left edge. Absent means "use everything the feature matrix has",
    # which is the behaviour the committed results were produced under; setting
    # it trades training rows for a sample drawn from a more recent regime.
    if scfg.get("train_start"):
        train_mask &= target >= pd.Timestamp(scfg["train_start"])
    test_mask = (target >= pd.Timestamp(scfg["test_start"])) & (
        target <= pd.Timestamp(scfg["test_end"])
    )
    return Split(train=frame.loc[train_mask].copy(), test=frame.loc[test_mask].copy())


def block_label(start: pd.Timestamp, end: pd.Timestamp, months: int) -> str:
    """A readable, stable name for one validation window.

    The label is a table key and a plot tick, so it spells the window out rather
    than numbering it: `2011`, `2011H1`, `2011-2012`.
    """
    if months == 12:
        return f"{start.year}"
    if months == 6:
        return f"{start.year}H{1 if start.month == 1 else 2}"
    if months % 12 == 0:
        return f"{start.year}-{end.year}"
    return f"{start:%Y-%m}..{end:%Y-%m}"


def validation_blocks(
    train: pd.DataFrame, validation_years: list[int], block_months: int = 12
) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Expanding-window folds whose validation window is `block_months` long.

    The generalisation of `expanding_folds`, which is the `block_months=12`
    case. The span covered is the same either way — first of January in the
    earliest configured year to the last day of the latest — so changing the
    block length re-cuts that span rather than validating on more or less of it.
    That is what makes two block lengths comparable: a short block buys more
    folds and a tighter standard error, at the cost of a noisier per-fold score.

    The fit window is everything strictly before the block, exactly as in the
    yearly case, so no fold ever sees its own validation period.
    """
    if block_months <= 0:
        raise ValueError(f"block_months must be positive, got {block_months}")
    target = train[TARGET_DATE]
    span_start = pd.Timestamp(year=min(validation_years), month=1, day=1)
    span_end = pd.Timestamp(year=max(validation_years), month=12, day=31)

    start = span_start
    while start <= span_end:
        # `- 1 day` turns the exclusive next-block boundary into an inclusive
        # end, which is what the label and the mask both want. `offsets.Day`
        # rather than `Timedelta(days=1)`: the latter is deprecated in this
        # position and warns once per fold.
        end = min(start + pd.DateOffset(months=block_months) - pd.offsets.Day(1), span_end)
        fit = train.loc[target < start]
        val = train.loc[(target >= start) & (target <= end)]
        # Same guard as the yearly case: a block with no history in front of it,
        # or no rows of its own, is skipped rather than scored on nothing.
        if len(fit) and len(val):
            yield block_label(start, end, block_months), fit.copy(), val.copy()
        start = start + pd.DateOffset(months=block_months)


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
