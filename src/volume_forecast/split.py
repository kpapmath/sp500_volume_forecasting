from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from volume_forecast.features import TARGET_DATE


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    test: pd.DataFrame

    def __repr__(self) -> str:
        def span(part: pd.DataFrame) -> str:
            return (
                f"{len(part)} rows [{part[TARGET_DATE].min():%Y-%m-%d}"
                f"..{part[TARGET_DATE].max():%Y-%m-%d}]"
            )

        return f"Split(train={span(self.train)}, test={span(self.test)})"


def train_test_split(frame: pd.DataFrame, cfg: Mapping[str, Any]) -> Split:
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
    target = train[TARGET_DATE]
    for year in validation_years:
        fit = train.loc[target < pd.Timestamp(year=year, month=1, day=1)]
        val = train.loc[target.dt.year == year]
        if len(fit) == 0 or len(val) == 0:
            continue
        yield year, fit.copy(), val.copy()
