from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from volume_forecast import PROJECT_ROOT

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
VIX_COLUMNS = ("Open", "High", "Low", "Close")


class DataValidationError(ValueError):
    pass


def _resolve(path: str | Path) -> Path:
    csv_path = Path(path)
    return csv_path if csv_path.is_absolute() else PROJECT_ROOT / csv_path


def load_prices(path: str | Path) -> pd.DataFrame:
    csv_path = _resolve(path)
    frame = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date").sort_index()
    validate_prices(frame)
    log.info("loaded %d rows from %s (%s to %s)", len(frame), csv_path.name,
             frame.index[0].date(), frame.index[-1].date())
    return frame


def validate_prices(frame: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    if frame.index.has_duplicates:
        dupes = frame.index[frame.index.duplicated()].tolist()
        raise DataValidationError(f"duplicate dates: {dupes[:5]}")
    if not frame.index.is_monotonic_increasing:
        raise DataValidationError("dates are not sorted ascending")
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise DataValidationError(f"missing values in {bad}")
    if (frame[list(REQUIRED_COLUMNS)] <= 0).any().any():
        raise DataValidationError("non-positive prices or volumes present")
    if (frame["High"] < frame["Low"]).any():
        raise DataValidationError("High < Low on some rows")
    outside = (
        (frame["Close"] > frame["High"])
        | (frame["Close"] < frame["Low"])
        | (frame["Open"] > frame["High"])
        | (frame["Open"] < frame["Low"])
    )
    if outside.any():
        raise DataValidationError(f"Open/Close outside [Low, High] on {int(outside.sum())} rows")


def describe_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    volume = frame["Volume"]
    summary = volume.groupby(frame.index.year).agg(
        n_days="count", mean="mean", median="median", min="min", max="max"
    )
    summary.index.name = "year"
    return summary


def load_vix(path: str | Path) -> pd.DataFrame:
    csv_path = _resolve(path)
    frame = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date").sort_index()
    missing = [c for c in VIX_COLUMNS if c not in frame.columns]
    if missing:
        raise DataValidationError(f"VIX file missing columns: {missing}")
    if frame.index.has_duplicates:
        raise DataValidationError("VIX file has duplicate dates")
    if frame[list(VIX_COLUMNS)].isna().any().any():
        raise DataValidationError("VIX file has missing values")
    if (frame[list(VIX_COLUMNS)] <= 0).any().any():
        raise DataValidationError("VIX file has non-positive quotes")
    log.info("loaded %d VIX rows from %s (%s to %s)", len(frame), csv_path.name,
             frame.index[0].date(), frame.index[-1].date())
    return frame[list(VIX_COLUMNS)]


def align_vix(vix: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    aligned = vix.reindex(vix.index.union(index)).sort_index().ffill().reindex(index)
    filled = int(aligned["Close"].notna().sum() - vix.index.isin(index).sum())
    if filled:
        log.warning("%d sessions had no VIX quote and were forward-filled", filled)
    if aligned.isna().any().any():
        first = aligned.index[aligned.isna().any(axis=1)][0]
        raise DataValidationError(f"no VIX quote available on or before {first.date()}")
    return aligned
