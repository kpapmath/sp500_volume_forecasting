"""Loading and validating the two raw inputs: the OHLCV file and daily VIX.

Everything downstream assumes a gap-free, ascending, strictly positive daily
series. Rather than let a bad row surface as a silent nan halfway through the
cross-validation, the loaders assert that contract up front and fail loudly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from volume_forecast import PROJECT_ROOT

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
VIX_COLUMNS = ("Open", "High", "Low", "Close")


class DataValidationError(ValueError):
    """Raised when a raw input violates an assumption the pipeline relies on."""


def _resolve(path: str | Path) -> Path:
    """Read config-relative paths against the project root, absolute ones as-is."""
    csv_path = Path(path)
    return csv_path if csv_path.is_absolute() else PROJECT_ROOT / csv_path


def load_prices(path: str | Path) -> pd.DataFrame:
    """Read the supplied OHLCV CSV into a date-indexed, validated frame."""
    csv_path = _resolve(path)
    # Sorting here rather than trusting the file is what lets every lag, rolling
    # window and fold boundary downstream be taken at face value.
    frame = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date").sort_index()
    validate_prices(frame)
    log.info("loaded %d rows from %s (%s to %s)", len(frame), csv_path.name,
             frame.index[0].date(), frame.index[-1].date())
    return frame


def validate_prices(frame: pd.DataFrame) -> None:
    """Check the price frame against every assumption the feature build makes.

    Ordered cheapest-first, and each check maps to something that would
    otherwise fail silently: a duplicate date double-counts a session, an
    unsorted index corrupts the lags, a non-positive volume breaks the log
    transform, and an OHLC inconsistency means the file is not what it claims.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    if frame.index.has_duplicates:
        # Only the first few dates are reported: a broken file can repeat
        # thousands and the point is to identify it, not to print it.
        dupes = frame.index[frame.index.duplicated()].tolist()
        raise DataValidationError(f"duplicate dates: {dupes[:5]}")
    if not frame.index.is_monotonic_increasing:
        raise DataValidationError("dates are not sorted ascending")
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise DataValidationError(f"missing values in {bad}")
    # Strict positivity, not just non-negativity: log(0) is as fatal as log(-1).
    if (frame[list(REQUIRED_COLUMNS)] <= 0).any().any():
        raise DataValidationError("non-positive prices or volumes present")
    if (frame["High"] < frame["Low"]).any():
        raise DataValidationError("High < Low on some rows")
    # Open and Close must sit inside the day's range; a violation means the rows
    # were assembled from mismatched sources, which the realised-vol features
    # would quietly turn into noise.
    outside = (
        (frame["Close"] > frame["High"])
        | (frame["Close"] < frame["Low"])
        | (frame["Open"] > frame["High"])
        | (frame["Open"] < frame["Low"])
    )
    if outside.any():
        raise DataValidationError(f"Open/Close outside [Low, High] on {int(outside.sum())} rows")


def describe_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-year volume summary, the table stage 1 writes as `data_summary.csv`.

    Median alongside mean because the yearly distributions are right-skewed;
    the gap between them is itself the argument for modelling on the log scale.
    """
    volume = frame["Volume"]
    summary = volume.groupby(frame.index.year).agg(
        n_days="count", mean="mean", median="median", min="min", max="max"
    )
    summary.index.name = "year"
    return summary


def load_vix(path: str | Path) -> pd.DataFrame:
    """Read the downloaded VIX history, validated the same way as the prices."""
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
    # Adj Close is dropped: the VIX is an index level, not a tradable price.
    return frame[list(VIX_COLUMNS)]


def align_vix(vix: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Put the VIX on the price calendar, forward-filling the odd missing quote.

    The two calendars agree almost everywhere but not exactly. Forward-filling
    is the only direction that stays causal — a session borrows the last quote
    already published, never the next one.
    """
    # Union first, then ffill, then reindex: filling on the price index alone
    # would miss a VIX quote that exists on a day the price file skips.
    aligned = vix.reindex(vix.index.union(index)).sort_index().ffill().reindex(index)
    filled = int(aligned["Close"].notna().sum() - vix.index.isin(index).sum())
    if filled:
        log.warning("%d sessions had no VIX quote and were forward-filled", filled)
    # A leading gap cannot be forward-filled from anything, so it stays nan;
    # that is a data problem to fix at the source, not to impute here.
    if aligned.isna().any().any():
        first = aligned.index[aligned.isna().any(axis=1)][0]
        raise DataValidationError(f"no VIX quote available on or before {first.date()}")
    return aligned
