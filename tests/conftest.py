"""Shared fixtures.

The suite never touches the real CSVs: every test runs on a small synthetic
market that satisfies the same invariants ``validate_prices`` enforces, which
keeps the tests fast, deterministic and independent of the data folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:  # also works without the pytest pythonpath setting
    sys.path.insert(0, str(SRC))


def trading_sessions(start: str, end: str) -> pd.DatetimeIndex:
    """Real NYSE sessions, so holiday gaps and half days are not fictional."""
    try:
        import pandas_market_calendars as mcal

        days = mcal.get_calendar("NYSE").valid_days(start, end)
        index = pd.DatetimeIndex(days.tz_localize(None).normalize())
    except Exception:  # pragma: no cover - only if the calendar package is absent
        index = pd.bdate_range(start, end)
    return pd.DatetimeIndex(index, name="Date")


def make_prices(
    start: str = "2010-01-04",
    end: str = "2016-12-30",
    seed: int = 7,
    *,
    persistence: float = 0.8,
) -> pd.DataFrame:
    """A plausible OHLCV frame: random-walk prices and AR(1) log volume."""
    index = trading_sessions(start, end)
    n = len(index)
    rng = np.random.default_rng(seed)

    close = 1000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    half_span = close * rng.uniform(0.002, 0.012, n)
    high = close + half_span * rng.uniform(0.2, 1.0, n)
    low = close - half_span * rng.uniform(0.2, 1.0, n)
    open_ = low + (high - low) * rng.uniform(0.05, 0.95, n)

    mean_log_v = 20.5
    shocks = rng.normal(0.0, 0.2, n)
    log_v = np.empty(n)
    log_v[0] = mean_log_v
    for i in range(1, n):
        log_v[i] = mean_log_v + persistence * (log_v[i - 1] - mean_log_v) + shocks[i]

    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": np.round(np.exp(log_v)),
        },
        index=index,
    )


def make_vix(index: pd.DatetimeIndex, seed: int = 11) -> pd.DataFrame:
    """VIX-like OHLC quotes on the given sessions."""
    rng = np.random.default_rng(seed)
    n = len(index)
    close = np.exp(np.log(16.0) + np.cumsum(rng.normal(0.0, 0.03, n)))
    high = close * rng.uniform(1.0, 1.05, n)
    low = close * rng.uniform(0.95, 1.0, n)
    open_ = low + (high - low) * rng.uniform(0.0, 1.0, n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close},
        index=pd.DatetimeIndex(index, name="Date"),
    )


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    return make_prices()


@pytest.fixture(scope="session")
def vix(prices: pd.DataFrame) -> pd.DataFrame:
    return make_vix(prices.index)


@pytest.fixture(scope="session")
def features(prices: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    from volume_forecast.features import build_features

    return build_features(prices, vix=vix)


@pytest.fixture(scope="session")
def small_features() -> pd.DataFrame:
    """A short feature frame for tests that only need a few hundred rows."""
    from volume_forecast.features import build_features

    return build_features(make_prices("2012-01-02", "2014-12-31", seed=3), vix=None)


@pytest.fixture(scope="session")
def columns(features: pd.DataFrame) -> list[str]:
    from volume_forecast.features import feature_columns

    return feature_columns(features)


@pytest.fixture(scope="session")
def folds(small_features: pd.DataFrame) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    from volume_forecast.split import expanding_folds

    return list(expanding_folds(small_features, [2013, 2014]))


@pytest.fixture
def cfg(tmp_path: Path) -> dict:
    """A config shaped like config.yaml but pointing at a temporary workspace."""
    return {
        "noseed": 42,
        "paths": {
            "raw_csv": "data/Assignments_Analyst_EN_Data.csv",
            "vix_csv": "data/vix_daily.csv",
            "artifacts": str(tmp_path / "artifacts"),
            "results": str(tmp_path / "results"),
        },
        "split": {
            "train_end": "2014-12-31",
            "test_start": "2015-01-01",
            "test_end": "2016-12-31",
            "cv_validation_years": [2013, 2014],
        },
        "features": {
            "include_vix": False,
            "include_fomc": True,
            "volume_lags": [1, 2],
            "rolling_windows": [5, 22],
            "ewma_halflives": [5, 20],
            "realized_vol_windows": [5, 22],
        },
    }
