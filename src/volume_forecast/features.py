from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.calendar_events import build_calendar

log = logging.getLogger(__name__)

TARGET = "y"
TARGET_DATE = "target_date"
PERSISTENCE = "log_v"

VIX_MOVE_CAP = float(np.log(1.5))

_NEXT_DAY_FLAGS = (
    "gap_days",
    "is_after_holiday",
    "is_long_weekend",
    "is_month_end",
    "is_month_start",
    "is_quarter_end",
    "is_year_end",
    "days_to_month_end",
    "is_opex",
    "is_triple_witching",
    "is_russell_recon",
    "is_half_day",
    "is_fomc",
    "is_msci_review",
    "is_earnings_season",
    "is_holiday_week",
    "is_before_holiday",
)

_SAME_DAY_FLAGS = ("is_half_day", "is_triple_witching", "is_fomc")


def build_features(
    prices: pd.DataFrame,
    *,
    vix: pd.DataFrame | None = None,
    volume_lags: Sequence[int] = (1, 2, 3, 4, 5, 10),
    rolling_windows: Sequence[int] = (5, 22, 66),
    ewma_halflives: Sequence[int] = (5, 20),
    realized_vol_windows: Sequence[int] = (5, 22),
    include_fomc: bool = True,
) -> pd.DataFrame:
    frame = pd.DataFrame(index=prices.index)
    frame.index.name = "Date"
    volume = prices["Volume"].astype(float)
    log_v = np.log(volume)

    frame["log_v"] = log_v
    for lag in volume_lags:
        frame[f"log_v_lag{lag}"] = log_v.shift(lag)
    for window in rolling_windows:
        mean = log_v.rolling(window).mean()
        frame[f"log_v_mean{window}"] = mean
        frame[f"log_v_dev{window}"] = log_v - mean
    frame["log_v_std22"] = log_v.rolling(22).std()
    for halflife in ewma_halflives:
        frame[f"log_v_ewm{halflife}"] = log_v.ewm(halflife=halflife, adjust=False).mean()
    frame["dlog_v1"] = log_v.diff()
    frame["dlog_v5"] = log_v.diff(5)
    frame["spike_ratio22"] = volume / volume.rolling(22).max()

    close = prices["Close"].astype(float)
    ret = np.log(close).diff()
    frame["ret"] = ret
    frame["abs_ret"] = ret.abs()
    frame["ret_sq"] = ret**2
    frame["ret_sign"] = np.sign(ret)
    for window in realized_vol_windows:
        frame[f"rv{window}"] = ret.rolling(window).std()
    park = np.log(prices["High"].astype(float) / prices["Low"].astype(float))
    frame["park_range"] = park
    for window in realized_vol_windows:
        frame[f"park{window}"] = park.rolling(window).mean()
    frame["gap"] = np.log(prices["Open"].astype(float) / close.shift(1))
    span = (prices["High"] - prices["Low"]).replace(0.0, np.nan)
    frame["close_loc"] = ((close - prices["Low"]) / span).fillna(0.5)
    frame["drawdown22"] = np.log(close / close.rolling(22).max())
    frame["absret_x_dev22"] = frame["abs_ret"] * frame["log_v_dev22"]

    if vix is not None:
        frame = frame.join(vix_features(vix, realized_vol=frame["rv22"]))

    cal = build_calendar(prices.index, include_fomc=include_fomc)
    available_next = [c for c in _NEXT_DAY_FLAGS if c in cal.columns]
    next_flags = cal[available_next].shift(-1).add_prefix("next_")
    frame = frame.join(next_flags)
    for column in _SAME_DAY_FLAGS:
        if column in cal.columns:
            frame[f"today_{column}"] = cal[column]

    next_dow = pd.Series(cal["dow"], index=cal.index).shift(-1)
    next_month = pd.Series(cal["month"], index=cal.index).shift(-1)
    for day in range(5):
        frame[f"next_dow_{day}"] = (next_dow == day).astype(float)
    for month in range(1, 13):
        frame[f"next_month_{month}"] = (next_month == month).astype(float)

    frame[TARGET_DATE] = prices.index.to_series().shift(-1)
    frame["v_next"] = volume.shift(-1)
    frame["v_today"] = volume
    frame[TARGET] = log_v.shift(-1)

    complete = frame.dropna()
    log.info("features: %d rows x %d predictors (dropped %d incomplete)",
             len(complete), len(feature_columns(complete)), len(frame) - len(complete))
    return complete


def vix_features(vix: pd.DataFrame, realized_vol: pd.Series) -> pd.DataFrame:
    close = vix["Close"].astype(float)
    log_vix = np.log(close)
    out = pd.DataFrame(index=vix.index)
    out["vix_log"] = log_vix
    out["vix_dlog1"] = log_vix.diff()
    out["vix_dlog5"] = log_vix.diff(5)
    out["vix_dev22"] = log_vix - log_vix.rolling(22).mean()
    out["vix_dev66"] = log_vix - log_vix.rolling(66).mean()
    vix_range = np.log(vix["High"].astype(float) / vix["Low"].astype(float))
    vix_gap = np.log(vix["Open"].astype(float) / close.shift(1))
    out["vix_range"] = vix_range.clip(upper=VIX_MOVE_CAP)
    out["vix_gap"] = vix_gap.clip(lower=-VIX_MOVE_CAP, upper=VIX_MOVE_CAP)
    out["vix_pct252"] = close.rolling(252, min_periods=66).rank(pct=True)
    implied_daily = close / 100.0 / np.sqrt(252.0)
    out["vix_minus_rv22"] = np.log(implied_daily) - np.log(realized_vol.clip(lower=1e-6))
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    reserved = {TARGET, TARGET_DATE, "v_next", "v_today"}
    return [c for c in frame.columns if c not in reserved]


def feature_groups(columns: Sequence[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {
        "volume": [], "price": [], "implied_vol": [], "seasonality": [], "events": [],
    }
    seasonal_prefixes = ("next_dow_", "next_month_")
    seasonal_exact = {
        "next_is_month_end", "next_is_month_start", "next_is_quarter_end",
        "next_is_year_end", "next_days_to_month_end", "next_is_holiday_week",
    }
    for column in columns:
        if column.startswith(("log_v", "dlog_v", "spike_ratio")):
            groups["volume"].append(column)
        elif column.startswith("vix_"):
            groups["implied_vol"].append(column)
        elif column.startswith(seasonal_prefixes) or column in seasonal_exact:
            groups["seasonality"].append(column)
        elif column.startswith(("next_", "today_")):
            groups["events"].append(column)
        else:
            groups["price"].append(column)
    return groups


def build_from_config(
    prices: pd.DataFrame, cfg: Mapping[str, Any], vix: pd.DataFrame | None = None
) -> pd.DataFrame:
    fcfg = cfg.get("features", {})
    return build_features(
        prices,
        vix=vix if fcfg.get("include_vix", True) else None,
        volume_lags=fcfg.get("volume_lags", (1, 2, 3, 4, 5, 10)),
        rolling_windows=fcfg.get("rolling_windows", (5, 22, 66)),
        ewma_halflives=fcfg.get("ewma_halflives", (5, 20)),
        realized_vol_windows=fcfg.get("realized_vol_windows", (5, 22)),
        include_fomc=fcfg.get("include_fomc", True),
    )
