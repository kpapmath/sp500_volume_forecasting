"""Building the version-3 feature matrix: one row per session, target t+1.

The timing convention is the thing to hold on to. A row indexed at session *t*
carries only information observable by the close of *t*, and its target ``y`` is
``log(volume)`` on *t+1*. The one apparent exception is the ``next_*`` calendar
block: those flags describe *t+1*, but a trading calendar is published years in
advance, so on the evening of *t* you genuinely do know whether tomorrow is a
triple-witching Friday. Everything else that looks forward would be leakage.

Predictors fall into five blocks — volume, price, implied volatility, seasonality
and events — which `feature_groups` reconstructs from the column names so the
ablation and the importance tables can talk about blocks rather than columns.
"""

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

# Cap on a single-session VIX move, in log terms (a 50% swing). The VIX has days
# — 2010's flash crash, February 2018 — where the intraday range or the gap is
# an order of magnitude beyond anything typical. Left uncapped those handful of
# rows drive the tree splits and the OLS coefficients alike.
VIX_MOVE_CAP = float(np.log(1.5))

# Calendar properties of *tomorrow*. Known today from the published exchange
# calendar, which is what makes shifting them backwards legitimate.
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

# Properties of *today*, kept because volume mean-reverts after an unusual
# session: the day after a triple witching is depressed largely because the
# witching day itself was inflated.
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
    """Assemble the full predictor matrix, target and target date, complete rows only.

    Window lengths are in trading sessions: 5 is a week, 22 a month, 66 a
    quarter, 252 a year.
    """
    frame = pd.DataFrame(index=prices.index)
    frame.index.name = "Date"
    volume = prices["Volume"].astype(float)
    log_v = np.log(volume)

    # --- volume block ----------------------------------------------------
    # `log_v` doubles as the persistence baseline's single input, so the
    # simplest model in the ladder is a column of this matrix.
    frame["log_v"] = log_v
    for lag in volume_lags:
        frame[f"log_v_lag{lag}"] = log_v.shift(lag)
    for window in rolling_windows:
        mean = log_v.rolling(window).mean()
        frame[f"log_v_mean{window}"] = mean
        # Level *and* deviation from it: the level says what regime we are in,
        # the deviation says where in that regime today sits. Trees can only
        # subtract two columns by spending splits on it, so it is done here.
        frame[f"log_v_dev{window}"] = log_v - mean
    frame["log_v_std22"] = log_v.rolling(22).std()
    for halflife in ewma_halflives:
        # adjust=False gives the recursive EWMA, i.e. a filter with a fixed
        # memory rather than one whose weighting changes with sample length.
        frame[f"log_v_ewm{halflife}"] = log_v.ewm(halflife=halflife, adjust=False).mean()
    frame["dlog_v1"] = log_v.diff()
    frame["dlog_v5"] = log_v.diff(5)
    # How close today is to the busiest session of the past month: a value near
    # 1 flags a spike, which typically decays rather than repeats.
    frame["spike_ratio22"] = volume / volume.rolling(22).max()

    # --- price / realised-volatility block -------------------------------
    close = prices["Close"].astype(float)
    ret = np.log(close).diff()
    frame["ret"] = ret
    # Volume responds to the *size* of a move more than its direction, so the
    # absolute and squared returns carry most of the signal here; `ret_sign` is
    # kept separately to let a model pick up any down-day asymmetry.
    frame["abs_ret"] = ret.abs()
    frame["ret_sq"] = ret**2
    frame["ret_sign"] = np.sign(ret)
    for window in realized_vol_windows:
        frame[f"rv{window}"] = ret.rolling(window).std()
    # Parkinson range: a high-low estimator of volatility that uses the whole
    # session rather than just the close, so it reacts faster than `rv`.
    park = np.log(prices["High"].astype(float) / prices["Low"].astype(float))
    frame["park_range"] = park
    for window in realized_vol_windows:
        frame[f"park{window}"] = park.rolling(window).mean()
    frame["gap"] = np.log(prices["Open"].astype(float) / close.shift(1))
    span = (prices["High"] - prices["Low"]).replace(0.0, np.nan)
    # Where in the day's range the close landed. A zero-span session has no
    # meaningful location, so it is called neutral rather than dropped.
    frame["close_loc"] = ((close - prices["Low"]) / span).fillna(0.5)
    frame["drawdown22"] = np.log(close / close.rolling(22).max())
    # The one hand-built interaction: a large move matters more when volume is
    # already running above its monthly norm.
    frame["absret_x_dev22"] = frame["abs_ret"] * frame["log_v_dev22"]

    # --- implied-volatility block (optional) ------------------------------
    if vix is not None:
        frame = frame.join(vix_features(vix, realized_vol=frame["rv22"]))

    # --- event and seasonality blocks -------------------------------------
    cal = build_calendar(prices.index, include_fomc=include_fomc)
    # Intersecting with the columns actually present keeps this working when
    # `include_fomc` is off and the FOMC column was never built.
    available_next = [c for c in _NEXT_DAY_FLAGS if c in cal.columns]
    next_flags = cal[available_next].shift(-1).add_prefix("next_")
    frame = frame.join(next_flags)
    for column in _SAME_DAY_FLAGS:
        if column in cal.columns:
            frame[f"today_{column}"] = cal[column]

    next_dow = pd.Series(cal["dow"], index=cal.index).shift(-1)
    next_month = pd.Series(cal["month"], index=cal.index).shift(-1)
    # One-hot rather than ordinal: Monday is not "less" than Friday, and the
    # weekday profile in stage 1 is U-shaped, not monotone.
    for day in range(5):
        frame[f"next_dow_{day}"] = (next_dow == day).astype(float)
    for month in range(1, 13):
        frame[f"next_month_{month}"] = (next_month == month).astype(float)

    # --- target ------------------------------------------------------------
    # `target_date` travels with the row so every split, fold and prediction
    # table can be keyed on the day being forecast rather than the day the
    # features were observed. `v_next`/`v_today` are the raw-scale counterparts
    # kept for scoring and for the persistence reference.
    frame[TARGET_DATE] = prices.index.to_series().shift(-1)
    frame["v_next"] = volume.shift(-1)
    frame["v_today"] = volume
    frame[TARGET] = log_v.shift(-1)

    # Drops the warm-up rows the longest window needs and the final session,
    # which has no t+1 to predict. Listwise, so every model sees the same rows.
    complete = frame.dropna()
    log.info("features: %d rows x %d predictors (dropped %d incomplete)",
             len(complete), len(feature_columns(complete)), len(frame) - len(complete))
    return complete


def vix_features(vix: pd.DataFrame, realized_vol: pd.Series) -> pd.DataFrame:
    """Implied-volatility predictors, built to mirror the volume block.

    Same shapes as the volume features — level, differences, deviation from a
    trailing mean — so that anything the model learns about volume dynamics it
    can also express about the volatility regime driving them.
    """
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
    # Capped, not winsorised on the sample: a fixed threshold is a decision made
    # ahead of time, so it cannot shift when the train/test boundary moves.
    out["vix_range"] = vix_range.clip(upper=VIX_MOVE_CAP)
    out["vix_gap"] = vix_gap.clip(lower=-VIX_MOVE_CAP, upper=VIX_MOVE_CAP)
    # Where today's VIX sits in its own trailing year — a regime-relative level
    # that survives the long drift in absolute VIX across 2000-2018.
    # min_periods=66 trades a slightly noisier first quarter for 186 usable rows.
    out["vix_pct252"] = close.rolling(252, min_periods=66).rank(pct=True)
    # Put the VIX on the same footing as `rv22` before differencing them:
    # annualised percentage points -> daily decimal standard deviation. The
    # result is the variance risk premium, which spikes when the market is
    # paying up for protection — and that is when volume arrives.
    implied_daily = close / 100.0 / np.sqrt(252.0)
    out["vix_minus_rv22"] = np.log(implied_daily) - np.log(realized_vol.clip(lower=1e-6))
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Every column that is a predictor — i.e. everything but the target block."""
    reserved = {TARGET, TARGET_DATE, "v_next", "v_today"}
    return [c for c in frame.columns if c not in reserved]


def feature_groups(columns: Sequence[str]) -> dict[str, list[str]]:
    """Map each predictor to one of the five blocks, from its name alone.

    Deriving membership from the naming convention rather than a hand-kept list
    means a feature added above cannot silently fall out of the ablation and
    the importance-by-group tables.
    """
    groups: dict[str, list[str]] = {
        "volume": [], "price": [], "implied_vol": [], "seasonality": [], "events": [],
    }
    # Both the seasonality and the event flags are spelled `next_*`, so the
    # recurring-calendar ones have to be named out explicitly before the
    # catch-all `next_` rule below claims them for events.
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
            # Everything left is a return, range or drawdown column.
            groups["price"].append(column)
    return groups


def build_from_config(
    prices: pd.DataFrame, cfg: Mapping[str, Any], vix: pd.DataFrame | None = None
) -> pd.DataFrame:
    """`build_features` driven by the ``features:`` section of config.yaml.

    The defaults are repeated rather than referenced so the function still
    produces the version-3 matrix when handed a config with no features block.
    """
    fcfg = cfg.get("features", {})
    return build_features(
        prices,
        # Honouring the flag here as well as in `cli.build_all_features` means a
        # caller that loaded the VIX anyway still gets the no-VIX matrix.
        vix=vix if fcfg.get("include_vix", True) else None,
        volume_lags=fcfg.get("volume_lags", (1, 2, 3, 4, 5, 10)),
        rolling_windows=fcfg.get("rolling_windows", (5, 22, 66)),
        ewma_halflives=fcfg.get("ewma_halflives", (5, 20)),
        realized_vol_windows=fcfg.get("realized_vol_windows", (5, 22)),
        include_fomc=fcfg.get("include_fomc", True),
    )
