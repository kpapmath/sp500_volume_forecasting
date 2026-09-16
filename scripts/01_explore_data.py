#!/usr/bin/env python3
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import cli, results  # noqa: E402
from volume_forecast.calendar_events import build_calendar  # noqa: E402
from volume_forecast.data import describe_by_year, load_prices  # noqa: E402

log = logging.getLogger("explore")

EVENT_FLAGS = (
    "is_half_day",
    "is_triple_witching",
    "is_opex",
    "is_fomc",
    "is_after_holiday",
    "is_before_holiday",
    "is_month_end",
    "is_quarter_end",
    "is_msci_review",
    "is_holiday_week",
)


def event_profile(prices: pd.DataFrame) -> pd.DataFrame:
    calendar = build_calendar(prices.index)
    volume = prices["Volume"].astype(float)
    relative = volume / volume.rolling(20).mean()
    rows = []
    for flag in EVENT_FLAGS:
        if flag not in calendar.columns:
            continue
        mask = calendar[flag] == 1
        rows.append({
            "event": flag.removeprefix("is_"),
            "n_days": int(mask.sum()),
            "relative_volume": float(relative[mask].mean()),
        })
    rows.append({"event": "all days", "n_days": len(prices),
                 "relative_volume": float(relative.mean())})
    return pd.DataFrame(rows)


def weekday_profile(prices: pd.DataFrame) -> pd.DataFrame:
    volume = prices["Volume"].astype(float)
    relative = volume / volume.rolling(20).mean()
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    frame = pd.DataFrame({"dow": prices.index.dayofweek, "relative": relative.to_numpy()})
    summary = frame.groupby("dow")["relative"].agg(["count", "mean"]).reset_index()
    summary["weekday"] = [names[d] for d in summary["dow"]]
    return summary[["weekday", "count", "mean"]].rename(columns={
        "count": "n_days", "mean": "relative_volume"
    })


def autocorrelation(prices: pd.DataFrame, max_lag: int = 40) -> pd.DataFrame:
    log_volume = np.log(prices["Volume"].astype(float))
    return pd.DataFrame({
        "lag": range(1, max_lag + 1),
        "autocorrelation": [log_volume.autocorr(lag) for lag in range(1, max_lag + 1)],
    })


def main() -> int:
    args = cli.base_parser("Validate the raw data and tabulate descriptive statistics.")
    cfg = cli.setup(args.parse_args())
    tables = cli.results_dir(cfg)

    prices = load_prices(cfg["paths"]["raw_csv"])
    log.info("validated %d sessions, %s to %s", len(prices),
             prices.index[0].date(), prices.index[-1].date())

    yearly = describe_by_year(prices).reset_index()
    results.write(tables, "data_summary.csv", yearly)
    log.info("volume level drifts from %.2fbn (2000) to %.2fbn (2018)",
             yearly.loc[yearly.year == 2000, "mean"].iloc[0] / 1e9,
             yearly.loc[yearly.year == 2018, "mean"].iloc[0] / 1e9)

    events = event_profile(prices)
    results.write(tables, "event_profile.csv", events)
    log.info("half-day relative volume: %.2f",
             float(events.loc[events.event == "half_day", "relative_volume"].iloc[0]))

    results.write(tables, "weekday_profile.csv", weekday_profile(prices))

    acf = autocorrelation(prices)
    results.write(tables, "log_volume_acf.csv", acf)
    log.info("log-volume autocorrelation: lag1=%.3f lag22=%.3f",
             float(acf.loc[acf.lag == 1, "autocorrelation"].iloc[0]),
             float(acf.loc[acf.lag == 22, "autocorrelation"].iloc[0]))

    log.info("wrote descriptive tables to %s", tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
