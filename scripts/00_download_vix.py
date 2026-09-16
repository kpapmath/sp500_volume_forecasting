#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import cli  # noqa: E402

log = logging.getLogger("download")

TICKER = "^VIX"
COLUMNS = ("Open", "High", "Low", "Close")


def download(start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frame = yf.download(TICKER, start=start, end=end_exclusive, interval="1d",
                        auto_adjust=False, progress=False, multi_level_index=False)
    if frame.empty:
        raise RuntimeError(f"Yahoo Finance returned no rows for {TICKER}")
    frame = frame[list(COLUMNS)].copy()
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    frame.index.name = "Date"
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    return frame.loc[start:end]


def main() -> int:
    parser = cli.base_parser("Download daily CBOE VIX history into data/.")
    parser.add_argument("--start", default="1999-12-01")
    parser.add_argument("--end", default="2018-12-31")
    args = parser.parse_args()
    cfg = cli.setup(args)

    target = cli.resolve(cfg["paths"]["vix_csv"])
    target.parent.mkdir(parents=True, exist_ok=True)

    frame = download(args.start, args.end)
    frame.to_csv(target, float_format="%.6f")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()

    provenance = {
        "file": target.name,
        "source": "Yahoo Finance via yfinance",
        "ticker": TICKER,
        "interval": "1d",
        "requested_range": [args.start, args.end],
        "first_date": str(frame.index[0].date()),
        "last_date": str(frame.index[-1].date()),
        "rows": int(len(frame)),
        "columns": list(COLUMNS),
        "downloaded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": digest,
    }
    target.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2))
    log.info("wrote %d rows (%s to %s) to %s", len(frame), provenance["first_date"],
             provenance["last_date"], target)
    log.info("sha256 %s", digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
