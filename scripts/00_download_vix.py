#!/usr/bin/env python3
"""Stage 0: fetch daily VIX history into ``data/`` with a provenance record.

The one input that is not supplied with the assignment, so it is pulled once
and committed rather than re-downloaded per run: Yahoo Finance can revise
history, and a silently changed input would invalidate every result beside it.
The sidecar JSON — range, row count, timestamp, SHA-256 — is what makes that
check possible after the fact.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

# Run as a script rather than an installed package, so `src` goes on the path
# before the project imports. Every stage starts this way.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volume_forecast import cli  # noqa: E402

log = logging.getLogger("download")

TICKER = "^VIX"
COLUMNS = ("Open", "High", "Low", "Close")


def download(start: str, end: str) -> pd.DataFrame:
    """Pull the VIX OHLC series for an inclusive date range, cleaned and sorted."""
    # Imported here so the dependency is only needed by the one stage that
    # reaches the network.
    import yfinance as yf

    # yfinance treats `end` as exclusive; the caller's range is inclusive.
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frame = yf.download(TICKER, start=start, end=end_exclusive, interval="1d",
                        auto_adjust=False, progress=False, multi_level_index=False)
    if frame.empty:
        raise RuntimeError(f"Yahoo Finance returned no rows for {TICKER}")
    frame = frame[list(COLUMNS)].copy()
    # Dropped to naive midnight timestamps so the index compares cleanly against
    # the price file's dates, which carry no timezone.
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    frame.index.name = "Date"
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    # Trimmed back to the requested end after the exclusive-bound workaround.
    return frame.loc[start:end]


def main() -> int:
    """Download the series, write the CSV, and record its provenance."""
    parser = cli.base_parser("Download daily CBOE VIX history into data/.")
    # Starts a month before the price sample so the rolling VIX features have
    # their warm-up window and the feature matrix loses no early rows to it.
    parser.add_argument("--start", default="1999-12-01")
    parser.add_argument("--end", default="2018-12-31")
    args = parser.parse_args()
    cfg = cli.setup(args)

    target = cli.resolve(cfg["paths"]["vix_csv"])
    target.parent.mkdir(parents=True, exist_ok=True)

    frame = download(args.start, args.end)
    frame.to_csv(target, float_format="%.6f")
    # Hashed from the written file, not the frame, so the digest describes
    # exactly the bytes a later run will read back.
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
