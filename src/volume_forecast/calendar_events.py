from __future__ import annotations

import numpy as np
import pandas as pd

FRIDAY = 4
WITCHING_MONTHS = (3, 6, 9, 12)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (weekday - first.dayofweek) % 7
    return first + pd.Timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    last = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.dayofweek - weekday) % 7)


def opex_dates(years: range | list[int]) -> set[pd.Timestamp]:
    return {_nth_weekday(y, m, FRIDAY, 3) for y in years for m in range(1, 13)}


def triple_witching_dates(years: range | list[int]) -> set[pd.Timestamp]:
    return {_nth_weekday(y, m, FRIDAY, 3) for y in years for m in WITCHING_MONTHS}


def russell_recon_dates(years: range | list[int]) -> set[pd.Timestamp]:
    return {_last_weekday(y, 6, FRIDAY) for y in years}


def _observed_holiday(day: pd.Timestamp) -> pd.Timestamp:
    if day.dayofweek == 5:
        return day - pd.Timedelta(days=1)
    if day.dayofweek == 6:
        return day + pd.Timedelta(days=1)
    return day


def early_close_dates(years: range | list[int]) -> set[pd.Timestamp]:
    days: set[pd.Timestamp] = set()
    for year in years:
        thanksgiving = _nth_weekday(year, 11, 3, 4)
        days.add(thanksgiving + pd.Timedelta(days=1))

        july4 = _observed_holiday(pd.Timestamp(year=year, month=7, day=4))
        july3 = july4 - pd.Timedelta(days=1)
        if july3.dayofweek < 5:
            days.add(july3)

        christmas = _observed_holiday(pd.Timestamp(year=year, month=12, day=25))
        eve = christmas - pd.Timedelta(days=1)
        if eve.dayofweek < 5:
            days.add(eve)
    return days


def is_earnings_season(index: pd.DatetimeIndex) -> pd.Series:
    month, day = index.month, index.day
    first_month = pd.Index(month).isin((1, 4, 7, 10)) & (day >= 12)
    second_month = pd.Index(month).isin((2, 5, 8, 11)) & (day <= 15)
    return pd.Series((first_month | second_month).astype(int), index=index)


def is_before_holiday(index: pd.DatetimeIndex) -> pd.Series:
    import pandas_market_calendars as mcal

    nyse = mcal.get_calendar("NYSE")
    sessions = nyse.valid_days(
        start_date=index.min(), end_date=index.max() + pd.Timedelta(days=45)
    ).tz_localize(None).normalize()
    positions = sessions.searchsorted(index, side="right")
    next_session = sessions[np.minimum(positions, len(sessions) - 1)]
    gap = (next_session - index).days
    normal = np.where(index.dayofweek == 4, 3, 1)
    return pd.Series((gap > normal).astype(int), index=index)


def is_holiday_week(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(((index.month == 12) & (index.day >= 24)).astype(int), index=index)


FOMC_ANNOUNCEMENT_DAYS: tuple[str, ...] = (
    "2000-02-02", "2000-03-21", "2000-05-16", "2000-06-28", "2000-08-22",
    "2000-10-03", "2000-11-15", "2000-12-19",
    "2001-01-31", "2001-03-20", "2001-05-15", "2001-06-27", "2001-08-21",
    "2001-10-02", "2001-11-06", "2001-12-11",
    "2002-01-30", "2002-03-19", "2002-05-07", "2002-06-26", "2002-08-13",
    "2002-09-24", "2002-11-06", "2002-12-10",
    "2003-01-29", "2003-03-18", "2003-05-06", "2003-06-25", "2003-08-12",
    "2003-09-16", "2003-10-28", "2003-12-09",
    "2004-01-28", "2004-03-16", "2004-05-04", "2004-06-30", "2004-08-10",
    "2004-09-21", "2004-11-10", "2004-12-14",
    "2005-02-02", "2005-03-22", "2005-05-03", "2005-06-30", "2005-08-09",
    "2005-09-20", "2005-11-01", "2005-12-13",
    "2006-01-31", "2006-03-28", "2006-05-10", "2006-06-29", "2006-08-08",
    "2006-09-20", "2006-10-25", "2006-12-12",
    "2007-01-31", "2007-03-21", "2007-05-09", "2007-06-28", "2007-08-07",
    "2007-09-18", "2007-10-31", "2007-12-11",
    "2008-01-30", "2008-03-18", "2008-04-30", "2008-06-25", "2008-08-05",
    "2008-09-16", "2008-10-29", "2008-12-16",
    "2009-01-28", "2009-03-18", "2009-04-29", "2009-06-24", "2009-08-12",
    "2009-09-23", "2009-11-04", "2009-12-16",
    "2010-01-27", "2010-03-16", "2010-04-28", "2010-06-23", "2010-08-10",
    "2010-09-21", "2010-11-03", "2010-12-14",
    "2011-01-26", "2011-03-15", "2011-04-27", "2011-06-22", "2011-08-09",
    "2011-09-21", "2011-11-02", "2011-12-13",
    "2012-01-25", "2012-03-13", "2012-04-25", "2012-06-20", "2012-08-01",
    "2012-09-13", "2012-10-24", "2012-12-12",
    "2013-01-30", "2013-03-20", "2013-05-01", "2013-06-19", "2013-07-31",
    "2013-09-18", "2013-10-30", "2013-12-18",
    "2014-01-29", "2014-03-19", "2014-04-30", "2014-06-18", "2014-07-30",
    "2014-09-17", "2014-10-29", "2014-12-17",
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17", "2015-07-29",
    "2015-09-17", "2015-10-28", "2015-12-16",
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27",
    "2016-09-21", "2016-11-02", "2016-12-14",
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26",
    "2017-09-20", "2017-11-01", "2017-12-13",
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01",
    "2018-09-26", "2018-11-08", "2018-12-19",
)


def fomc_dates() -> set[pd.Timestamp]:
    return {pd.Timestamp(d) for d in FOMC_ANNOUNCEMENT_DAYS}


def build_calendar(index: pd.DatetimeIndex, *, include_fomc: bool = True) -> pd.DataFrame:
    years = sorted({int(y) for y in index.year})
    opex = opex_dates(years)
    witching = triple_witching_dates(years)
    russell = russell_recon_dates(years)
    early = early_close_dates(years)

    cal = pd.DataFrame(index=index)
    cal.index.name = "Date"

    cal["gap_days"] = index.to_series().diff().dt.days.fillna(1).astype(int)
    cal["is_after_holiday"] = (cal["gap_days"] > 3).astype(int)
    cal["is_long_weekend"] = (cal["gap_days"] == 4).astype(int)

    cal["dow"] = index.dayofweek
    cal["month"] = index.month

    period = index.to_period("M")
    is_last = pd.Series(period, index=index).ne(pd.Series(period, index=index).shift(-1))
    is_first = pd.Series(period, index=index).ne(pd.Series(period, index=index).shift(1))
    cal["is_month_end"] = is_last.astype(int).to_numpy()
    cal["is_month_start"] = is_first.astype(int).to_numpy()
    cal["is_quarter_end"] = (is_last.to_numpy() & index.month.isin((3, 6, 9, 12))).astype(int)
    cal["is_year_end"] = (is_last.to_numpy() & (index.month == 12)).astype(int)

    session_no = pd.Series(1, index=index).groupby(period).cumsum()
    per_month = pd.Series(1, index=index).groupby(period).transform("sum")
    cal["days_to_month_end"] = (per_month - session_no).clip(upper=10).to_numpy()

    cal["is_opex"] = index.isin(opex).astype(int)
    cal["is_triple_witching"] = index.isin(witching).astype(int)
    cal["is_russell_recon"] = index.isin(russell).astype(int)
    cal["is_half_day"] = index.isin(early).astype(int)
    cal["is_msci_review"] = (is_last.to_numpy() & index.month.isin((5, 11))).astype(int)
    cal["is_earnings_season"] = is_earnings_season(index).to_numpy()
    cal["is_holiday_week"] = is_holiday_week(index).to_numpy()
    cal["is_before_holiday"] = is_before_holiday(index).to_numpy()
    if include_fomc:
        cal["is_fomc"] = index.isin(fomc_dates()).astype(int)
    return cal
