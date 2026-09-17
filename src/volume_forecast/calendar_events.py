"""Scheduled market events, derived from rules rather than looked up.

Volume is not driven by price alone: a handful of dates each year mechanically
pull enormous size into the close. Index-option and futures expiries, the annual
Russell reconstitution, month- and quarter-end rebalancing, the half-sessions
around Thanksgiving and Christmas. Every one of them is known years ahead, which
makes them legitimate predictors of *tomorrow* (see `features.build_features`).

Almost everything here is computed from a rule — "third Friday", "last Friday of
June" — so the calendar extends to any date range without a data file. FOMC
announcement days are the exception and are tabulated below.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FRIDAY = 4
# Index futures, index options and single-stock futures all expire together in
# these months, which is what makes the March/June/September/December expiry
# ("triple witching") so much heavier than an ordinary monthly one.
WITCHING_MONTHS = (3, 6, 9, 12)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    """The n-th given weekday of a month, e.g. the third Friday (n=3)."""
    first = pd.Timestamp(year=year, month=month, day=1)
    # Days to walk forward from the 1st to reach the first such weekday; the
    # modulo keeps it in [0, 6] whichever weekday the month happens to start on.
    offset = (weekday - first.dayofweek) % 7
    return first + pd.Timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    """The last given weekday of a month, counting back from the month end."""
    last = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.dayofweek - weekday) % 7)


def opex_dates(years: range | list[int]) -> set[pd.Timestamp]:
    """Monthly equity-option expiry: the third Friday of every month."""
    return {_nth_weekday(y, m, FRIDAY, 3) for y in years for m in range(1, 13)}


def triple_witching_dates(years: range | list[int]) -> set[pd.Timestamp]:
    """Quarterly triple witching — a strict subset of the monthly expiries."""
    return {_nth_weekday(y, m, FRIDAY, 3) for y in years for m in WITCHING_MONTHS}


def russell_recon_dates(years: range | list[int]) -> set[pd.Timestamp]:
    """Russell index reconstitution: the last Friday in June.

    Index funds rebalance into the close on this one session, which is reliably
    among the highest-volume days of the year.
    """
    return {_last_weekday(y, 6, FRIDAY) for y in years}


def _observed_holiday(day: pd.Timestamp) -> pd.Timestamp:
    """Shift a fixed-date holiday to the weekday the exchange actually observes.

    A Saturday holiday is taken on the Friday before, a Sunday one on the Monday
    after — the rule that decides which session is the shortened one.
    """
    if day.dayofweek == 5:
        return day - pd.Timedelta(days=1)
    if day.dayofweek == 6:
        return day + pd.Timedelta(days=1)
    return day


def early_close_dates(years: range | list[int]) -> set[pd.Timestamp]:
    """The 1pm half-sessions: Black Friday, July 3rd and Christmas Eve.

    Three fewer trading hours means structurally lower volume, so these are
    flagged rather than left to look like unexplained quiet days.
    """
    days: set[pd.Timestamp] = set()
    for year in years:
        # Thanksgiving is the fourth Thursday (weekday 3) of November; the half
        # day is the Friday after it, which is always a weekday.
        thanksgiving = _nth_weekday(year, 11, 3, 4)
        days.add(thanksgiving + pd.Timedelta(days=1))

        july4 = _observed_holiday(pd.Timestamp(year=year, month=7, day=4))
        july3 = july4 - pd.Timedelta(days=1)
        # The day before the observed holiday can land on a weekend, in which
        # case there is no session to shorten.
        if july3.dayofweek < 5:
            days.add(july3)

        christmas = _observed_holiday(pd.Timestamp(year=year, month=12, day=25))
        eve = christmas - pd.Timedelta(days=1)
        if eve.dayofweek < 5:
            days.add(eve)
    return days


def is_earnings_season(index: pd.DatetimeIndex) -> pd.Series:
    """Rough flag for the weeks when S&P 500 reporting is concentrated.

    Reporting runs from roughly the middle of January, April, July and October
    into the middle of the month after. Approximating it with calendar bounds
    avoids needing a per-company earnings file for a diffuse, seasonal effect.
    """
    month, day = index.month, index.day
    first_month = pd.Index(month).isin((1, 4, 7, 10)) & (day >= 12)
    second_month = pd.Index(month).isin((2, 5, 8, 11)) & (day <= 15)
    return pd.Series((first_month | second_month).astype(int), index=index)


def is_before_holiday(index: pd.DatetimeIndex) -> pd.Series:
    """Flag sessions whose *next* session is further away than a weekend.

    Trading thins out ahead of a long break, so what matters is the gap forward,
    not the gap back. This is the one rule that needs the real exchange
    calendar: an unscheduled closure has no formula.
    """
    # Imported here rather than at module scope so the rest of the calendar —
    # and the tests that only touch the rule-based dates — do not require the
    # exchange-calendar dependency.
    import pandas_market_calendars as mcal

    nyse = mcal.get_calendar("NYSE")
    # The look-ahead buffer guarantees the final rows of `index` still have a
    # following session to measure against; 45 days clears any US market break.
    sessions = nyse.valid_days(
        start_date=index.min(), end_date=index.max() + pd.Timedelta(days=45)
    ).tz_localize(None).normalize()
    # side="right" so a date that is itself a session finds the one after it.
    positions = sessions.searchsorted(index, side="right")
    next_session = sessions[np.minimum(positions, len(sessions) - 1)]
    gap = (next_session - index).days
    # What "normal" means depends on the weekday: a Friday is followed by the
    # weekend, so only a gap of more than three days signals a holiday.
    normal = np.where(index.dayofweek == 4, 3, 1)
    return pd.Series((gap > normal).astype(int), index=index)


def is_holiday_week(index: pd.DatetimeIndex) -> pd.Series:
    """The stretch between Christmas Eve and New Year, reliably the year's quietest."""
    return pd.Series(((index.month == 12) & (index.day >= 24)).astype(int), index=index)


# Tabulated because there is no rule: the FOMC meets eight times a year on dates
# the Fed sets meeting by meeting. Announcement days only — the second day of a
# two-day meeting, when the statement lands and the volume with it.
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
    """The tabulated announcement days as timestamps, for index membership tests."""
    return {pd.Timestamp(d) for d in FOMC_ANNOUNCEMENT_DAYS}


def build_calendar(index: pd.DatetimeIndex, *, include_fomc: bool = True) -> pd.DataFrame:
    """One row per trading session, one column per calendar property.

    Returns same-day flags only. Shifting them onto the rows that can use them
    is `features.build_features`'s job, which keeps the timing convention in a
    single place.
    """
    years = sorted({int(y) for y in index.year})
    opex = opex_dates(years)
    witching = triple_witching_dates(years)
    russell = russell_recon_dates(years)
    early = early_close_dates(years)

    cal = pd.DataFrame(index=index)
    cal.index.name = "Date"

    # Calendar days since the previous session. The first row has no predecessor
    # and is called an ordinary one-day gap.
    cal["gap_days"] = index.to_series().diff().dt.days.fillna(1).astype(int)
    # More than a weekend behind us means a holiday just ended; exactly four
    # days is the Friday-to-Tuesday shape of a Monday public holiday.
    cal["is_after_holiday"] = (cal["gap_days"] > 3).astype(int)
    cal["is_long_weekend"] = (cal["gap_days"] == 4).astype(int)

    cal["dow"] = index.dayofweek
    cal["month"] = index.month

    # Month boundaries are defined by the *session* index, not the calendar:
    # the last trading day of a month that ends on a Sunday is that Friday, and
    # that Friday is when the rebalancing flow actually prints.
    period = index.to_period("M")
    is_last = pd.Series(period, index=index).ne(pd.Series(period, index=index).shift(-1))
    is_first = pd.Series(period, index=index).ne(pd.Series(period, index=index).shift(1))
    cal["is_month_end"] = is_last.astype(int).to_numpy()
    cal["is_month_start"] = is_first.astype(int).to_numpy()
    cal["is_quarter_end"] = (is_last.to_numpy() & index.month.isin((3, 6, 9, 12))).astype(int)
    cal["is_year_end"] = (is_last.to_numpy() & (index.month == 12)).astype(int)

    # Sessions remaining in the month, as a countdown into the rebalancing
    # window. Clipped at 10 because the effect is confined to the last week or
    # two — beyond that the raw count would only encode month length.
    session_no = pd.Series(1, index=index).groupby(period).cumsum()
    per_month = pd.Series(1, index=index).groupby(period).transform("sum")
    cal["days_to_month_end"] = (per_month - session_no).clip(upper=10).to_numpy()

    cal["is_opex"] = index.isin(opex).astype(int)
    cal["is_triple_witching"] = index.isin(witching).astype(int)
    cal["is_russell_recon"] = index.isin(russell).astype(int)
    cal["is_half_day"] = index.isin(early).astype(int)
    # MSCI's semi-annual index reviews take effect at the May and November
    # month-end closes, approximated here by the last session of those months.
    cal["is_msci_review"] = (is_last.to_numpy() & index.month.isin((5, 11))).astype(int)
    cal["is_earnings_season"] = is_earnings_season(index).to_numpy()
    cal["is_holiday_week"] = is_holiday_week(index).to_numpy()
    cal["is_before_holiday"] = is_before_holiday(index).to_numpy()
    # Optional so the feature build can be reproduced without the hard-coded
    # table — the one part of this module that would go stale past 2018.
    if include_fomc:
        cal["is_fomc"] = index.isin(fomc_dates()).astype(int)
    return cal
