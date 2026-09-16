from __future__ import annotations

import pandas as pd
import pytest

from volume_forecast.calendar_events import (
    FOMC_ANNOUNCEMENT_DAYS,
    FRIDAY,
    WITCHING_MONTHS,
    _last_weekday,
    _nth_weekday,
    _observed_holiday,
    build_calendar,
    early_close_dates,
    fomc_dates,
    is_before_holiday,
    is_earnings_season,
    is_holiday_week,
    opex_dates,
    russell_recon_dates,
    triple_witching_dates,
)

YEARS = list(range(2010, 2019))


@pytest.fixture(scope="module")
def sessions() -> pd.DatetimeIndex:
    """NYSE sessions over the modelled sample, from the market calendar."""
    mcal = pytest.importorskip("pandas_market_calendars")
    days = mcal.get_calendar("NYSE").valid_days("2013-01-01", "2016-12-31")
    return pd.DatetimeIndex(days.tz_localize(None).normalize())


@pytest.fixture(scope="module")
def calendar(sessions) -> pd.DataFrame:
    return build_calendar(sessions)


class TestNthWeekday:
    def test_third_friday_of_march_2024(self):
        assert _nth_weekday(2024, 3, FRIDAY, 3) == pd.Timestamp("2024-03-15")

    def test_first_weekday_when_the_month_starts_on_it(self):
        # 2024-03-01 is itself a Friday.
        assert _nth_weekday(2024, 3, FRIDAY, 1) == pd.Timestamp("2024-03-01")

    def test_fourth_thursday_of_november_2014_is_thanksgiving(self):
        assert _nth_weekday(2014, 11, 3, 4) == pd.Timestamp("2014-11-27")

    @pytest.mark.parametrize("year", YEARS)
    @pytest.mark.parametrize("month", range(1, 13))
    def test_result_always_falls_on_the_requested_weekday(self, year, month):
        assert _nth_weekday(year, month, FRIDAY, 3).dayofweek == FRIDAY

    @pytest.mark.parametrize("year", YEARS)
    def test_third_occurrence_lands_between_the_15th_and_21st(self, year):
        assert 15 <= _nth_weekday(year, 6, FRIDAY, 3).day <= 21


class TestLastWeekday:
    def test_last_friday_of_june_2024(self):
        assert _last_weekday(2024, 6, FRIDAY) == pd.Timestamp("2024-06-28")

    def test_month_ending_on_the_weekday_returns_that_day(self):
        # 2014-01-31 is a Friday.
        assert _last_weekday(2014, 1, FRIDAY) == pd.Timestamp("2014-01-31")

    @pytest.mark.parametrize("year", YEARS)
    def test_result_is_in_the_requested_month_and_weekday(self, year):
        day = _last_weekday(year, 6, FRIDAY)
        assert day.month == 6 and day.dayofweek == FRIDAY
        assert day.day >= 24


class TestExpiryDates:
    def test_opex_has_twelve_dates_a_year(self):
        assert len(opex_dates([2015])) == 12

    def test_every_opex_is_a_third_friday(self):
        for day in opex_dates(YEARS):
            assert day.dayofweek == FRIDAY
            assert 15 <= day.day <= 21

    def test_triple_witching_is_quarterly(self):
        witching = triple_witching_dates([2016])
        assert len(witching) == 4
        assert {d.month for d in witching} == set(WITCHING_MONTHS)

    def test_triple_witching_is_a_subset_of_opex(self):
        assert triple_witching_dates(YEARS) <= opex_dates(YEARS)

    def test_russell_recon_is_one_june_friday_a_year(self):
        recon = russell_recon_dates(YEARS)
        assert len(recon) == len(YEARS)
        assert all(d.month == 6 and d.dayofweek == FRIDAY for d in recon)

    def test_russell_recon_2016(self):
        assert russell_recon_dates([2016]) == {pd.Timestamp("2016-06-24")}

    def test_a_range_of_years_is_accepted(self):
        assert opex_dates(range(2015, 2017)) == opex_dates([2015, 2016])


class TestObservedHoliday:
    def test_saturday_moves_back_to_friday(self):
        assert _observed_holiday(pd.Timestamp("2015-07-04")) == pd.Timestamp("2015-07-03")

    def test_sunday_moves_forward_to_monday(self):
        assert _observed_holiday(pd.Timestamp("2010-07-04")) == pd.Timestamp("2010-07-05")

    def test_weekdays_are_unchanged(self):
        assert _observed_holiday(pd.Timestamp("2014-07-04")) == pd.Timestamp("2014-07-04")


class TestEarlyCloseDates:
    def test_day_after_thanksgiving_is_always_included(self):
        assert pd.Timestamp("2014-11-28") in early_close_dates([2014])

    def test_july_third_is_included_when_it_is_a_weekday(self):
        # 2014-07-04 is a Friday, so 07-03 is a Thursday half day.
        assert pd.Timestamp("2014-07-03") in early_close_dates([2014])

    def test_july_third_is_skipped_when_it_falls_at_the_weekend(self):
        # 2010-07-04 is a Sunday; the day before the observed Monday holiday is
        # itself a Sunday, so there is no half session.
        assert pd.Timestamp("2010-07-04") not in early_close_dates([2010])
        assert pd.Timestamp("2010-07-03") not in early_close_dates([2010])

    def test_christmas_eve_is_included_when_it_is_a_weekday(self):
        assert pd.Timestamp("2014-12-24") in early_close_dates([2014])

    def test_christmas_eve_follows_the_observed_holiday(self):
        # Christmas 2010 is a Saturday, observed Friday 12-24, so the half day
        # is Thursday 12-23.
        assert pd.Timestamp("2010-12-23") in early_close_dates([2010])

    def test_at_most_three_half_days_a_year(self):
        for year in YEARS:
            assert 1 <= len(early_close_dates([year])) <= 3

    def test_years_accumulate(self):
        assert early_close_dates([2014, 2015]) == (
            early_close_dates([2014]) | early_close_dates([2015])
        )


class TestSeasonalFlags:
    def test_earnings_season_starts_mid_january(self):
        index = pd.DatetimeIndex(["2015-01-11", "2015-01-12", "2015-01-20"])
        assert is_earnings_season(index).tolist() == [0, 1, 1]

    def test_earnings_season_ends_mid_february(self):
        index = pd.DatetimeIndex(["2015-02-15", "2015-02-16"])
        assert is_earnings_season(index).tolist() == [1, 0]

    def test_quiet_months_are_zero(self):
        index = pd.DatetimeIndex(["2015-03-15", "2015-06-15", "2015-09-15", "2015-12-15"])
        assert is_earnings_season(index).tolist() == [0, 0, 0, 0]

    def test_all_four_reporting_quarters_are_covered(self):
        index = pd.DatetimeIndex(["2015-01-20", "2015-04-20", "2015-07-20", "2015-10-20"])
        assert is_earnings_season(index).tolist() == [1, 1, 1, 1]

    def test_holiday_week_is_the_end_of_december(self):
        index = pd.DatetimeIndex(["2015-12-23", "2015-12-24", "2015-12-31", "2016-01-04"])
        assert is_holiday_week(index).tolist() == [0, 1, 1, 0]

    def test_flags_preserve_the_index(self):
        index = pd.DatetimeIndex(["2015-01-20", "2015-12-28"])
        assert is_earnings_season(index).index.equals(index)
        assert is_holiday_week(index).index.equals(index)


class TestIsBeforeHoliday:
    def test_session_before_independence_day_is_flagged(self, sessions):
        flags = is_before_holiday(sessions)
        # 2014-07-03 is followed by the 4th of July holiday and a weekend.
        assert flags.loc[pd.Timestamp("2014-07-03")] == 1

    def test_an_ordinary_midweek_session_is_not_flagged(self, sessions):
        assert is_before_holiday(sessions).loc[pd.Timestamp("2014-06-11")] == 0

    def test_an_ordinary_friday_is_not_flagged(self, sessions):
        # A three-day gap into Monday is normal for a Friday.
        assert is_before_holiday(sessions).loc[pd.Timestamp("2014-06-13")] == 0

    def test_friday_before_a_monday_holiday_is_flagged(self, sessions):
        # Memorial Day 2014 fell on Monday 2014-05-26.
        assert is_before_holiday(sessions).loc[pd.Timestamp("2014-05-23")] == 1

    def test_flags_are_binary_and_rare(self, sessions):
        flags = is_before_holiday(sessions)
        assert set(flags.unique()) <= {0, 1}
        assert 0 < flags.sum() < 0.05 * len(flags)


class TestFomcDates:
    def test_every_listed_day_parses(self):
        assert len(fomc_dates()) == len(set(FOMC_ANNOUNCEMENT_DAYS))

    def test_eight_meetings_a_year_over_the_sample(self):
        by_year = pd.Series([d.year for d in fomc_dates()]).value_counts()
        assert set(by_year.unique()) == {8}

    def test_covers_the_modelled_period(self):
        years = {d.year for d in fomc_dates()}
        assert years == set(range(2000, 2019))

    def test_announcements_are_weekdays(self):
        assert all(d.dayofweek < 5 for d in fomc_dates())

    def test_the_list_is_sorted_and_unique(self):
        parsed = [pd.Timestamp(d) for d in FOMC_ANNOUNCEMENT_DAYS]
        assert parsed == sorted(parsed)
        assert len(parsed) == len(set(parsed))


class TestBuildCalendar:
    def test_index_is_preserved(self, calendar, sessions):
        assert calendar.index.equals(sessions)
        assert calendar.index.name == "Date"

    def test_expected_columns_are_present(self, calendar):
        expected = {
            "gap_days", "is_after_holiday", "is_long_weekend", "dow", "month",
            "is_month_end", "is_month_start", "is_quarter_end", "is_year_end",
            "days_to_month_end", "is_opex", "is_triple_witching", "is_russell_recon",
            "is_half_day", "is_msci_review", "is_earnings_season", "is_holiday_week",
            "is_before_holiday", "is_fomc",
        }
        assert expected <= set(calendar.columns)

    def test_no_missing_values(self, calendar):
        assert not calendar.isna().any().any()

    def test_first_gap_defaults_to_one_day(self, calendar):
        assert calendar["gap_days"].iloc[0] == 1

    def test_gap_days_match_the_index_spacing(self, calendar, sessions):
        assert calendar["gap_days"].iloc[5] == (sessions[5] - sessions[4]).days

    def test_long_weekend_means_a_four_day_gap(self, calendar):
        assert (calendar.loc[calendar["is_long_weekend"] == 1, "gap_days"] == 4).all()

    def test_after_holiday_means_a_gap_of_more_than_three_days(self, calendar):
        assert (calendar.loc[calendar["is_after_holiday"] == 1, "gap_days"] > 3).all()

    def test_dow_and_month_come_from_the_index(self, calendar, sessions):
        assert calendar["dow"].tolist() == list(sessions.dayofweek)
        assert calendar["month"].tolist() == list(sessions.month)

    def test_one_month_end_per_month(self, calendar, sessions):
        assert calendar["is_month_end"].sum() == len(set(zip(
            sessions.year, sessions.month, strict=True
        )))

    def test_month_start_and_month_end_counts_agree(self, calendar):
        assert calendar["is_month_start"].sum() == calendar["is_month_end"].sum()

    def test_the_last_session_of_the_sample_is_a_month_end(self, calendar):
        assert calendar["is_month_end"].iloc[-1] == 1

    def test_quarter_end_is_a_month_end_in_a_quarter_month(self, calendar):
        rows = calendar[calendar["is_quarter_end"] == 1]
        assert (rows["is_month_end"] == 1).all()
        assert set(rows["month"]) <= set(WITCHING_MONTHS)

    def test_year_end_is_one_session_per_year(self, calendar, sessions):
        assert calendar["is_year_end"].sum() == len(set(sessions.year))

    def test_msci_review_is_a_may_or_november_month_end(self, calendar):
        rows = calendar[calendar["is_msci_review"] == 1]
        assert set(rows["month"]) == {5, 11}
        assert (rows["is_month_end"] == 1).all()

    def test_days_to_month_end_is_zero_on_the_last_session(self, calendar):
        last = calendar["is_month_end"] == 1
        assert (calendar.loc[last, "days_to_month_end"] == 0).all()

    def test_days_to_month_end_is_capped_at_ten(self, calendar):
        assert calendar["days_to_month_end"].max() == 10
        assert calendar["days_to_month_end"].min() == 0

    def test_days_to_month_end_decreases_within_a_month(self, calendar):
        march = calendar.loc["2015-03"]
        assert march["days_to_month_end"].is_monotonic_decreasing

    def test_opex_flag_matches_the_expiry_calendar(self, calendar, sessions):
        expected = opex_dates(sorted(set(sessions.year)))
        flagged = set(calendar.index[calendar["is_opex"] == 1])
        assert flagged <= expected
        assert len(flagged) >= 40  # four years of monthly expiries, minus holidays

    def test_triple_witching_days_are_also_opex_days(self, calendar):
        witching = calendar["is_triple_witching"] == 1
        assert (calendar.loc[witching, "is_opex"] == 1).all()

    def test_half_days_are_flagged(self, calendar):
        assert calendar.loc[pd.Timestamp("2014-11-28"), "is_half_day"] == 1

    def test_fomc_days_are_flagged(self, calendar):
        assert calendar.loc[pd.Timestamp("2014-03-19"), "is_fomc"] == 1
        assert calendar["is_fomc"].sum() == 32  # eight meetings in each of four years

    def test_fomc_can_be_switched_off(self, sessions):
        assert "is_fomc" not in build_calendar(sessions, include_fomc=False).columns

    def test_every_flag_is_binary(self, calendar):
        flags = [c for c in calendar.columns if c.startswith("is_")]
        for flag in flags:
            assert set(calendar[flag].unique()) <= {0, 1}, flag

    def test_flags_are_integer_typed(self, calendar):
        for column in [c for c in calendar.columns if c.startswith("is_")]:
            assert calendar[column].dtype.kind == "i", column

    def test_a_single_session_calendar_works(self):
        index = pd.DatetimeIndex(["2015-06-19"])
        one = build_calendar(index)
        assert len(one) == 1
        assert one["is_triple_witching"].iloc[0] == 1
        assert one["is_month_end"].iloc[0] == 1  # the only session of its month
