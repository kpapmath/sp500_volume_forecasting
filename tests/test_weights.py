from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volume_forecast.weights import TRADING_DAYS_PER_YEAR, recency_weights


@pytest.fixture
def dates() -> pd.Series:
    return pd.Series(pd.bdate_range("2015-01-01", periods=400))


class TestRecencyWeights:
    def test_none_halflife_gives_flat_weights(self, dates):
        weights = recency_weights(dates, None)
        assert weights.shape == (len(dates),)
        assert np.all(weights == 1.0)

    def test_empty_input_gives_empty_output(self):
        assert recency_weights(pd.Series([], dtype="datetime64[ns]"), 4.0).shape == (0,)

    def test_empty_input_with_no_halflife_gives_empty_output(self):
        assert recency_weights(pd.Series([], dtype="datetime64[ns]"), None).shape == (0,)

    def test_weights_average_to_one(self, dates):
        assert recency_weights(dates, 2.0).mean() == pytest.approx(1.0)

    def test_weights_increase_towards_the_present(self, dates):
        weights = recency_weights(dates, 1.0)
        assert np.all(np.diff(weights) >= 0)
        assert weights[-1] > weights[0]

    def test_one_halflife_back_halves_the_weight(self):
        dates = pd.Series([pd.Timestamp("2018-01-01"), pd.Timestamp("2020-01-01")])
        weights = recency_weights(dates, 2.0)
        # 2018-01-01 is 730/365.25 = 1.9986 halflives-of-one-year... use the exact age.
        age = (dates.iloc[1] - dates.iloc[0]).days / 365.25
        assert weights[0] / weights[1] == pytest.approx(0.5 ** (age / 2.0))

    def test_exact_halflife_ratio(self):
        # 365.25 days apart is exactly one year; a one-year halflife halves it.
        dates = pd.Series([pd.Timestamp("2019-01-01"), pd.Timestamp("2019-01-01")
                           + pd.Timedelta(days=365)])
        weights = recency_weights(dates, 365.0 / 365.25)
        assert weights[0] / weights[1] == pytest.approx(0.5)

    def test_most_recent_date_has_weight_above_one(self, dates):
        # Normalised to mean one, so the newest point must sit above the average.
        assert recency_weights(dates, 1.0)[-1] > 1.0

    def test_shorter_halflife_concentrates_more_mass_on_recent_data(self, dates):
        fast = recency_weights(dates, 0.5)
        slow = recency_weights(dates, 5.0)
        assert fast[-1] > slow[-1]
        assert fast[0] < slow[0]

    def test_long_halflife_approaches_flat_weights(self, dates):
        assert recency_weights(dates, 10_000.0) == pytest.approx(np.ones(len(dates)), abs=1e-3)

    def test_accepts_a_datetime_index(self, dates):
        from_index = recency_weights(pd.DatetimeIndex(dates), 3.0)
        assert from_index == pytest.approx(recency_weights(dates, 3.0))

    def test_accepts_strings(self):
        weights = recency_weights(pd.Series(["2020-01-01", "2021-01-01"]), 1.0)
        assert weights[1] > weights[0]

    def test_ignores_the_series_index(self, dates):
        shuffled_index = dates.copy()
        shuffled_index.index = range(1000, 1000 + len(dates))
        assert recency_weights(shuffled_index, 2.0) == pytest.approx(
            recency_weights(dates, 2.0)
        )

    def test_identical_dates_give_flat_weights(self):
        dates = pd.Series([pd.Timestamp("2020-06-01")] * 5)
        assert recency_weights(dates, 1.0) == pytest.approx(np.ones(5))

    def test_weights_are_positive_and_finite(self, dates):
        weights = recency_weights(dates, 0.25)
        assert np.all(weights > 0)
        assert np.all(np.isfinite(weights))

    def test_integer_halflife_is_accepted(self, dates):
        assert recency_weights(dates, 2) == pytest.approx(recency_weights(dates, 2.0))


def test_trading_days_constant():
    assert TRADING_DAYS_PER_YEAR == 252
