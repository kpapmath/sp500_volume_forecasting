from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volume_forecast.evaluate import (
    by_period,
    diebold_mariano,
    mae,
    mape,
    metric_table,
    r2,
    rmse,
    skill_score,
)


@pytest.fixture
def series():
    rng = np.random.default_rng(3)
    actual = np.exp(rng.normal(20.0, 0.3, 400))
    good = actual * np.exp(rng.normal(0.0, 0.05, 400))
    poor = actual * np.exp(rng.normal(0.0, 0.40, 400))
    return actual, good, poor


class TestR2:
    def test_perfect_forecast_scores_one(self):
        actual = np.array([1.0, 2.0, 3.0, 4.0])
        assert r2(actual, actual) == pytest.approx(1.0)

    def test_predicting_the_mean_scores_zero(self):
        actual = np.array([1.0, 2.0, 3.0, 10.0])
        assert r2(actual, np.full(4, actual.mean())) == pytest.approx(0.0)

    def test_a_bad_forecast_scores_below_zero(self):
        actual = np.array([1.0, 2.0, 3.0, 4.0])
        assert r2(actual, np.full(4, 100.0)) < 0.0

    def test_matches_the_closed_form(self):
        actual = np.array([2.0, 4.0, 6.0])
        predicted = np.array([1.0, 5.0, 6.0])
        expected = 1.0 - 2.0 / np.sum((actual - actual.mean()) ** 2)
        assert r2(actual, predicted) == pytest.approx(expected)

    def test_better_forecasts_score_higher(self, series):
        actual, good, poor = series
        assert r2(actual, good) > r2(actual, poor)

    def test_accepts_lists(self):
        assert r2([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)

    def test_constant_actuals_have_no_variance_to_explain(self):
        # ss_tot is a Python float, so the degenerate case surfaces as an error
        # rather than a silent nan.
        with pytest.raises(ZeroDivisionError):
            r2(np.ones(5), np.arange(5.0))


class TestPointMetrics:
    def test_rmse_is_zero_for_a_perfect_forecast(self):
        assert rmse(np.arange(5.0), np.arange(5.0)) == 0.0

    def test_rmse_matches_a_hand_computation(self):
        assert rmse([0.0, 0.0], [3.0, 4.0]) == pytest.approx(np.sqrt(12.5))

    def test_mae_matches_a_hand_computation(self):
        assert mae([1.0, 2.0], [3.0, 2.0]) == pytest.approx(1.0)

    def test_mae_never_exceeds_rmse(self, series):
        actual, good, _ = series
        assert mae(actual, good) <= rmse(actual, good) + 1e-9

    def test_mape_is_a_percentage(self):
        assert mape([100.0, 200.0], [110.0, 180.0]) == pytest.approx(10.0)

    def test_mape_is_zero_for_a_perfect_forecast(self):
        assert mape([5.0, 6.0], [5.0, 6.0]) == 0.0

    def test_all_metrics_return_plain_floats(self, series):
        actual, good, _ = series
        for value in (r2(actual, good), rmse(actual, good), mae(actual, good),
                      mape(actual, good)):
            assert isinstance(value, float)

    def test_errors_are_symmetric_in_sign(self):
        assert mae([1.0], [3.0]) == mae([3.0], [1.0])
        assert rmse([1.0], [3.0]) == rmse([3.0], [1.0])


class TestSkillScore:
    def test_matching_the_reference_scores_zero(self):
        actual = np.array([1.0, 3.0, 5.0])
        reference = np.array([1.5, 2.0, 5.5])
        assert skill_score(actual, reference, reference) == pytest.approx(0.0)

    def test_a_perfect_forecast_scores_one(self):
        actual = np.array([1.0, 3.0, 5.0])
        assert skill_score(actual, actual, np.array([2.0, 2.0, 2.0])) == pytest.approx(1.0)

    def test_worse_than_the_reference_scores_below_zero(self):
        actual = np.array([1.0, 2.0, 3.0])
        assert skill_score(actual, np.full(3, 50.0), actual + 0.1) < 0.0

    def test_equals_one_minus_the_mse_ratio(self, series):
        actual, good, poor = series
        ratio = np.mean((actual - good) ** 2) / np.mean((actual - poor) ** 2)
        assert skill_score(actual, good, poor) == pytest.approx(1.0 - ratio)


class TestMetricTable:
    def test_reports_the_core_metrics(self, series):
        actual, good, _ = series
        table = metric_table(actual, good)
        assert set(table) == {"r2", "rmse", "mae", "mape", "r2_log"}

    def test_reference_adds_the_skill_entry(self, series):
        actual, good, poor = series
        assert "skill_vs_persistence" in metric_table(actual, good, poor)

    def test_entries_agree_with_the_standalone_metrics(self, series):
        actual, good, poor = series
        table = metric_table(actual, good, poor)
        assert table["r2"] == pytest.approx(r2(actual, good))
        assert table["rmse"] == pytest.approx(rmse(actual, good))
        assert table["mae"] == pytest.approx(mae(actual, good))
        assert table["mape"] == pytest.approx(mape(actual, good))
        assert table["skill_vs_persistence"] == pytest.approx(
            skill_score(actual, good, poor)
        )

    def test_log_r2_clips_non_positive_predictions(self):
        actual = np.array([10.0, 20.0, 30.0])
        predicted = np.array([-5.0, 20.0, 30.0])
        table = metric_table(actual, predicted)
        assert np.isfinite(table["r2_log"])

    def test_every_value_is_a_float(self, series):
        actual, good, poor = series
        assert all(isinstance(v, float) for v in metric_table(actual, good, poor).values())


class TestDieboldMariano:
    def test_identical_forecasts_give_nan(self):
        actual = np.arange(50.0)
        predicted = actual + 1.0
        stat, pvalue = diebold_mariano(actual, predicted, predicted)
        assert np.isnan(stat) and np.isnan(pvalue)

    def test_a_constant_loss_difference_gives_nan(self):
        # Zero variance in the loss differential: the statistic is undefined.
        actual = np.zeros(60)
        stat, pvalue = diebold_mariano(actual, np.ones(60), np.zeros(60))
        assert np.isnan(stat) and np.isnan(pvalue)

    def test_the_worse_forecast_gives_a_positive_statistic(self):
        rng = np.random.default_rng(5)
        actual = rng.normal(0.0, 1.0, 600)
        good = actual + rng.normal(0.0, 0.1, 600)
        poor = actual + rng.normal(0.0, 1.0, 600)
        stat, pvalue = diebold_mariano(actual, poor, good)
        assert stat > 0
        assert pvalue < 0.01

    def test_swapping_the_forecasts_flips_the_sign(self):
        rng = np.random.default_rng(6)
        actual = rng.normal(0.0, 1.0, 400)
        good = actual + rng.normal(0.0, 0.1, 400)
        poor = actual + rng.normal(0.0, 0.8, 400)
        forward, p_forward = diebold_mariano(actual, poor, good)
        reverse, p_reverse = diebold_mariano(actual, good, poor)
        assert forward == pytest.approx(-reverse)
        assert p_forward == pytest.approx(p_reverse)

    def test_pvalue_is_a_probability(self):
        rng = np.random.default_rng(7)
        actual = rng.normal(0.0, 1.0, 300)
        a = actual + rng.normal(0.0, 0.3, 300)
        b = actual + rng.normal(0.0, 0.31, 300)
        _, pvalue = diebold_mariano(actual, a, b)
        assert 0.0 <= pvalue <= 1.0

    def test_zero_lag_skips_the_autocovariance_correction(self):
        rng = np.random.default_rng(8)
        actual = rng.normal(0.0, 1.0, 300)
        a = actual + rng.normal(0.0, 0.5, 300)
        b = actual + rng.normal(0.0, 0.2, 300)
        stat_zero, _ = diebold_mariano(actual, a, b, lag=0)
        stat_five, _ = diebold_mariano(actual, a, b, lag=5)
        assert np.isfinite(stat_zero) and np.isfinite(stat_five)
        assert stat_zero != stat_five

    def test_near_identical_forecasts_are_treated_as_identical(self):
        rng = np.random.default_rng(9)
        actual = rng.normal(100.0, 10.0, 200)
        a = actual + rng.normal(0.0, 1.0, 200)
        b = a + 1e-15
        stat, _ = diebold_mariano(actual, a, b)
        assert np.isnan(stat)


class TestByPeriod:
    @pytest.fixture
    def frames(self):
        index = pd.bdate_range("2017-01-02", "2018-12-31")
        rng = np.random.default_rng(4)
        actual = pd.Series(np.exp(rng.normal(20.0, 0.3, len(index))), index=index)
        predicted = actual * np.exp(rng.normal(0.0, 0.1, len(index)))
        reference = actual.shift(1).bfill()
        return actual, predicted, reference

    def test_one_row_per_year(self, frames):
        table = by_period(*frames)
        assert table["period"].tolist() == [2017, 2018]

    def test_columns_are_the_documented_ones(self, frames):
        assert list(by_period(*frames).columns) == ["period", "n", "r2",
                                                    "skill_vs_persistence"]

    def test_counts_add_up(self, frames):
        actual, _, _ = frames
        assert by_period(*frames)["n"].sum() == len(actual)

    def test_short_periods_are_dropped(self, frames):
        actual, predicted, reference = frames
        trimmed = slice(None, len(actual) - 3)
        extra = pd.DatetimeIndex(pd.bdate_range("2019-01-02", periods=3))
        actual = pd.concat([actual[trimmed], pd.Series([1.0, 2.0, 3.0], index=extra)])
        predicted = pd.concat([predicted[trimmed], pd.Series([1.0, 2.0, 3.0], index=extra)])
        reference = pd.concat([reference[trimmed], pd.Series([1.0, 2.0, 3.0], index=extra)])
        assert 2019 not in by_period(actual, predicted, reference)["period"].tolist()

    def test_quarterly_periods_are_timestamps(self, frames):
        table = by_period(*frames, freq="QE")
        assert len(table) == 8
        assert all(isinstance(p, pd.Timestamp) for p in table["period"])

    def test_scores_match_the_per_year_computation(self, frames):
        actual, predicted, reference = frames
        table = by_period(actual, predicted, reference).set_index("period")
        mask = actual.index.year == 2018
        assert table.loc[2018, "r2"] == pytest.approx(r2(actual[mask], predicted[mask]))

    def test_empty_input_gives_an_empty_table(self):
        empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        assert by_period(empty, empty, empty).empty
