from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volume_forecast import ablation
from volume_forecast.features import feature_columns


@pytest.fixture(scope="module")
def columns(small_features) -> list[str]:
    # small_features is built without VIX, so fake a block to ablate.
    return [*feature_columns(small_features)[:6], "vix_log", "vix_range"]


class TestBlockSelection:
    def test_block_columns_picks_the_prefix(self, columns):
        assert ablation.block_columns(columns) == ["vix_log", "vix_range"]

    def test_block_columns_is_empty_without_the_block(self):
        assert ablation.block_columns(["log_v", "ret"]) == []

    def test_a_custom_prefix_is_honoured(self):
        assert ablation.block_columns(["ret", "rv5", "rv22"], prefix="rv") == [
            "rv5", "rv22"
        ]

    def test_variant_columns_returns_both_lists(self, columns):
        variants = ablation.variant_columns(columns)
        assert set(variants) == {ablation.WITH, ablation.WITHOUT}

    def test_the_with_variant_is_the_full_list(self, columns):
        assert ablation.variant_columns(columns)[ablation.WITH] == list(columns)

    def test_the_without_variant_drops_exactly_the_block(self, columns):
        variants = ablation.variant_columns(columns)
        dropped = set(variants[ablation.WITH]) - set(variants[ablation.WITHOUT])
        assert dropped == {"vix_log", "vix_range"}

    def test_order_is_preserved(self, columns):
        without = ablation.variant_columns(columns)[ablation.WITHOUT]
        assert without == [c for c in columns if c in set(without)]

    def test_the_input_list_is_not_mutated(self, columns):
        before = list(columns)
        ablation.variant_columns(columns)
        assert columns == before

    def test_variant_names_are_the_module_constants(self):
        assert (ablation.WITH, ablation.WITHOUT) == ("with_vix", "without_vix")


class TestFitAndSweep:
    @pytest.fixture(scope="class")
    def frames(self, small_features):
        return small_features.iloc[:400], small_features.iloc[400:520]

    @pytest.fixture(scope="class")
    def params(self):
        return {"n_estimators": 12, "max_depth": 2, "learning_rate": 0.2}

    def test_fit_predict_returns_one_forecast_per_row(self, frames, params):
        train, test = frames
        cols = ["log_v", "log_v_lag1", "log_v_ewm20"]
        out = ablation.fit_predict(cols, params, train, test, seeds=(0,), n_jobs=1)
        assert out.shape == (len(test),)
        assert np.all(out > 0)

    def test_fit_predict_is_deterministic(self, frames, params):
        train, test = frames
        cols = ["log_v", "log_v_lag1"]
        first = ablation.fit_predict(cols, params, train, test, seeds=(0,), n_jobs=1)
        second = ablation.fit_predict(cols, params, train, test, seeds=(0,), n_jobs=1)
        assert first == pytest.approx(second)

    def test_seed_sweep_has_one_row_per_seed(self, frames, params):
        train, test = frames
        cols = ["log_v", "log_v_lag1"]
        out = ablation.seed_sweep(cols, params, train, test, seeds=(0, 1, 2), n_jobs=1)
        assert out.shape == (3, len(test))

    def test_different_seeds_give_different_forecasts(self, frames, params):
        train, test = frames
        cols = ["log_v", "log_v_lag1", "log_v_dev22", "abs_ret"]
        out = ablation.seed_sweep(
            cols, {**params, "subsample": 0.6}, train, test, seeds=(0, 1), n_jobs=1
        )
        assert out[0] != pytest.approx(out[1])

    def test_dropping_a_column_changes_the_forecast(self, frames, params):
        train, test = frames
        full = ["log_v", "log_v_lag1", "log_v_dev22"]
        lean = ["log_v", "log_v_lag1"]
        a = ablation.fit_predict(full, params, train, test, seeds=(0,), n_jobs=1)
        b = ablation.fit_predict(lean, params, train, test, seeds=(0,), n_jobs=1)
        assert a != pytest.approx(b)


class TestMetrics:
    def test_reports_the_four_headline_numbers(self):
        actual = np.array([10.0, 20.0, 30.0])
        out = ablation.metrics(actual, actual, np.array([11.0, 19.0, 33.0]))
        assert set(out) == {"r2", "rmse", "mae", "skill_vs_persistence"}

    def test_a_perfect_forecast_scores_one(self):
        actual = np.array([10.0, 20.0, 30.0])
        out = ablation.metrics(actual, actual, np.array([11.0, 19.0, 33.0]))
        assert out["r2"] == pytest.approx(1.0)
        assert out["skill_vs_persistence"] == pytest.approx(1.0)


class TestPairedT:
    def test_a_clear_positive_shift_is_detected(self):
        rng = np.random.default_rng(0)
        out = ablation.paired_t(rng.normal(0.05, 0.01, 40))
        assert out["mean"] > 0
        assert out["p_value"] < 0.001
        assert out["ci_low"] > 0

    def test_noise_around_zero_is_not_significant(self):
        rng = np.random.default_rng(1)
        out = ablation.paired_t(rng.normal(0.0, 0.05, 40))
        assert out["p_value"] > 0.05
        assert out["ci_low"] < 0 < out["ci_high"]

    def test_matches_scipy(self):
        from scipy import stats

        rng = np.random.default_rng(2)
        values = rng.normal(0.02, 0.03, 25)
        out = ablation.paired_t(values)
        expected = stats.ttest_1samp(values, 0.0)
        assert out["t_stat"] == pytest.approx(expected.statistic)
        assert out["p_value"] == pytest.approx(expected.pvalue)

    def test_the_interval_is_centred_on_the_mean(self):
        rng = np.random.default_rng(3)
        out = ablation.paired_t(rng.normal(0.01, 0.02, 30))
        assert (out["ci_low"] + out["ci_high"]) / 2 == pytest.approx(out["mean"])

    def test_reports_the_sample_size(self):
        assert ablation.paired_t(np.ones(7) * 0.5)["n"] == 7

    def test_non_finite_values_are_dropped(self):
        out = ablation.paired_t(np.array([0.1, np.nan, 0.2, np.inf]))
        assert out["n"] == 2

    def test_a_single_observation_has_no_dispersion(self):
        out = ablation.paired_t(np.array([0.3]))
        assert out["n"] == 1
        assert np.isnan(out["p_value"])

    def test_an_empty_input_does_not_raise(self):
        out = ablation.paired_t(np.array([]))
        assert out["n"] == 0

    def test_a_constant_difference_is_reported_as_degenerate(self):
        # std(ddof=1) of a constant array is ~1e-18 rather than exactly 0, so a
        # naive t-statistic would be enormous and the p-value spuriously tiny.
        out = ablation.paired_t(np.full(10, 0.02))
        assert out["se"] == pytest.approx(0.0, abs=1e-12)
        assert np.isnan(out["t_stat"])
        assert np.isnan(out["p_value"])
        assert out["ci_low"] == out["ci_high"] == pytest.approx(0.02)


class TestDmComparison:
    def test_a_worse_ablated_model_gives_a_positive_statistic(self):
        rng = np.random.default_rng(4)
        actual = rng.normal(100.0, 10.0, 400)
        with_block = actual + rng.normal(0.0, 1.0, 400)
        without = actual + rng.normal(0.0, 4.0, 400)
        out = ablation.dm_comparison(actual, without, with_block)
        assert out["dm_stat"] > 0
        assert out["dm_pvalue"] < 0.01

    def test_two_equally_good_models_are_not_separated(self):
        rng = np.random.default_rng(5)
        actual = rng.normal(100.0, 10.0, 400)
        a = actual + rng.normal(0.0, 2.0, 400)
        b = actual + rng.normal(0.0, 2.0, 400)
        assert ablation.dm_comparison(actual, a, b)["dm_pvalue"] > 0.05

    def test_identical_forecasts_give_nan(self):
        rng = np.random.default_rng(6)
        actual = rng.normal(0.0, 1.0, 100)
        forecast = actual + 1.0
        out = ablation.dm_comparison(actual, forecast, forecast)
        assert np.isnan(out["dm_stat"])

    def test_reports_both_fields(self):
        rng = np.random.default_rng(7)
        actual = rng.normal(0.0, 1.0, 200)
        out = ablation.dm_comparison(
            actual, actual + rng.normal(0, 1, 200), actual + rng.normal(0, 0.5, 200)
        )
        assert set(out) == {"dm_stat", "dm_pvalue"}


class TestControlTable:
    @pytest.fixture
    def predictions(self) -> pd.DataFrame:
        base = np.array([1.0, 2.0, 3.0])
        return pd.DataFrame({
            "M0_persistence__with_vix": base,
            "M0_persistence__without_vix": base,
            "M1_smoother__with_vix": base,
            "M1_smoother__without_vix": base + 1e-9,
        })

    def test_identical_columns_are_flagged_identical(self, predictions):
        out = ablation.control_table(predictions, ["M0_persistence"])
        assert bool(out["identical"].iloc[0])
        assert out["max_abs_difference"].iloc[0] == 0.0

    def test_a_tiny_difference_is_still_a_difference(self, predictions):
        out = ablation.control_table(predictions, ["M1_smoother"])
        assert not bool(out["identical"].iloc[0])
        assert out["max_abs_difference"].iloc[0] == pytest.approx(1e-9)

    def test_one_row_per_model(self, predictions):
        out = ablation.control_table(predictions, ["M0_persistence", "M1_smoother"])
        assert len(out) == 2
        assert list(out.columns) == [
            "model", "uses_block", "max_abs_difference", "identical"
        ]

    def test_control_models_are_marked_as_not_using_the_block(self, predictions):
        out = ablation.control_table(predictions, ["M0_persistence"])
        assert not out["uses_block"].any()
