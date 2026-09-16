from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices, make_vix

from volume_forecast.features import (
    PERSISTENCE,
    TARGET,
    TARGET_DATE,
    VIX_MOVE_CAP,
    build_features,
    build_from_config,
    feature_columns,
    feature_groups,
    vix_features,
)


class TestBuildFeaturesShape:
    def test_no_missing_values_survive(self, features):
        assert not features.isna().any().any()

    def test_incomplete_warm_up_rows_are_dropped(self, prices, features):
        # The longest rolling window is 66 sessions, plus one for the target.
        assert len(features) < len(prices)
        assert features.index[0] > prices.index[60]

    def test_the_final_session_is_dropped_for_want_of_a_target(self, prices, features):
        assert features.index[-1] == prices.index[-2]

    def test_index_is_the_session_the_forecast_is_made_on(self, features, prices):
        assert features.index.name == "Date"
        assert features.index.isin(prices.index).all()

    def test_bookkeeping_columns_are_present(self, features):
        assert {TARGET, TARGET_DATE, "v_next", "v_today"} <= set(features.columns)

    def test_every_predictor_is_numeric(self, features, columns):
        assert all(features[c].dtype.kind in "fiub" for c in columns)

    def test_all_values_are_finite(self, features, columns):
        assert np.isfinite(features[columns].to_numpy(dtype=float)).all()


class TestTargetAlignment:
    def test_target_is_next_session_log_volume(self, prices, features):
        expected = np.log(prices["Volume"].astype(float).shift(-1))
        assert features[TARGET].to_numpy() == pytest.approx(
            expected.loc[features.index].to_numpy()
        )

    def test_target_date_is_the_next_session(self, prices, features):
        expected = prices.index.to_series().shift(-1).loc[features.index]
        assert features[TARGET_DATE].equals(expected.rename(TARGET_DATE))

    def test_target_date_is_strictly_after_the_feature_date(self, features):
        assert (features[TARGET_DATE] > features.index.to_series()).all()

    def test_v_next_is_the_exponentiated_target(self, features):
        assert features["v_next"].to_numpy() == pytest.approx(
            np.exp(features[TARGET].to_numpy())
        )

    def test_v_today_is_todays_volume(self, prices, features):
        assert features["v_today"].to_numpy() == pytest.approx(
            prices.loc[features.index, "Volume"].to_numpy()
        )

    def test_persistence_column_is_log_of_todays_volume(self, features):
        assert features[PERSISTENCE].to_numpy() == pytest.approx(
            np.log(features["v_today"].to_numpy())
        )


class TestVolumeFeatures:
    def test_lags_are_shifted_copies_of_log_volume(self, features):
        assert features["log_v_lag1"].iloc[1:].to_numpy() == pytest.approx(
            features["log_v"].iloc[:-1].to_numpy()
        )

    def test_every_requested_lag_is_built(self, prices):
        frame = build_features(prices, vix=None, volume_lags=(1, 3, 7))
        assert {"log_v_lag1", "log_v_lag3", "log_v_lag7"} <= set(frame.columns)
        assert "log_v_lag2" not in frame.columns

    def test_rolling_mean_and_deviation_are_consistent(self, features):
        deviation = features["log_v"] - features["log_v_mean22"]
        assert deviation.to_numpy() == pytest.approx(features["log_v_dev22"].to_numpy())

    def test_every_requested_window_is_built(self, prices):
        frame = build_features(prices, vix=None, rolling_windows=(3, 10, 22))
        assert {"log_v_mean3", "log_v_dev3", "log_v_mean10", "log_v_dev10"} <= set(
            frame.columns
        )

    def test_the_22_session_window_is_mandatory(self, prices):
        # absret_x_dev22 reaches for log_v_dev22, so dropping 22 from the
        # rolling windows breaks the build rather than silently omitting it.
        with pytest.raises(KeyError, match="log_v_dev22"):
            build_features(prices, vix=None, rolling_windows=(5, 66))

    def test_ewma_columns_follow_the_requested_halflives(self, prices):
        frame = build_features(prices, vix=None, ewma_halflives=(7,))
        assert "log_v_ewm7" in frame.columns
        assert "log_v_ewm5" not in frame.columns

    def test_first_difference_matches_the_lag(self, features):
        assert features["dlog_v1"].to_numpy() == pytest.approx(
            (features["log_v"] - features["log_v_lag1"]).to_numpy()
        )

    def test_five_day_difference_matches_the_lag(self, features):
        assert features["dlog_v5"].to_numpy() == pytest.approx(
            (features["log_v"] - features["log_v_lag5"]).to_numpy()
        )

    def test_spike_ratio_is_a_fraction_of_the_rolling_max(self, features):
        assert (features["spike_ratio22"] > 0).all()
        assert (features["spike_ratio22"] <= 1.0 + 1e-12).all()

    def test_rolling_dispersion_is_non_negative(self, features):
        assert (features["log_v_std22"] >= 0).all()


class TestPriceFeatures:
    def test_return_is_the_log_close_difference(self, prices, features):
        expected = np.log(prices["Close"]).diff().loc[features.index]
        assert features["ret"].to_numpy() == pytest.approx(expected.to_numpy())

    def test_absolute_and_squared_returns_agree_with_the_return(self, features):
        assert features["abs_ret"].to_numpy() == pytest.approx(
            np.abs(features["ret"].to_numpy())
        )
        assert features["ret_sq"].to_numpy() == pytest.approx(
            features["ret"].to_numpy() ** 2
        )

    def test_return_sign_is_ternary(self, features):
        assert set(np.unique(features["ret_sign"])) <= {-1.0, 0.0, 1.0}

    def test_realized_volatility_is_non_negative(self, features):
        assert (features["rv5"] >= 0).all()
        assert (features["rv22"] >= 0).all()

    def test_parkinson_range_is_non_negative(self, features):
        assert (features["park_range"] >= 0).all()

    def test_close_location_lies_in_the_unit_interval(self, features):
        assert features["close_loc"].between(0.0, 1.0).all()

    def test_drawdown_is_never_positive(self, features):
        assert (features["drawdown22"] <= 1e-12).all()

    def test_interaction_is_the_product_of_its_parts(self, features):
        assert features["absret_x_dev22"].to_numpy() == pytest.approx(
            (features["abs_ret"] * features["log_v_dev22"]).to_numpy()
        )

    def test_a_zero_high_low_span_defaults_to_the_midpoint(self):
        prices = make_prices("2012-01-02", "2013-12-31", seed=2)
        flat = prices.index[100]
        prices.loc[flat, ["Open", "High", "Low", "Close"]] = 100.0
        frame = build_features(prices, vix=None)
        assert frame.loc[flat, "close_loc"] == pytest.approx(0.5)

    def test_realized_vol_windows_are_configurable(self, prices):
        frame = build_features(prices, vix=None, realized_vol_windows=(10, 22))
        assert {"rv10", "park10"} <= set(frame.columns)
        assert "rv5" not in frame.columns

    def test_vix_features_need_the_22_session_realized_vol(self, prices, vix):
        # vix_minus_rv22 compares implied against rv22.
        with pytest.raises(KeyError, match="rv22"):
            build_features(prices, vix=vix, realized_vol_windows=(5, 10))


class TestVixFeatures:
    def test_vix_columns_appear_only_when_vix_is_supplied(self, prices, vix):
        with_vix = build_features(prices, vix=vix)
        without = build_features(prices, vix=None)
        assert any(c.startswith("vix_") for c in with_vix.columns)
        assert not any(c.startswith("vix_") for c in without.columns)

    def test_expected_vix_columns(self, features):
        expected = {
            "vix_log", "vix_dlog1", "vix_dlog5", "vix_dev22", "vix_dev66",
            "vix_range", "vix_gap", "vix_pct252", "vix_minus_rv22",
        }
        assert expected <= set(features.columns)

    def test_range_is_capped(self, prices, vix):
        spiky = vix.copy()
        spiky["High"] = spiky["High"] * 10.0
        out = vix_features(spiky, realized_vol=pd.Series(0.01, index=spiky.index))
        assert out["vix_range"].max() <= VIX_MOVE_CAP + 1e-12

    def test_gap_is_capped_on_both_sides(self, vix):
        spiky = vix.copy()
        spiky["Open"] = spiky["Open"] * 10.0
        out = vix_features(spiky, realized_vol=pd.Series(0.01, index=spiky.index))
        assert out["vix_gap"].max() <= VIX_MOVE_CAP + 1e-12
        assert out["vix_gap"].min() >= -VIX_MOVE_CAP - 1e-12

    def test_percentile_lies_in_the_unit_interval(self, features):
        assert features["vix_pct252"].between(0.0, 1.0).all()

    def test_log_level_matches_the_close(self, vix):
        out = vix_features(vix, realized_vol=pd.Series(0.01, index=vix.index))
        assert out["vix_log"].to_numpy() == pytest.approx(np.log(vix["Close"].to_numpy()))

    def test_variance_premium_is_finite_for_a_vanishing_realized_vol(self, vix):
        out = vix_features(vix, realized_vol=pd.Series(0.0, index=vix.index))
        assert np.isfinite(out["vix_minus_rv22"]).all()

    def test_output_is_indexed_like_the_vix_frame(self, vix):
        out = vix_features(vix, realized_vol=pd.Series(0.01, index=vix.index))
        assert out.index.equals(vix.index)


class TestCalendarFeatures:
    def test_next_day_flags_are_prefixed(self, features):
        assert {"next_is_half_day", "next_is_fomc", "next_is_opex"} <= set(features.columns)

    def test_same_day_flags_are_prefixed(self, features):
        assert {"today_is_half_day", "today_is_triple_witching",
                "today_is_fomc"} <= set(features.columns)

    def test_next_weekday_dummies_describe_the_target_date(self, features):
        target_dow = features[TARGET_DATE].dt.dayofweek
        for day in range(5):
            expected = (target_dow == day).astype(float)
            assert features[f"next_dow_{day}"].to_numpy() == pytest.approx(
                expected.to_numpy()
            )

    def test_next_month_dummies_describe_the_target_date(self, features):
        target_month = features[TARGET_DATE].dt.month
        for month in range(1, 13):
            expected = (target_month == month).astype(float)
            assert features[f"next_month_{month}"].to_numpy() == pytest.approx(
                expected.to_numpy()
            )

    def test_weekday_dummies_are_mutually_exclusive(self, features):
        dummies = features[[f"next_dow_{d}" for d in range(5)]]
        assert set(dummies.sum(axis=1).unique()) <= {0.0, 1.0}

    def test_month_dummies_sum_to_one(self, features):
        dummies = features[[f"next_month_{m}" for m in range(1, 13)]]
        assert dummies.sum(axis=1).to_numpy() == pytest.approx(np.ones(len(features)))

    def test_fomc_flags_disappear_when_switched_off(self, prices):
        frame = build_features(prices, vix=None, include_fomc=False)
        assert "next_is_fomc" not in frame.columns
        assert "today_is_fomc" not in frame.columns

    def test_next_flag_is_the_shifted_same_day_flag(self, prices):
        frame = build_features(prices, vix=None)
        today = frame["today_is_triple_witching"].to_numpy()
        nxt = frame["next_is_triple_witching"].to_numpy()
        assert nxt[:-1] == pytest.approx(today[1:])


class TestNoLookAhead:
    def test_future_data_cannot_change_past_predictors(self, prices, columns):
        """Perturb the tail of the sample; nothing before it may move."""
        cutoff = prices.index[1200]
        tampered = prices.copy()
        tail = tampered.index >= cutoff
        tampered.loc[tail, "Volume"] *= 3.0
        tampered.loc[tail, ["Open", "High", "Low", "Close", "Adj Close"]] *= 1.5

        base = build_features(prices, vix=None)
        moved = build_features(tampered, vix=None)
        before = base.index < cutoff
        shared = [c for c in columns if c in base.columns]

        pd.testing.assert_frame_equal(
            base.loc[before, shared], moved.loc[before, shared]
        )

    def test_the_target_does_move_when_the_future_changes(self, prices):
        cutoff = prices.index[1200]
        tampered = prices.copy()
        tampered.loc[tampered.index >= cutoff, "Volume"] *= 3.0
        base = build_features(prices, vix=None)
        moved = build_features(tampered, vix=None)
        previous = base.index[base.index < cutoff][-1]
        assert moved.loc[previous, TARGET] != pytest.approx(base.loc[previous, TARGET])


class TestFeatureColumns:
    def test_bookkeeping_columns_are_excluded(self, features):
        reserved = {TARGET, TARGET_DATE, "v_next", "v_today"}
        assert reserved.isdisjoint(feature_columns(features))

    def test_order_follows_the_frame(self, features):
        selected = feature_columns(features)
        assert selected == [c for c in features.columns if c in set(selected)]

    def test_persistence_stays_a_predictor(self, features):
        assert PERSISTENCE in feature_columns(features)

    def test_an_empty_frame_has_no_predictors(self):
        assert feature_columns(pd.DataFrame()) == []


class TestFeatureGroups:
    def test_every_column_lands_in_exactly_one_group(self, columns):
        groups = feature_groups(columns)
        flattened = [c for members in groups.values() for c in members]
        assert sorted(flattened) == sorted(columns)
        assert len(flattened) == len(set(flattened))

    def test_group_names_are_stable(self, columns):
        assert set(feature_groups(columns)) == {
            "volume", "price", "implied_vol", "seasonality", "events"
        }

    def test_volume_group(self):
        groups = feature_groups(["log_v", "log_v_lag1", "dlog_v5", "spike_ratio22"])
        assert len(groups["volume"]) == 4

    def test_implied_vol_group(self):
        assert feature_groups(["vix_log", "vix_gap"])["implied_vol"] == [
            "vix_log", "vix_gap"
        ]

    def test_seasonality_group_takes_dummies_and_month_position(self):
        seasonal = ["next_dow_0", "next_month_12", "next_is_month_end",
                    "next_days_to_month_end", "next_is_holiday_week"]
        assert feature_groups(seasonal)["seasonality"] == seasonal

    def test_event_group_takes_the_remaining_calendar_flags(self):
        events = ["next_is_fomc", "next_is_opex", "today_is_half_day"]
        assert feature_groups(events)["events"] == events

    def test_price_group_is_the_fallback(self):
        assert feature_groups(["ret", "park_range", "close_loc"])["price"] == [
            "ret", "park_range", "close_loc"
        ]

    def test_every_group_is_populated_for_the_full_feature_set(self, columns):
        groups = feature_groups(columns)
        assert all(members for members in groups.values())

    def test_empty_input_gives_empty_groups(self):
        assert all(members == [] for members in feature_groups([]).values())


class TestBuildFromConfig:
    def test_honours_the_configured_lags_and_windows(self, prices):
        cfg = {"features": {"include_vix": False, "volume_lags": [1, 2],
                            "rolling_windows": [5, 22], "ewma_halflives": [10],
                            "realized_vol_windows": [5], "include_fomc": False}}
        frame = build_from_config(prices, cfg)
        assert "log_v_lag2" in frame.columns
        assert "log_v_lag3" not in frame.columns
        assert "log_v_mean5" in frame.columns
        assert "log_v_ewm10" in frame.columns
        assert "next_is_fomc" not in frame.columns

    def test_include_vix_false_drops_the_supplied_vix(self, prices, vix):
        cfg = {"features": {"include_vix": False}}
        frame = build_from_config(prices, cfg, vix=vix)
        assert not any(c.startswith("vix_") for c in frame.columns)

    def test_include_vix_true_uses_the_supplied_vix(self, prices, vix):
        frame = build_from_config(prices, {"features": {"include_vix": True}}, vix=vix)
        assert "vix_log" in frame.columns

    def test_missing_feature_section_falls_back_to_defaults(self, prices):
        frame = build_from_config(prices, {})
        default = build_features(prices, vix=None)
        assert list(frame.columns) == list(default.columns)

    def test_result_matches_a_direct_call(self, prices, vix):
        cfg = {"features": {"include_vix": True, "volume_lags": [1],
                            "rolling_windows": [5, 22], "ewma_halflives": [5],
                            "realized_vol_windows": [5, 22], "include_fomc": True}}
        from_cfg = build_from_config(prices, cfg, vix=vix)
        direct = build_features(
            prices, vix=vix, volume_lags=[1], rolling_windows=[5, 22],
            ewma_halflives=[5], realized_vol_windows=[5, 22], include_fomc=True,
        )
        pd.testing.assert_frame_equal(from_cfg, direct)


def test_features_are_reproducible(prices, vix):
    pd.testing.assert_frame_equal(
        build_features(prices, vix=vix), build_features(prices, vix=vix)
    )


def test_a_short_sample_can_yield_no_rows():
    short = make_prices("2015-01-01", "2015-02-01", seed=4)
    frame = build_features(short, vix=make_vix(short.index))
    assert frame.empty
