from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volume_forecast.evaluate import r2
from volume_forecast.features import TARGET
from volume_forecast.models.linear import OlsLogModel, lag_columns


@pytest.fixture
def linear_frame() -> pd.DataFrame:
    """A frame whose target is an exact linear function of two predictors."""
    rng = np.random.default_rng(21)
    n = 400
    a = rng.normal(20.0, 0.3, n)
    b = rng.normal(0.0, 1.0, n)
    target = 3.0 + 0.5 * a - 0.25 * b
    return pd.DataFrame({
        "log_v": a, "log_v_lag1": b, TARGET: target,
        "v_next": np.exp(target), "v_today": np.exp(a),
    })


class TestLagColumns:
    def test_includes_todays_level_and_the_requested_lags(self):
        frame = pd.DataFrame(columns=["log_v", "log_v_lag1", "log_v_lag2", "log_v_lag3"])
        assert lag_columns(frame, max_lag=2) == ["log_v", "log_v_lag1", "log_v_lag2"]

    def test_max_lag_zero_keeps_only_todays_level(self):
        frame = pd.DataFrame(columns=["log_v", "log_v_lag1"])
        assert lag_columns(frame, max_lag=0) == ["log_v"]

    def test_absent_columns_are_filtered_out(self):
        frame = pd.DataFrame(columns=["log_v", "log_v_lag1", "log_v_lag10"])
        assert lag_columns(frame, max_lag=5) == ["log_v", "log_v_lag1"]

    def test_default_reaches_lag_five(self, features):
        assert lag_columns(features) == [
            "log_v", "log_v_lag1", "log_v_lag2", "log_v_lag3", "log_v_lag4", "log_v_lag5"
        ]

    def test_order_is_lag_ascending(self, features):
        selected = lag_columns(features, max_lag=4)
        assert selected == sorted(selected, key=lambda c: 0 if c == "log_v" else int(
            c.removeprefix("log_v_lag")
        ))

    def test_no_lag_columns_at_all(self):
        assert lag_columns(pd.DataFrame(columns=["ret"]), max_lag=3) == []


class TestOlsLogModel:
    def test_family_and_default_name(self):
        model = OlsLogModel(["log_v"])
        assert model.family == "linear"
        assert model.name == "M2_ols_lags"

    def test_name_is_overridable(self):
        assert OlsLogModel(["log_v"], name="custom").name == "custom"

    def test_columns_are_copied_into_a_list(self):
        columns = ("log_v", "log_v_lag1")
        model = OlsLogModel(columns)
        assert model.columns == list(columns)

    def test_fit_returns_self(self, linear_frame):
        model = OlsLogModel(["log_v", "log_v_lag1"])
        assert model.fit(linear_frame) is model

    def test_recovers_an_exact_linear_relationship(self, linear_frame):
        model = OlsLogModel(["log_v", "log_v_lag1"]).fit(linear_frame)
        predicted = model.predict(linear_frame)
        assert r2(linear_frame["v_next"], predicted) == pytest.approx(1.0, abs=1e-9)

    def test_scaled_coefficients_have_the_expected_signs(self, linear_frame):
        model = OlsLogModel(["log_v", "log_v_lag1"]).fit(linear_frame)
        coef = model.coefficients()
        assert coef["log_v"] > 0
        assert coef["log_v_lag1"] < 0

    def test_coefficients_are_sorted_by_absolute_size(self, linear_frame):
        model = OlsLogModel(["log_v", "log_v_lag1"]).fit(linear_frame)
        magnitudes = model.coefficients().abs().to_numpy()
        assert list(magnitudes) == sorted(magnitudes, reverse=True)

    def test_coefficients_cover_every_column(self, linear_frame):
        model = OlsLogModel(["log_v", "log_v_lag1"]).fit(linear_frame)
        assert set(model.coefficients().index) == {"log_v", "log_v_lag1"}

    def test_predictions_are_positive(self, small_features):
        model = OlsLogModel(lag_columns(small_features, 3)).fit(small_features)
        assert np.all(model.predict(small_features) > 0)

    def test_predictions_match_the_row_count(self, small_features):
        model = OlsLogModel(lag_columns(small_features, 3)).fit(small_features)
        assert model.predict(small_features.head(20)).shape == (20,)

    def test_it_beats_persistence_on_real_features(self, small_features):
        from volume_forecast.models.baselines import Persistence

        train = small_features.iloc[:400]
        test = small_features.iloc[400:]
        model = OlsLogModel(lag_columns(small_features, 5)).fit(train)
        actual = test["v_next"].to_numpy()
        assert r2(actual, model.predict(test)) > r2(actual, Persistence().predict(test))

    def test_predicting_before_fitting_is_an_error(self, linear_frame):
        with pytest.raises(RuntimeError, match="must be fitted before predicting"):
            OlsLogModel(["log_v"]).predict(linear_frame)

    def test_coefficients_before_fitting_are_an_error(self):
        with pytest.raises(RuntimeError, match="is not fitted"):
            OlsLogModel(["log_v"]).coefficients()

    def test_the_unfitted_error_names_the_model(self):
        with pytest.raises(RuntimeError, match="custom is not fitted"):
            OlsLogModel(["log_v"], name="custom").coefficients()

    def test_params_report_the_design_width(self):
        assert OlsLogModel(["a", "b", "c"]).params() == {"n_features": 3}

    def test_the_pipeline_standardises_before_regressing(self, linear_frame):
        model = OlsLogModel(["log_v", "log_v_lag1"]).fit(linear_frame)
        assert list(model.pipeline.named_steps) == ["scale", "model"]

    def test_standardisation_does_not_change_the_fitted_values(self, linear_frame):
        from sklearn.linear_model import LinearRegression

        columns = ["log_v", "log_v_lag1"]
        scaled = OlsLogModel(columns).fit(linear_frame)
        plain = LinearRegression().fit(
            linear_frame[columns].to_numpy(), linear_frame[TARGET].to_numpy()
        )
        assert scaled.pipeline.predict(
            linear_frame[columns].to_numpy()
        ) == pytest.approx(plain.predict(linear_frame[columns].to_numpy()))

    def test_refitting_on_new_data_moves_the_coefficients(self, linear_frame):
        model = OlsLogModel(["log_v", "log_v_lag1"]).fit(linear_frame)
        first = model.coefficients()["log_v"]
        flipped = linear_frame.assign(**{TARGET: -linear_frame[TARGET]})
        model.fit(flipped)
        assert model.coefficients()["log_v"] != pytest.approx(first)

    def test_correction_kind_is_forwarded(self, linear_frame):
        model = OlsLogModel(["log_v"], correction="naive").fit(linear_frame)
        assert model.inverter.kind == "naive"

    def test_a_single_predictor_is_enough(self, linear_frame):
        model = OlsLogModel(["log_v"]).fit(linear_frame)
        assert np.all(np.isfinite(model.predict(linear_frame)))

    def test_prediction_is_deterministic(self, small_features):
        model = OlsLogModel(lag_columns(small_features, 3)).fit(small_features)
        assert model.predict(small_features) == pytest.approx(
            model.predict(small_features)
        )
