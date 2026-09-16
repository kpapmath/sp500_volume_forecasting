from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volume_forecast.features import TARGET
from volume_forecast.models import Forecaster, LogTargetForecaster
from volume_forecast.transforms import LogInverter


class Constant(LogTargetForecaster):
    """A minimal concrete subclass: predicts the training mean of log volume."""

    name = "constant"
    family = "test"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.level: float | None = None
        self.fit_calls = 0

    def _fit_log(self, train: pd.DataFrame) -> None:
        self.fit_calls += 1
        self.level = float(train[TARGET].mean())

    def _predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.level, dtype=float)


@pytest.fixture
def train() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({TARGET: rng.normal(20.0, 0.25, 500)})


class TestForecasterContract:
    def test_forecaster_is_abstract(self):
        with pytest.raises(TypeError):
            Forecaster()  # type: ignore[abstract]

    def test_log_target_forecaster_is_abstract(self):
        with pytest.raises(TypeError):
            LogTargetForecaster()  # type: ignore[abstract]

    def test_subclasses_must_implement_both_hooks(self):
        class Incomplete(LogTargetForecaster):
            def _fit_log(self, train):
                ...

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]

    def test_default_params_are_empty(self, train):
        assert Constant().fit(train).params() == {}

    def test_class_attributes_are_exposed(self):
        assert Constant.name == "constant"
        assert Constant.family == "test"


class TestLogTargetForecaster:
    def test_fit_returns_self(self, train):
        model = Constant()
        assert model.fit(train) is model

    def test_fit_delegates_to_the_log_hook(self, train):
        model = Constant().fit(train)
        assert model.fit_calls == 1
        assert model.level == pytest.approx(train[TARGET].mean())

    def test_fit_installs_an_inverter(self, train):
        model = Constant().fit(train)
        assert isinstance(model.inverter, LogInverter)
        assert model.inverter.kind == "smearing"

    def test_predicting_before_fitting_is_an_error(self, train):
        with pytest.raises(RuntimeError, match="must be fitted before predicting"):
            Constant().predict(train)

    def test_predictions_are_on_the_raw_scale(self, train):
        model = Constant().fit(train)
        predicted = model.predict(train)
        assert predicted.shape == (len(train),)
        assert np.all(predicted > 0)

    def test_the_smearing_factor_is_applied(self, train):
        model = Constant().fit(train)
        naive = np.exp(model.level)
        assert model.predict(train)[0] == pytest.approx(naive * model.inverter.factor)

    def test_smearing_lifts_the_naive_back_transform(self, train):
        model = Constant().fit(train)
        assert model.predict(train)[0] > np.exp(model.level)

    def test_naive_correction_leaves_the_exponential_untouched(self, train):
        model = Constant(correction="naive").fit(train)
        assert model.inverter.factor == 1.0
        assert model.predict(train)[0] == pytest.approx(np.exp(model.level))

    def test_lognormal_correction_is_selectable(self, train):
        model = Constant(correction="lognormal").fit(train)
        assert model.inverter.kind == "lognormal"

    def test_the_correction_is_fitted_on_training_residuals(self, train):
        model = Constant().fit(train)
        residuals = train[TARGET].to_numpy() - model.level
        assert model.inverter.factor == pytest.approx(float(np.mean(np.exp(residuals))))

    def test_refitting_replaces_the_inverter(self, train):
        model = Constant().fit(train)
        first = model.inverter
        model.fit(train.assign(**{TARGET: train[TARGET] + 5.0}))
        assert model.inverter is not first
        assert model.fit_calls == 2

    def test_smearing_makes_the_mean_prediction_unbiased(self, train):
        # exp(mean of log) understates the mean level; smearing repairs it.
        model = Constant().fit(train)
        raw = np.exp(train[TARGET].to_numpy())
        assert model.predict(train).mean() == pytest.approx(raw.mean(), rel=1e-9)

    def test_predictions_are_length_matched_to_the_input(self, train):
        model = Constant().fit(train)
        assert model.predict(train.head(7)).shape == (7,)
