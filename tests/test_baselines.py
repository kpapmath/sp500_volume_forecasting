from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volume_forecast.evaluate import r2
from volume_forecast.models.baselines import Persistence, SmootherBlend, best_blend


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(12)
    today = np.exp(rng.normal(20.0, 0.3, 200))
    return pd.DataFrame({
        "v_today": today,
        "v_next": today * np.exp(rng.normal(0.0, 0.1, 200)),
        "log_v_ewm5": np.log(today) - 0.05,
        "log_v_ewm20": np.log(today) - 0.10,
    })


class TestPersistence:
    def test_identity_metadata(self):
        assert Persistence.name == "M0_persistence"
        assert Persistence.family == "reference"

    def test_fit_is_a_no_op_returning_self(self, frame):
        model = Persistence()
        assert model.fit(frame) is model

    def test_predicts_todays_volume(self, frame):
        assert Persistence().predict(frame) == pytest.approx(frame["v_today"].to_numpy())

    def test_predicts_without_being_fitted(self, frame):
        assert Persistence().predict(frame).shape == (len(frame),)

    def test_output_is_a_float_array(self, frame):
        predicted = Persistence().predict(frame)
        assert isinstance(predicted, np.ndarray)
        assert predicted.dtype == np.float64

    def test_no_parameters(self):
        assert Persistence().params() == {}

    def test_skill_against_itself_is_zero(self, frame):
        from volume_forecast.evaluate import skill_score

        predicted = Persistence().predict(frame)
        actual = frame["v_next"].to_numpy()
        assert skill_score(actual, predicted, frame["v_today"].to_numpy()) == pytest.approx(
            0.0
        )


class TestSmootherBlend:
    def test_identity_metadata(self):
        assert SmootherBlend.name == "M1_smoother"
        assert SmootherBlend.family == "smoother"

    def test_fit_is_a_no_op_returning_self(self, frame):
        model = SmootherBlend()
        assert model.fit(frame) is model

    def test_lambda_one_reduces_to_persistence(self, frame):
        model = SmootherBlend(halflife=5, lam=1.0)
        assert model.predict(frame) == pytest.approx(frame["v_today"].to_numpy())

    def test_lambda_zero_reduces_to_the_smoother(self, frame):
        model = SmootherBlend(halflife=20, lam=0.0)
        assert model.predict(frame) == pytest.approx(np.exp(frame["log_v_ewm20"]))

    def test_intermediate_lambda_is_a_convex_combination(self, frame):
        model = SmootherBlend(halflife=5, lam=0.7)
        expected = 0.7 * frame["v_today"] + 0.3 * np.exp(frame["log_v_ewm5"])
        assert model.predict(frame) == pytest.approx(expected.to_numpy())

    def test_prediction_lies_between_the_two_inputs(self, frame):
        model = SmootherBlend(halflife=20, lam=0.5)
        predicted = model.predict(frame)
        low = np.minimum(frame["v_today"], np.exp(frame["log_v_ewm20"]))
        high = np.maximum(frame["v_today"], np.exp(frame["log_v_ewm20"]))
        assert np.all(predicted >= low - 1e-6)
        assert np.all(predicted <= high + 1e-6)

    def test_halflife_selects_the_matching_column(self, frame):
        assert SmootherBlend(halflife=5, lam=0.0).predict(frame) != pytest.approx(
            SmootherBlend(halflife=20, lam=0.0).predict(frame)
        )

    def test_a_missing_smoother_column_is_reported_clearly(self, frame):
        with pytest.raises(KeyError, match="log_v_ewm9"):
            SmootherBlend(halflife=9).predict(frame)

    def test_the_error_names_the_config_key_to_change(self, frame):
        with pytest.raises(KeyError, match="ewma_halflives"):
            SmootherBlend(halflife=9).predict(frame)

    def test_defaults(self):
        model = SmootherBlend()
        assert (model.halflife, model.lam) == (5, 0.7)

    def test_params_reports_the_configuration(self):
        assert SmootherBlend(halflife=20, lam=0.65).params() == {
            "halflife": 20, "lam": 0.65
        }

    def test_predictions_are_positive(self, frame):
        assert np.all(SmootherBlend(halflife=20, lam=0.4).predict(frame) > 0)


class TestBestBlend:
    def test_picks_persistence_when_tomorrow_repeats_today(self):
        rng = np.random.default_rng(1)
        today = np.exp(rng.normal(20.0, 0.3, 300))
        frame = pd.DataFrame({
            "v_today": today, "v_next": today,
            "log_v_ewm5": np.log(today) - 0.4, "log_v_ewm20": np.log(today) - 0.4,
        })
        halflife, lam = best_blend([(frame, frame)], halflives=(5, 20))
        assert lam == pytest.approx(1.0)
        assert halflife in (5, 20)

    def test_picks_the_smoother_when_tomorrow_tracks_the_average(self):
        rng = np.random.default_rng(2)
        smooth = np.exp(rng.normal(20.0, 0.1, 300))
        frame = pd.DataFrame({
            "v_today": smooth * np.exp(rng.normal(0.0, 0.8, 300)),
            "v_next": smooth,
            "log_v_ewm5": np.log(smooth), "log_v_ewm20": np.log(smooth),
        })
        _, lam = best_blend([(frame, frame)], halflives=(5,))
        assert lam == pytest.approx(0.0)

    def test_distinguishes_between_halflives(self):
        rng = np.random.default_rng(3)
        target = np.exp(rng.normal(20.0, 0.2, 300))
        frame = pd.DataFrame({
            "v_today": target * np.exp(rng.normal(0.0, 0.5, 300)),
            "v_next": target,
            "log_v_ewm5": np.log(target),
            "log_v_ewm20": np.log(target) + 1.0,  # a badly biased alternative
        })
        halflife, _ = best_blend([(frame, frame)], halflives=(5, 20))
        assert halflife == 5

    def test_returns_a_point_from_the_supplied_grid(self, frame):
        halflife, lam = best_blend(
            [(frame, frame)], halflives=(5, 20), lambdas=(0.0, 0.25, 0.5)
        )
        assert halflife in (5, 20)
        assert lam in (0.0, 0.25, 0.5)

    def test_the_choice_maximises_the_mean_fold_score(self, frame):
        folds = [(frame, frame.iloc[:100]), (frame, frame.iloc[100:])]
        lambdas = (0.0, 0.5, 1.0)
        halflife, lam = best_blend(folds, halflives=(5,), lambdas=lambdas)

        def mean_score(value: float) -> float:
            model = SmootherBlend(halflife=5, lam=value)
            return float(np.mean([
                r2(val["v_next"].to_numpy(), model.predict(val)) for _, val in folds
            ]))

        assert mean_score(lam) == pytest.approx(max(mean_score(v) for v in lambdas))

    def test_averages_across_folds(self, frame):
        folds = [(frame, frame.iloc[:50]), (frame, frame.iloc[50:])]
        assert best_blend(folds, halflives=(5,))[0] == 5

    def test_returns_plain_python_scalars(self, frame):
        halflife, lam = best_blend([(frame, frame)], halflives=(5,))
        assert isinstance(halflife, int)
        assert isinstance(lam, float)

    def test_the_default_lambda_grid_is_a_five_percent_ladder(self, frame):
        _, lam = best_blend([(frame, frame)], halflives=(5,))
        assert (lam * 100) % 5 == pytest.approx(0.0)
