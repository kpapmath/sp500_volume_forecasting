from __future__ import annotations

import numpy as np
import pytest

from volume_forecast.evaluate import r2
from volume_forecast.models.timeseries import DEFAULT_EXOG, ArxLogVolume


@pytest.fixture
def fitted(small_features):
    return ArxLogVolume(p=3).fit(small_features)


class TestConstruction:
    def test_identity_metadata(self):
        assert ArxLogVolume.name == "M3_arx"
        assert ArxLogVolume.family == "timeseries"

    def test_defaults(self):
        model = ArxLogVolume()
        assert model.p == 5
        assert model.exog == list(DEFAULT_EXOG)

    def test_exog_none_disables_the_regressors(self):
        assert ArxLogVolume(exog=None).exog == []

    def test_empty_exog_sequence_disables_the_regressors(self):
        assert ArxLogVolume(exog=[]).exog == []

    def test_exog_is_copied_into_a_list(self):
        exog = ("next_is_opex",)
        assert ArxLogVolume(exog=exog).exog == list(exog)

    def test_params_describe_the_specification(self):
        model = ArxLogVolume(p=4, exog=("next_is_opex", "next_is_fomc"))
        assert model.params() == {"p": 4, "use_exog": True, "n_exog": 2}

    def test_params_report_exog_free_models(self):
        assert ArxLogVolume(p=2, exog=None).params() == {
            "p": 2, "use_exog": False, "n_exog": 0
        }


class TestDesignMatrix:
    def test_order_p_uses_p_lags_counting_today(self, small_features):
        model = ArxLogVolume(p=3, exog=None)
        design = model._design(small_features)
        assert model._columns == ["log_v", "log_v_lag1", "log_v_lag2"]
        assert design.shape == (len(small_features), 4)  # + intercept

    def test_order_one_uses_only_todays_level(self, small_features):
        model = ArxLogVolume(p=1, exog=None)
        model._design(small_features)
        assert model._columns == ["log_v"]

    def test_exogenous_columns_follow_the_lags(self, small_features):
        model = ArxLogVolume(p=2)
        model._design(small_features)
        assert model._columns[:2] == ["log_v", "log_v_lag1"]
        assert set(model._columns[2:]) <= set(DEFAULT_EXOG)

    def test_unavailable_columns_are_dropped_silently(self, small_features):
        model = ArxLogVolume(p=2, exog=("next_is_opex", "not_a_column"))
        model._design(small_features)
        assert model._columns == ["log_v", "log_v_lag1", "next_is_opex"]

    def test_lags_beyond_the_frame_are_dropped(self, small_features):
        model = ArxLogVolume(p=40, exog=None)
        model._design(small_features)
        assert "log_v_lag10" in model._columns
        assert "log_v_lag11" not in model._columns

    def test_the_first_column_is_a_constant(self, small_features):
        design = ArxLogVolume(p=2, exog=None)._design(small_features)
        assert np.all(design[:, 0] == 1.0)

    def test_the_design_is_finite(self, small_features):
        assert np.isfinite(ArxLogVolume(p=5)._design(small_features)).all()


class TestFitAndPredict:
    def test_fit_returns_self(self, small_features):
        model = ArxLogVolume(p=2)
        assert model.fit(small_features) is model

    def test_predictions_are_positive_and_the_right_length(self, fitted, small_features):
        predicted = fitted.predict(small_features)
        assert predicted.shape == (len(small_features),)
        assert np.all(predicted > 0)

    def test_it_beats_persistence_out_of_sample(self, small_features):
        from volume_forecast.models.baselines import Persistence

        train, test = small_features.iloc[:400], small_features.iloc[400:]
        model = ArxLogVolume(p=5).fit(train)
        actual = test["v_next"].to_numpy()
        assert r2(actual, model.predict(test)) > r2(actual, Persistence().predict(test))

    def test_predicting_before_fitting_is_an_error(self, small_features):
        with pytest.raises(RuntimeError, match="must be fitted before predicting"):
            ArxLogVolume().predict(small_features)

    def test_prediction_is_deterministic(self, fitted, small_features):
        assert fitted.predict(small_features) == pytest.approx(
            fitted.predict(small_features)
        )

    def test_a_subset_of_rows_can_be_scored(self, fitted, small_features):
        head = fitted.predict(small_features.head(10))
        assert head == pytest.approx(fitted.predict(small_features)[:10])

    def test_exog_free_and_exog_models_differ(self, small_features):
        with_exog = ArxLogVolume(p=3).fit(small_features).predict(small_features)
        without = ArxLogVolume(p=3, exog=None).fit(small_features).predict(small_features)
        assert with_exog != pytest.approx(without)

    def test_correction_kind_is_forwarded(self, small_features):
        model = ArxLogVolume(p=2, correction="naive").fit(small_features)
        assert model.inverter.kind == "naive"

    def test_higher_order_fits_the_training_sample_at_least_as_well(self, small_features):
        low = ArxLogVolume(p=1, exog=None).fit(small_features)
        high = ArxLogVolume(p=8, exog=None).fit(small_features)
        assert high.result.ssr <= low.result.ssr + 1e-6


class TestCoefficientTable:
    def test_one_row_per_term_including_the_intercept(self, fitted):
        table = fitted.coefficient_table()
        assert len(table) == len(fitted._columns) + 1
        assert table["term"].iloc[0] == "const"

    def test_columns_are_the_documented_ones(self, fitted):
        assert list(fitted.coefficient_table().columns) == [
            "term", "coefficient", "std_error", "t_stat", "p_value"
        ]

    def test_terms_match_the_design(self, fitted):
        assert fitted.coefficient_table()["term"].tolist()[1:] == fitted._columns

    def test_standard_errors_are_positive(self, fitted):
        assert (fitted.coefficient_table()["std_error"] > 0).all()

    def test_p_values_are_probabilities(self, fitted):
        p = fitted.coefficient_table()["p_value"]
        assert p.between(0.0, 1.0).all()

    def test_t_stat_is_the_coefficient_over_its_error(self, fitted):
        table = fitted.coefficient_table()
        assert (table["coefficient"] / table["std_error"]).to_numpy() == pytest.approx(
            table["t_stat"].to_numpy()
        )

    def test_todays_level_is_significant(self, fitted):
        table = fitted.coefficient_table().set_index("term")
        assert table.loc["log_v", "p_value"] < 0.01
        assert table.loc["log_v", "coefficient"] > 0

    def test_before_fitting_is_an_error(self):
        with pytest.raises(RuntimeError, match="is not fitted"):
            ArxLogVolume().coefficient_table()

    def test_hac_errors_differ_from_the_classical_ones(self, small_features):
        import statsmodels.api as sm

        model = ArxLogVolume(p=3, exog=None).fit(small_features)
        design = model._design(small_features)
        classical = sm.OLS(
            small_features["y"].to_numpy(dtype=float), design
        ).fit()
        assert not np.allclose(model.result.bse, classical.bse)


class TestBic:
    def test_returns_a_float(self, fitted):
        assert isinstance(fitted.bic(), float)

    def test_penalises_needless_parameters(self, small_features):
        lean = ArxLogVolume(p=2, exog=None).fit(small_features)
        bloated = ArxLogVolume(p=10, exog=DEFAULT_EXOG).fit(small_features)
        assert lean.bic() < bloated.bic()

    def test_before_fitting_is_an_error(self):
        with pytest.raises(AttributeError):
            ArxLogVolume().bic()
