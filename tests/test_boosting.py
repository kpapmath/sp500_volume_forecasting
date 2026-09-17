from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volume_forecast.features import TARGET, TARGET_DATE
from volume_forecast.models.boosting import (
    DEFAULT_ANCHOR,
    DEFAULT_PARAMS,
    OBJECTIVES,
    BoostedLogVolume,
    boosting_from_selected,
    raw_rmse,
    raw_squared_error,
)

FAST = {"n_estimators": 15, "max_depth": 2, "learning_rate": 0.2}


@pytest.fixture(scope="module")
def train(small_features) -> pd.DataFrame:
    return small_features.iloc[:500]


@pytest.fixture(scope="module")
def valid(small_features) -> pd.DataFrame:
    return small_features.iloc[500:]


@pytest.fixture(scope="module")
def cols(small_features) -> list[str]:
    return ["log_v", "log_v_lag1", "log_v_dev22", "log_v_ewm20", "abs_ret"]


def fitted(cols, train, **kwargs) -> BoostedLogVolume:
    model = BoostedLogVolume(cols, params=FAST, seeds=(0,), n_jobs=1, **kwargs)
    return model.fit(train)


class TestRawSquaredError:
    def test_gradient_and_hessian_match_the_closed_form(self):
        y = np.array([2.0, 5.0])
        margin = np.array([0.5, 1.5])
        mu = np.exp(margin)
        grad, hess = raw_squared_error(y, margin)
        assert grad == pytest.approx(2.0 * (mu - y) * mu)
        assert hess == pytest.approx(2.0 * mu * mu + 1e-6)

    def test_gradient_vanishes_at_a_perfect_margin(self):
        y = np.array([3.0, 7.0])
        grad, _ = raw_squared_error(y, np.log(y))
        assert grad == pytest.approx(np.zeros(2), abs=1e-9)

    def test_gradient_is_positive_when_the_forecast_is_too_high(self):
        grad, _ = raw_squared_error(np.array([1.0]), np.array([np.log(5.0)]))
        assert grad[0] > 0

    def test_hessian_is_strictly_positive(self):
        _, hess = raw_squared_error(np.array([1.0]), np.array([-50.0]))
        assert hess[0] > 0

    def test_sample_weights_scale_both_derivatives(self):
        y = np.array([2.0, 5.0])
        margin = np.array([0.5, 1.5])
        weight = np.array([2.0, 0.5])
        plain_g, plain_h = raw_squared_error(y, margin)
        weighted_g, weighted_h = raw_squared_error(y, margin, weight)
        assert weighted_g == pytest.approx(plain_g * weight)
        assert weighted_h == pytest.approx(plain_h * weight)

    def test_extreme_margins_are_clipped_to_stay_finite(self):
        grad, hess = raw_squared_error(np.array([1.0]), np.array([1e6]))
        assert np.isfinite(grad).all() and np.isfinite(hess).all()

    def test_clipping_is_symmetric(self):
        grad, _ = raw_squared_error(np.array([1.0]), np.array([-1e6]))
        assert grad == pytest.approx(raw_squared_error(np.array([1.0]),
                                                       np.array([-20.0]))[0])

    def test_shapes_follow_the_input(self):
        grad, hess = raw_squared_error(np.ones(7), np.zeros(7))
        assert grad.shape == hess.shape == (7,)


class TestRawRmse:
    def test_zero_for_a_perfect_margin(self):
        y = np.array([2.0, 4.0, 8.0])
        assert raw_rmse(y, np.log(y)) == pytest.approx(0.0)

    def test_matches_the_closed_form(self):
        y = np.array([1.0, 2.0])
        margin = np.array([0.0, 0.0])
        assert raw_rmse(y, margin) == pytest.approx(np.sqrt(np.mean((y - 1.0) ** 2)))

    def test_is_finite_for_extreme_margins(self):
        assert np.isfinite(raw_rmse(np.array([1.0]), np.array([1e9])))

    def test_returns_a_float(self):
        assert isinstance(raw_rmse(np.array([1.0]), np.array([0.0])), float)


class TestConstruction:
    def test_identity_metadata(self):
        assert BoostedLogVolume.name == "M4_xgboost"
        assert BoostedLogVolume.family == "boosting"

    def test_defaults_are_merged_with_overrides(self):
        model = BoostedLogVolume(["a"], params={"max_depth": 9})
        assert model.hyperparams["max_depth"] == 9
        assert model.hyperparams["subsample"] == DEFAULT_PARAMS["subsample"]

    def test_defaults_are_not_mutated(self):
        BoostedLogVolume(["a"], params={"max_depth": 9})
        assert DEFAULT_PARAMS["max_depth"] == 4

    @pytest.mark.parametrize("objective", OBJECTIVES)
    def test_every_documented_objective_is_accepted(self, objective):
        assert BoostedLogVolume(["a"], objective=objective).objective == objective

    def test_an_unknown_objective_is_rejected(self):
        with pytest.raises(ValueError, match="objective must be one of"):
            BoostedLogVolume(["a"], objective="poisson")

    def test_smearing_survives_for_the_log_objective(self):
        assert BoostedLogVolume(["a"], objective="squarederror").correction == "smearing"

    @pytest.mark.parametrize("objective", ["raw_squarederror", "tweedie"])
    def test_raw_scale_objectives_drop_the_smearing_correction(self, objective):
        # The model already predicts on the raw scale, so a log-retransformation
        # correction would double-count.
        assert BoostedLogVolume(["a"], objective=objective).correction == "naive"

    def test_seeds_and_columns_are_copied_into_lists(self):
        model = BoostedLogVolume(("a", "b"), seeds=(1, 2))
        assert model.columns == ["a", "b"]
        assert model.seeds == [1, 2]

    def test_default_anchor_constant(self):
        assert DEFAULT_ANCHOR == "log_v_ewm20"

    def test_starts_unfitted(self):
        assert BoostedLogVolume(["a"]).models == []


class TestAnchorAndTarget:
    def test_no_anchor_means_a_zero_offset(self, cols, train):
        model = BoostedLogVolume(cols)
        assert model._offset(train) == pytest.approx(np.zeros(len(train)))

    def test_an_anchor_offsets_by_that_column(self, cols, train):
        model = BoostedLogVolume(cols, anchor="log_v_ewm20")
        assert model._offset(train) == pytest.approx(train["log_v_ewm20"].to_numpy())

    def test_the_log_objective_targets_the_deviation(self, cols, train):
        model = BoostedLogVolume(cols, anchor="log_v_ewm20")
        expected = train[TARGET].to_numpy() - train["log_v_ewm20"].to_numpy()
        assert model._fit_target(train) == pytest.approx(expected)

    def test_raw_targets_are_scaled_to_mean_one(self, cols, train):
        model = BoostedLogVolume(cols, objective="tweedie", anchor="log_v_ewm20")
        assert model._fit_target(train).mean() == pytest.approx(1.0)

    def test_the_scale_is_remembered_across_calls(self, cols, train, valid):
        model = BoostedLogVolume(cols, objective="tweedie")
        model._fit_target(train)
        first = model._scale
        model._fit_target(valid)
        assert model._scale == first

    def test_raw_targets_are_positive(self, cols, train):
        model = BoostedLogVolume(cols, objective="raw_squarederror")
        assert np.all(model._fit_target(train) > 0)

    def test_tweedie_round_trips_back_to_the_deviation(self, cols, train):
        model = BoostedLogVolume(cols, objective="tweedie", anchor="log_v_ewm20")
        target = model._fit_target(train)
        expected = train[TARGET].to_numpy() - train["log_v_ewm20"].to_numpy()
        assert model._to_log(target) == pytest.approx(expected)

    def test_raw_squarederror_round_trips_through_the_margin(self, cols, train):
        model = BoostedLogVolume(cols, objective="raw_squarederror")
        margin = np.log(model._fit_target(train))
        assert model._to_log(margin) == pytest.approx(train[TARGET].to_numpy())

    def test_the_log_objective_is_its_own_inverse(self, cols, train):
        model = BoostedLogVolume(cols)
        target = model._fit_target(train)
        assert model._to_log(target) == pytest.approx(target)

    def test_tweedie_clips_non_positive_output(self, cols, train):
        model = BoostedLogVolume(cols, objective="tweedie")
        model._fit_target(train)
        assert np.isfinite(model._to_log(np.array([0.0, -1.0]))).all()


class TestSampleWeights:
    def test_no_halflife_means_no_weights(self, cols, train):
        assert BoostedLogVolume(cols)._sample_weight(train) is None

    def test_weights_are_normalised_and_length_matched(self, cols, train):
        weights = BoostedLogVolume(cols, recency_halflife=4.0)._sample_weight(train)
        assert weights.shape == (len(train),)
        assert weights.mean() == pytest.approx(1.0)

    def test_recent_rows_weigh_more(self, cols, train):
        weights = BoostedLogVolume(cols, recency_halflife=2.0)._sample_weight(train)
        assert weights[-1] > weights[0]

    def test_weights_are_keyed_on_the_target_date(self, cols, train):
        from volume_forecast.weights import recency_weights

        weights = BoostedLogVolume(cols, recency_halflife=3.0)._sample_weight(train)
        assert weights == pytest.approx(recency_weights(train[TARGET_DATE], 3.0))


class TestObjectiveKwargs:
    def test_log_objective_maps_to_xgboost_squared_error(self, cols):
        model = BoostedLogVolume(cols)
        assert model._objective_kwargs(np.ones(3)) == {"objective": "reg:squarederror"}

    def test_tweedie_sets_the_variance_power(self, cols):
        kwargs = BoostedLogVolume(cols, objective="tweedie")._objective_kwargs(np.ones(3))
        assert kwargs == {"objective": "reg:tweedie", "tweedie_variance_power": 1.5}

    def test_the_custom_objective_is_handed_the_python_callable(self, cols):
        kwargs = BoostedLogVolume(
            cols, objective="raw_squarederror"
        )._objective_kwargs(np.array([2.0, 8.0]))
        assert kwargs["objective"] is raw_squared_error
        assert kwargs["base_score"] == pytest.approx(np.log(5.0))


class TestFitAndPredict:
    @pytest.mark.parametrize("objective", OBJECTIVES)
    def test_every_objective_produces_usable_forecasts(self, cols, train, objective):
        model = fitted(cols, train, objective=objective)
        predicted = model.predict(train)
        assert predicted.shape == (len(train),)
        assert np.all(predicted > 0)
        assert np.isfinite(predicted).all()

    def test_fit_returns_self(self, cols, train):
        model = BoostedLogVolume(cols, params=FAST, seeds=(0,), n_jobs=1)
        assert model.fit(train) is model

    def test_one_booster_per_seed(self, cols, train):
        model = BoostedLogVolume(cols, params=FAST, seeds=(0, 1, 2), n_jobs=1).fit(train)
        assert len(model.models) == 3

    def test_seeds_are_passed_through_to_the_boosters(self, cols, train):
        model = BoostedLogVolume(cols, params=FAST, seeds=(3, 9), n_jobs=1).fit(train)
        assert [m.random_state for m in model.models] == [3, 9]

    def test_predicting_before_fitting_is_an_error(self, cols, train):
        with pytest.raises(RuntimeError, match="must be fitted before predicting"):
            BoostedLogVolume(cols).predict(train)

    def test_the_anchor_shifts_the_forecast(self, cols, train):
        plain = fitted(cols, train).predict(train)
        anchored = fitted(cols, train, anchor="log_v_ewm20").predict(train)
        assert plain != pytest.approx(anchored)

    def test_recency_weighting_changes_the_fit(self, cols, train):
        flat = fitted(cols, train).predict(train)
        weighted = fitted(cols, train, recency_halflife=1.0).predict(train)
        assert flat != pytest.approx(weighted)

    def test_fitting_is_reproducible(self, cols, train):
        first = fitted(cols, train).predict(train)
        second = fitted(cols, train).predict(train)
        assert first == pytest.approx(second)

    def test_refitting_resets_the_ensemble(self, cols, train, valid):
        model = fitted(cols, train)
        first = list(model.models)
        model.fit(valid)
        assert all(a is not b for a, b in zip(model.models, first, strict=True))

    def test_the_raw_scale_is_recomputed_on_refit(self, cols, train, valid):
        model = BoostedLogVolume(cols, params=FAST, seeds=(0,), n_jobs=1,
                                 objective="tweedie").fit(train)
        first = model._scale
        model.fit(valid.assign(**{TARGET: valid[TARGET] + 1.0}))
        assert model._scale != pytest.approx(first)

    def test_it_learns_something_beyond_the_mean(self, cols, train, valid):
        from volume_forecast.evaluate import r2

        model = fitted(cols, train)
        assert r2(valid["v_next"].to_numpy(), model.predict(valid)) > 0.0


class TestPredictSpread:
    def test_a_single_seed_has_no_spread(self, cols, train):
        model = fitted(cols, train)
        assert model.predict_spread(train) == pytest.approx(np.zeros(len(train)))

    def test_several_seeds_disagree_somewhere(self, cols, train):
        model = BoostedLogVolume(
            cols, params={**FAST, "subsample": 0.5, "colsample_bytree": 0.5},
            seeds=(0, 1, 2, 3), n_jobs=1,
        ).fit(train)
        spread = model.predict_spread(train)
        assert spread.shape == (len(train),)
        assert np.all(spread >= 0)
        assert spread.max() > 0

    def test_spread_is_computed_on_the_log_scale(self, cols, train):
        model = BoostedLogVolume(cols, params=FAST, seeds=(0, 1), n_jobs=1).fit(train)
        expected = np.std(
            [model._to_log(m.predict(train[cols].to_numpy(dtype=float)))
             for m in model.models], axis=0,
        )
        assert model.predict_spread(train) == pytest.approx(expected)


class TestFeatureImportance:
    def test_one_row_per_column(self, cols, train):
        frame = fitted(cols, train).feature_importance()
        assert sorted(frame["feature"]) == sorted(cols)

    def test_columns_are_feature_metric_and_share(self, cols, train):
        assert list(fitted(cols, train).feature_importance().columns) == [
            "feature", "gain", "share"
        ]

    def test_shares_sum_to_one(self, cols, train):
        assert fitted(cols, train).feature_importance()["share"].sum() == pytest.approx(1.0)

    def test_rows_are_sorted_by_importance(self, cols, train):
        gains = fitted(cols, train).feature_importance()["gain"].to_numpy()
        assert list(gains) == sorted(gains, reverse=True)

    def test_the_index_is_reset(self, cols, train):
        frame = fitted(cols, train).feature_importance()
        assert frame.index.tolist() == list(range(len(frame)))

    def test_alternative_importance_kinds(self, cols, train):
        frame = fitted(cols, train).feature_importance(kind="weight")
        assert "weight" in frame.columns

    def test_importance_is_averaged_over_the_ensemble(self, cols, train):
        model = BoostedLogVolume(cols, params=FAST, seeds=(0, 1), n_jobs=1).fit(train)
        assert model.feature_importance()["gain"].sum() > 0

    def test_before_fitting_is_an_error(self, cols):
        with pytest.raises(RuntimeError, match="is not fitted"):
            BoostedLogVolume(cols).feature_importance()

    def test_unused_features_score_zero(self, cols, train):
        model = BoostedLogVolume(
            [*cols, "ret_sign"], params={"n_estimators": 1, "max_depth": 1},
            seeds=(0,), n_jobs=1,
        ).fit(train)
        frame = model.feature_importance().set_index("feature")
        assert (frame["gain"] == 0).any()


class TestBestIteration:
    def test_returns_a_positive_tree_count(self, cols, train, valid):
        model = BoostedLogVolume(cols, params={"learning_rate": 0.2}, seeds=(0,), n_jobs=1)
        trees = model.best_iteration(train, valid, rounds=10)
        assert isinstance(trees, int)
        assert trees >= 1

    def test_stops_before_the_three_thousand_tree_ceiling(self, cols, train, valid):
        model = BoostedLogVolume(cols, params={"learning_rate": 0.3}, seeds=(0,), n_jobs=1)
        assert model.best_iteration(train, valid, rounds=10) < 3000

    def test_the_custom_objective_uses_the_raw_metric(self, cols, train, valid):
        model = BoostedLogVolume(
            cols, params={"learning_rate": 0.2}, seeds=(0,), n_jobs=1,
            objective="raw_squarederror",
        )
        assert model.best_iteration(train, valid, rounds=10) >= 1

    def test_probing_does_not_fit_the_ensemble(self, cols, train, valid):
        model = BoostedLogVolume(cols, params={"learning_rate": 0.2}, seeds=(0,), n_jobs=1)
        model.best_iteration(train, valid, rounds=10)
        assert model.models == []


class TestParams:
    def test_reports_the_hyperparameters_and_the_switches(self, cols):
        model = BoostedLogVolume(
            cols, params={"max_depth": 3}, seeds=(0, 1),
            objective="tweedie", anchor="log_v_ewm20", recency_halflife=4.0,
        )
        params = model.params()
        assert params["max_depth"] == 3
        assert params["n_seeds"] == 2
        assert params["objective"] == "tweedie"
        assert params["anchor"] == "log_v_ewm20"
        assert params["recency_halflife"] == 4.0

    def test_absent_switches_are_reported_as_none_and_zero(self, cols):
        params = BoostedLogVolume(cols).params()
        assert params["anchor"] == "none"
        assert params["recency_halflife"] == 0

    def test_every_default_hyperparameter_is_reported(self, cols):
        assert set(DEFAULT_PARAMS) <= set(BoostedLogVolume(cols).params())


class TestBoostingFromSelected:
    def test_none_selection_falls_back_to_defaults(self, cols):
        model = boosting_from_selected(cols, None, seeds=(0,))
        assert model.objective == "squarederror"
        assert model.anchor is None
        assert model.recency_halflife is None

    def test_switches_are_lifted_out_of_the_hyperparameters(self, cols):
        selected = {"objective": "tweedie", "anchor": "log_v_ewm20",
                    "recency_halflife": 8, "max_depth": 3}
        model = boosting_from_selected(cols, selected, seeds=(0, 1))
        assert model.objective == "tweedie"
        assert model.anchor == "log_v_ewm20"
        assert model.recency_halflife == 8.0
        assert model.hyperparams["max_depth"] == 3
        assert "objective" not in model.hyperparams
        assert "anchor" not in model.hyperparams
        assert "recency_halflife" not in model.hyperparams

    def test_the_none_anchor_string_means_no_anchor(self, cols):
        assert boosting_from_selected(cols, {"anchor": "none"}, seeds=(0,)).anchor is None

    def test_a_zero_halflife_means_no_recency_weighting(self, cols):
        model = boosting_from_selected(cols, {"recency_halflife": 0}, seeds=(0,))
        assert model.recency_halflife is None

    def test_the_selection_mapping_is_not_mutated(self, cols):
        selected = {"objective": "tweedie", "max_depth": 3}
        boosting_from_selected(cols, selected, seeds=(0,))
        assert selected == {"objective": "tweedie", "max_depth": 3}

    def test_seeds_and_jobs_are_forwarded(self, cols):
        model = boosting_from_selected(cols, {}, seeds=(4, 5, 6), n_jobs=2)
        assert model.seeds == [4, 5, 6]
        assert model.n_jobs == 2

    def test_the_result_fits_and_predicts(self, cols, train):
        model = boosting_from_selected(
            cols, {"n_estimators": 10, "max_depth": 2}, seeds=(0,), n_jobs=1
        ).fit(train)
        assert np.all(model.predict(train) > 0)

    def test_it_round_trips_a_params_dictionary(self, cols, train):
        original = BoostedLogVolume(
            cols, params={"max_depth": 3}, seeds=(0,), objective="tweedie",
            anchor="log_v_ewm20", recency_halflife=4.0, n_jobs=1,
        )
        selected = {k: v for k, v in original.params().items() if k != "n_seeds"}
        rebuilt = boosting_from_selected(cols, selected, seeds=(0,), n_jobs=1)
        assert rebuilt.objective == original.objective
        assert rebuilt.anchor == original.anchor
        assert rebuilt.recency_halflife == original.recency_halflife
        assert rebuilt.hyperparams["max_depth"] == 3


class TestShapValues:
    """TreeSHAP is exact, so these assert equalities rather than tendencies."""

    def test_one_column_per_feature_plus_the_base(self, cols, train):
        assert fitted(cols, train).shap_values(train).shape == (len(train), len(cols) + 1)

    def test_contributions_sum_to_the_margin(self, cols, train):
        model = fitted(cols, train)
        total = model.shap_values(train).sum(axis=1)
        assert total == pytest.approx(model.margin(train), abs=1e-4)

    def test_the_ensemble_decomposition_is_the_mean_of_the_seeds(self, cols, train):
        # The property that makes averaging across seeds exact rather than an
        # approximation: SHAP is additive, so the mean of the decompositions
        # decomposes the mean of the margins.
        ensemble = BoostedLogVolume(cols, params=FAST, seeds=(0, 1, 2), n_jobs=1)
        ensemble.fit(train)
        singles = []
        for seed in (0, 1, 2):
            one = BoostedLogVolume(cols, params=FAST, seeds=(seed,), n_jobs=1)
            singles.append(one.fit(train).shap_values(train))
        assert ensemble.shap_values(train) == pytest.approx(
            np.mean(singles, axis=0), abs=1e-5
        )

    def test_the_base_value_is_the_same_for_every_row(self, cols, train):
        base = fitted(cols, train).shap_values(train)[:, -1]
        assert base == pytest.approx(np.full(len(train), base[0]))

    def test_an_unfitted_model_refuses(self, cols, train):
        with pytest.raises(RuntimeError, match="not fitted"):
            BoostedLogVolume(cols).shap_values(train)

    def test_the_table_is_named_and_indexed_like_the_frame(self, cols, train):
        table = fitted(cols, train).shap_table(train)
        assert list(table.columns) == [*cols, "base_value"]
        assert table.index.equals(train.index)

    def test_the_table_carries_the_same_numbers_as_the_array(self, cols, train):
        model = fitted(cols, train)
        assert model.shap_table(train).to_numpy() == pytest.approx(
            model.shap_values(train)
        )


class TestMargin:
    def test_one_value_per_row(self, cols, train):
        assert fitted(cols, train).margin(train).shape == (len(train),)

    def test_an_unfitted_model_refuses(self, cols, train):
        with pytest.raises(RuntimeError, match="not fitted"):
            BoostedLogVolume(cols).margin(train)

    def test_without_an_anchor_the_margin_is_the_log_prediction(self, cols, train):
        # `_to_log` is the identity for `squarederror`, and with no anchor there
        # is no offset to add back, so the two coincide.
        model = fitted(cols, train)
        assert model.margin(train) == pytest.approx(model._predict_log(train), abs=1e-5)

    def test_an_anchor_offsets_the_log_prediction(self, cols, train):
        model = fitted(cols, train, anchor=DEFAULT_ANCHOR)
        assert model._predict_log(train) == pytest.approx(
            model.margin(train) + train[DEFAULT_ANCHOR].to_numpy(), abs=1e-5
        )
