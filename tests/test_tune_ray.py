from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from volume_forecast import tune_ray
from volume_forecast.models.baselines import SmootherBlend
from volume_forecast.tune_ray import (
    FOLD_ATTR,
    HALFLIFE_COMPLEXITY,
    INTEGER_PARAMS,
    METRIC,
    MODE,
    SearchSpec,
    _anchor,
    _halflife,
    _scheduler,
    _search_algorithm,
    _trial_frames,
    clean_config,
    early_stopping_probe,
    json_safe,
    run_folds,
    switch_complexity,
)


def needs_ray():
    """Ray is an optional extra (requirements-tune.txt), so gate on it."""
    return pytest.importorskip("ray", reason="ray[tune] is an optional dependency")


class TestCleanConfig:
    def test_numpy_scalars_become_python_scalars(self):
        cleaned = clean_config({"subsample": np.float64(0.75), "max_depth": np.int64(3)})
        assert isinstance(cleaned["subsample"], float)
        assert isinstance(cleaned["max_depth"], int)

    def test_quniform_noise_is_rounded_away(self):
        assert clean_config({"subsample": 0.6000000000000001})["subsample"] == 0.6

    def test_floats_are_rounded_to_six_places(self):
        assert clean_config({"reg_lambda": 0.12345678})["reg_lambda"] == 0.123457

    @pytest.mark.parametrize("key", sorted(INTEGER_PARAMS))
    def test_integer_parameters_are_rounded_to_integers(self, key):
        cleaned = clean_config({key: 3.7})
        assert cleaned[key] == 4
        assert isinstance(cleaned[key], int)

    def test_integer_parameters_round_half_to_even(self):
        assert clean_config({"max_depth": 2.5})["max_depth"] == 2

    def test_integers_stay_integers(self):
        assert clean_config({"max_depth": 5})["max_depth"] == 5

    def test_booleans_are_left_alone(self):
        cleaned = clean_config({"use_exog": True})
        assert cleaned["use_exog"] is True

    def test_a_boolean_named_like_an_integer_parameter_is_not_coerced(self):
        assert clean_config({"p": True})["p"] is True

    def test_strings_pass_through(self):
        assert clean_config({"objective": "tweedie"})["objective"] == "tweedie"

    def test_none_passes_through(self):
        assert clean_config({"anchor": None})["anchor"] is None

    def test_keys_are_preserved(self):
        config = {"a": 1, "b": "x", "c": 2.5}
        assert list(clean_config(config)) == list(config)

    def test_the_input_is_not_mutated(self):
        config = {"subsample": 0.6000000000000001}
        clean_config(config)
        assert config["subsample"] == 0.6000000000000001

    def test_cleaning_is_idempotent(self):
        config = {"subsample": 0.6000000000000001, "max_depth": 3.2, "objective": "t"}
        once = clean_config(config)
        assert clean_config(once) == once

    def test_an_empty_config_stays_empty(self):
        assert clean_config({}) == {}

    def test_json_safe_is_the_same_normalisation(self):
        config = {"subsample": np.float64(0.6000000000000001), "max_depth": 3.2}
        assert json_safe(config) == clean_config(config)

    def test_json_safe_output_serialises(self):
        import json

        assert json.loads(json.dumps(json_safe({"a": np.float64(0.5)}))) == {"a": 0.5}


class TestSwitchHelpers:
    def test_the_none_string_means_no_anchor(self):
        assert _anchor("none") is None

    def test_none_means_no_anchor(self):
        assert _anchor(None) is None

    def test_a_column_name_is_kept(self):
        assert _anchor("log_v_ewm20") == "log_v_ewm20"

    def test_zero_halflife_means_no_recency_weighting(self):
        assert _halflife(0) is None

    def test_none_halflife_means_no_recency_weighting(self):
        assert _halflife(None) is None

    def test_a_halflife_is_returned_as_a_float(self):
        assert _halflife(8) == 8.0
        assert isinstance(_halflife(8), float)

    def test_the_halflife_complexity_ladder(self):
        assert HALFLIFE_COMPLEXITY == {0: 0, 8: 1, 4: 2}


class TestSwitchComplexity:
    def test_a_plain_configuration_costs_nothing(self):
        assert switch_complexity({}) == 0

    def test_defaults_cost_nothing(self):
        assert switch_complexity(
            {"anchor": "none", "objective": "squarederror", "recency_halflife": 0}
        ) == 0

    def test_an_anchor_costs_one(self):
        assert switch_complexity({"anchor": "log_v_ewm20"}) == 1

    def test_a_non_default_objective_costs_one(self):
        assert switch_complexity({"objective": "tweedie"}) == 1

    def test_a_long_halflife_costs_one_and_a_short_one_costs_two(self):
        assert switch_complexity({"recency_halflife": 8}) == 1
        assert switch_complexity({"recency_halflife": 4}) == 2

    def test_the_switches_add_up(self):
        assert switch_complexity({
            "anchor": "log_v_ewm20", "objective": "tweedie", "recency_halflife": 4
        }) == 4

    def test_an_unknown_halflife_is_rejected(self):
        with pytest.raises(KeyError):
            switch_complexity({"recency_halflife": 3})

    def test_it_matches_the_grid_search_penalty(self):
        # script 03 carries the same ladder; the two searches must agree.
        import importlib.util
        from pathlib import Path

        from volume_forecast import PROJECT_ROOT

        spec = importlib.util.spec_from_file_location(
            "cv_script", Path(PROJECT_ROOT) / "scripts" / "03_cross_validate.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = {"anchor": "log_v_ewm20", "objective": "tweedie", "recency_halflife": 8}
        assert module.switch_complexity(config) == switch_complexity(config)


class TestRunFolds:
    @pytest.fixture
    def folds(self):
        rng = np.random.default_rng(0)
        out = []
        for year in (2015, 2016, 2017):
            today = np.exp(rng.normal(20.0, 0.3, 80))
            frame = pd.DataFrame({
                "v_today": today,
                "v_next": today * np.exp(rng.normal(0.0, 0.1, 80)),
                "log_v_ewm5": np.log(today),
            })
            out.append((year, frame.iloc[:40], frame.iloc[40:]))
        return out

    @pytest.fixture
    def reports(self, monkeypatch):
        captured: list[dict[str, Any]] = []
        monkeypatch.setattr(tune_ray, "report_metrics", captured.append)
        return captured

    def factory(self, config, _frame):
        return SmootherBlend(halflife=int(config["halflife"]), lam=float(config["lam"]))

    def test_one_report_per_fold(self, folds, reports):
        run_folds({"halflife": 5, "lam": 0.7}, self.factory, folds)
        assert len(reports) == len(folds)

    def test_the_fold_counter_increments_from_one(self, folds, reports):
        run_folds({"halflife": 5, "lam": 0.7}, self.factory, folds)
        assert [r[FOLD_ATTR] for r in reports] == [1, 2, 3]

    def test_the_validation_year_is_reported(self, folds, reports):
        run_folds({"halflife": 5, "lam": 0.7}, self.factory, folds)
        assert [r["validation_year"] for r in reports] == [2015, 2016, 2017]

    def test_the_reported_metric_is_the_running_mean(self, folds, reports):
        run_folds({"halflife": 5, "lam": 0.7}, self.factory, folds)
        per_fold = [r["fold_r2"] for r in reports]
        for index, report in enumerate(reports, start=1):
            assert report[METRIC] == pytest.approx(float(np.mean(per_fold[:index])))

    def test_the_running_skill_is_reported_too(self, folds, reports):
        run_folds({"halflife": 5, "lam": 0.7}, self.factory, folds)
        per_fold = [r["fold_skill"] for r in reports]
        assert reports[-1]["mean_skill"] == pytest.approx(float(np.mean(per_fold)))

    def test_only_the_last_fold_is_flagged_complete(self, folds, reports):
        run_folds({"halflife": 5, "lam": 0.7}, self.factory, folds)
        assert [r["completed"] for r in reports] == [0.0, 0.0, 1.0]

    def test_every_reported_value_is_a_scalar(self, folds, reports):
        run_folds({"halflife": 5, "lam": 0.7}, self.factory, folds)
        for report in reports:
            assert all(np.isscalar(v) for v in report.values())

    def test_the_configuration_is_cleaned_before_use(self, folds, reports):
        seen: list[dict[str, Any]] = []

        def factory(config, _frame):
            seen.append(config)
            return SmootherBlend(halflife=int(config["halflife"]), lam=config["lam"])

        run_folds({"halflife": 5.0, "lam": 0.7000000000001}, factory, folds)
        assert seen[0]["halflife"] == 5
        assert seen[0]["lam"] == 0.7

    def test_the_factory_sees_the_fit_frame(self, folds, reports):
        widths: list[int] = []

        def factory(config, frame):
            widths.append(len(frame))
            return SmootherBlend(halflife=int(config["halflife"]), lam=config["lam"])

        run_folds({"halflife": 5, "lam": 0.7}, factory, folds)
        assert widths == [len(fit) for _, fit, _ in folds]

    def test_a_single_fold_reports_once_and_completes(self, folds, reports):
        run_folds({"halflife": 5, "lam": 0.7}, self.factory, folds[:1])
        assert len(reports) == 1
        assert reports[0]["completed"] == 1.0


def fake_result(config: dict[str, Any], scores, skills, years, trial: str = "t0"):
    history = None
    if scores is not None:
        history = pd.DataFrame(
            {"fold_r2": scores, "fold_skill": skills, "validation_year": years}
        )
    return SimpleNamespace(
        config=config, metrics_dataframe=history, path=f"/ray/exp/{trial}"
    )


@pytest.fixture
def spec() -> SearchSpec:
    return SearchSpec(
        model="M1_smoother", family="smoother", space={},
        factory=lambda p, f: SmootherBlend(),
        complexity_of=lambda p: 1.0 - float(p.get("lam", 0.0)),
        num_samples=4,
    )


class TestTrialFrames:
    def test_a_complete_trial_becomes_a_candidate(self, spec):
        results = [fake_result({"lam": 0.5}, [0.1, 0.2], [0.3, 0.4], [2015, 2016])]
        _, _, candidates = _trial_frames(spec, results, n_folds=2)
        assert len(candidates) == 1
        assert candidates[0].mean_r2 == pytest.approx(0.15)

    def test_a_pruned_trial_is_not_a_candidate(self, spec):
        results = [fake_result({"lam": 0.5}, [0.1], [0.3], [2015])]
        _, config_frame, candidates = _trial_frames(spec, results, n_folds=2)
        assert candidates == []
        assert bool(config_frame["pruned"].iloc[0])

    def test_a_complete_trial_is_not_flagged_pruned(self, spec):
        results = [fake_result({"lam": 0.5}, [0.1, 0.2], [0.3, 0.4], [2015, 2016])]
        _, config_frame, _ = _trial_frames(spec, results, n_folds=2)
        assert not bool(config_frame["pruned"].iloc[0])

    def test_one_fold_row_per_reported_fold(self, spec):
        results = [
            fake_result({"lam": 0.5}, [0.1, 0.2], [0.3, 0.4], [2015, 2016], "a"),
            fake_result({"lam": 0.9}, [0.05], [0.1], [2015], "b"),
        ]
        fold_frame, _, _ = _trial_frames(spec, results, n_folds=2)
        assert len(fold_frame) == 3

    def test_one_config_row_per_trial(self, spec):
        results = [
            fake_result({"lam": 0.5}, [0.1, 0.2], [0.3, 0.4], [2015, 2016], "a"),
            fake_result({"lam": 0.9}, [0.05], [0.1], [2015], "b"),
        ]
        _, config_frame, _ = _trial_frames(spec, results, n_folds=2)
        assert len(config_frame) == 2

    def test_the_trial_id_is_taken_from_the_path(self, spec):
        results = [fake_result({"lam": 0.5}, [0.1, 0.2], [0.3, 0.4], [2015, 2016], "xyz")]
        fold_frame, config_frame, _ = _trial_frames(spec, results, n_folds=2)
        assert set(fold_frame["trial_id"]) == {"xyz"}
        assert set(config_frame["trial_id"]) == {"xyz"}

    def test_the_spec_metadata_is_stamped_on_both_tables(self, spec):
        results = [fake_result({"lam": 0.5}, [0.1, 0.2], [0.3, 0.4], [2015, 2016])]
        fold_frame, config_frame, _ = _trial_frames(spec, results, n_folds=2)
        for frame in (fold_frame, config_frame):
            assert set(frame["model"]) == {"M1_smoother"}
            assert set(frame["family"]) == {"smoother"}
            assert set(frame["stage"]) == {"ray"}

    def test_parameters_are_flattened_into_the_tables(self, spec):
        results = [fake_result({"lam": 0.5}, [0.1, 0.2], [0.3, 0.4], [2015, 2016])]
        fold_frame, config_frame, _ = _trial_frames(spec, results, n_folds=2)
        assert fold_frame["lam"].tolist() == [0.5, 0.5]
        assert config_frame["lam"].tolist() == [0.5]

    def test_complexity_comes_from_the_spec(self, spec):
        results = [fake_result({"lam": 0.25}, [0.1, 0.2], [0.3, 0.4], [2015, 2016])]
        _, config_frame, candidates = _trial_frames(spec, results, n_folds=2)
        assert config_frame["complexity"].iloc[0] == pytest.approx(0.75)
        assert candidates[0].complexity == pytest.approx(0.75)

    def test_a_trial_that_never_reported_is_handled(self, spec):
        results = [fake_result({"lam": 0.5}, None, None, None)]
        fold_frame, config_frame, candidates = _trial_frames(spec, results, n_folds=2)
        assert fold_frame.empty
        assert candidates == []
        assert np.isnan(config_frame["mean_r2"].iloc[0])
        assert np.isnan(config_frame["mean_skill"].iloc[0])
        assert config_frame["n_folds"].iloc[0] == 0

    def test_the_config_is_normalised_before_labelling(self, spec):
        results = [fake_result({"lam": 0.5000000000001}, [0.1, 0.2], [0.3, 0.4],
                               [2015, 2016])]
        _, config_frame, _ = _trial_frames(spec, results, n_folds=2)
        assert config_frame["config"].iloc[0] == "lam=0.5"

    def test_no_results_gives_empty_tables(self, spec):
        fold_frame, config_frame, candidates = _trial_frames(spec, [], n_folds=2)
        assert fold_frame.empty and config_frame.empty and candidates == []

    def test_fold_rows_carry_the_reported_years_and_scores(self, spec):
        results = [fake_result({"lam": 0.5}, [0.1, 0.2], [0.3, 0.4], [2015, 2016])]
        fold_frame, _, _ = _trial_frames(spec, results, n_folds=2)
        assert fold_frame["validation_year"].tolist() == [2015, 2016]
        assert fold_frame["r2"].tolist() == [0.1, 0.2]
        assert fold_frame["skill"].tolist() == [0.3, 0.4]


class TestSearchSpec:
    def test_it_is_immutable(self, spec):
        with pytest.raises(FrozenInstanceError):
            spec.model = "other"  # type: ignore[misc]

    def test_the_stage_defaults_to_ray(self, spec):
        assert spec.stage == "ray"

    def test_finalize_is_optional(self, spec):
        assert spec.finalize is None

    def test_the_tuned_metric_is_maximised(self):
        assert (METRIC, MODE) == ("mean_r2", "max")

    def test_the_time_attribute_is_the_fold_counter(self):
        assert FOLD_ATTR == "folds_done"


class TestSearchAlgorithm:
    def test_an_unknown_sampler_is_rejected(self):
        with pytest.raises(ValueError, match="unknown search algorithm"):
            _search_algorithm("grid", seed=0)

    def test_the_error_names_the_supported_samplers(self):
        with pytest.raises(ValueError, match="optuna.*random"):
            _search_algorithm("grid", seed=0)

    def test_random_builds_the_basic_variant_generator(self):
        needs_ray()
        from ray.tune.search.basic_variant import BasicVariantGenerator

        assert isinstance(_search_algorithm("random", seed=1), BasicVariantGenerator)

    def test_optuna_builds_the_tpe_sampler(self):
        needs_ray()
        pytest.importorskip("optuna")
        from ray.tune.search.optuna import OptunaSearch

        assert isinstance(_search_algorithm("optuna", seed=1), OptunaSearch)


class TestScheduler:
    def test_asha_is_the_default(self):
        needs_ray()
        from ray.tune.schedulers import ASHAScheduler

        assert isinstance(_scheduler({}, n_folds=6), ASHAScheduler)

    def test_asha_can_be_switched_off(self):
        needs_ray()
        from ray.tune.schedulers import FIFOScheduler

        assert isinstance(_scheduler({"asha": False}, n_folds=6), FIFOScheduler)

    def test_asha_measures_progress_in_folds(self):
        needs_ray()
        scheduler = _scheduler({"grace_period": 3, "reduction_factor": 3}, n_folds=6)
        assert scheduler._time_attr == FOLD_ATTR
        assert scheduler._max_t == 6
        assert scheduler._reduction_factor == 3

    def test_no_trial_is_stopped_before_the_grace_period(self):
        needs_ray()
        scheduler = _scheduler({"grace_period": 2, "reduction_factor": 2}, n_folds=6)
        milestones = [rung[0] for rung in scheduler._brackets[0]._rungs]
        assert min(milestones) == 2

    def test_the_defaults_match_the_shipped_configuration(self):
        needs_ray()
        scheduler = _scheduler({}, n_folds=6)
        assert scheduler._reduction_factor == 2
        assert min(rung[0] for rung in scheduler._brackets[0]._rungs) == 2


class TestMlflowCallbacks:
    def test_no_tracking_uri_means_no_callbacks(self):
        assert tune_ray._mlflow_callbacks({}, "experiment") == []

    def test_an_empty_tracking_uri_means_no_callbacks(self):
        assert tune_ray._mlflow_callbacks({"mlflow_tracking_uri": ""}, "e") == []

    def test_a_tracking_uri_builds_one_callback(self):
        needs_ray()
        pytest.importorskip("mlflow")
        callbacks = tune_ray._mlflow_callbacks(
            {"mlflow_tracking_uri": "http://127.0.0.1:5000"}, "experiment"
        )
        assert len(callbacks) == 1


class TestSearchSpaces:
    def test_the_smoother_space_covers_the_configured_halflives(self):
        needs_ray()
        spec = tune_ray.smoother_spec({"m1_halflives": [5, 20]}, num_samples=10)
        assert spec.model == "M1_smoother"
        assert set(spec.space) == {"halflife", "lam"}
        assert spec.num_samples == 10

    def test_the_smoother_factory_builds_a_blend(self):
        needs_ray()
        spec = tune_ray.smoother_spec({"m1_halflives": [5]}, num_samples=1)
        model = spec.factory({"halflife": 5, "lam": 0.4}, pd.DataFrame())
        assert isinstance(model, SmootherBlend)
        assert model.params() == {"halflife": 5, "lam": 0.4}

    def test_the_smoother_penalises_leaning_on_the_smoother(self):
        needs_ray()
        spec = tune_ray.smoother_spec({"m1_halflives": [5]}, num_samples=1)
        assert spec.complexity_of({"lam": 1.0}) == 0.0
        assert spec.complexity_of({"lam": 0.0}) == 1.0

    def test_the_ols_search_never_exceeds_its_one_dimensional_grid(self):
        needs_ray()
        spec = tune_ray.ols_spec({"m2_max_lags": [1, 2, 3]}, num_samples=50)
        assert spec.num_samples == 3

    def test_the_ols_factory_builds_a_lag_model(self, small_features):
        needs_ray()
        from volume_forecast.models.linear import OlsLogModel

        spec = tune_ray.ols_spec({"m2_max_lags": [1, 2]}, num_samples=2)
        model = spec.factory({"max_lag": 2}, small_features)
        assert isinstance(model, OlsLogModel)
        assert model.columns == ["log_v", "log_v_lag1", "log_v_lag2"]

    def test_more_lags_cost_more(self):
        needs_ray()
        spec = tune_ray.ols_spec({"m2_max_lags": [1, 5]}, num_samples=2)
        assert spec.complexity_of({"max_lag": 5}) > spec.complexity_of({"max_lag": 1})

    def test_the_arx_grid_is_orders_times_the_exog_switch(self):
        needs_ray()
        spec = tune_ray.arx_spec({"m3_orders": [1, 2, 3]}, num_samples=99)
        assert spec.num_samples == 6

    def test_the_arx_factory_honours_the_exog_switch(self):
        needs_ray()
        from volume_forecast.models.timeseries import DEFAULT_EXOG, ArxLogVolume

        spec = tune_ray.arx_spec({"m3_orders": [3]}, num_samples=1)
        with_exog = spec.factory({"p": 3, "use_exog": True}, pd.DataFrame())
        without = spec.factory({"p": 3, "use_exog": False}, pd.DataFrame())
        assert isinstance(with_exog, ArxLogVolume)
        assert with_exog.exog == list(DEFAULT_EXOG)
        assert without.exog == []

    def test_the_arx_complexity_adds_a_point_for_the_exog_block(self):
        needs_ray()
        spec = tune_ray.arx_spec({"m3_orders": [3]}, num_samples=1)
        assert spec.complexity_of({"p": 3, "use_exog": True}) == 4.0
        assert spec.complexity_of({"p": 3, "use_exog": False}) == 3.0

    @pytest.fixture
    def boosting(self):
        needs_ray()
        mcfg = {
            "objectives": ["squarederror", "tweedie"],
            "anchors": ["none", "log_v_ewm20"],
            "recency_halflives": [0, 8],
        }
        trees = {
            ("squarederror", "none"): 100, ("squarederror", "log_v_ewm20"): 120,
            ("tweedie", "none"): 140, ("tweedie", "log_v_ewm20"): 160,
        }
        return tune_ray.boosting_spec(
            mcfg, ["log_v", "log_v_ewm20"], trees, seed=0, num_samples=8, n_jobs=1
        )

    def test_the_boosting_space_covers_the_switches_and_the_tree_shape(self, boosting):
        assert {"objective", "anchor", "recency_halflife", "max_depth",
                "learning_rate"} <= set(boosting.space)

    def test_the_tree_budget_is_not_sampled(self, boosting):
        assert "n_estimators" not in boosting.space

    def test_the_factory_reads_the_tree_budget_from_the_probe(self, boosting):
        model = boosting.factory(
            {"objective": "tweedie", "anchor": "none", "recency_halflife": 0,
             "max_depth": 3}, pd.DataFrame(),
        )
        assert model.hyperparams["n_estimators"] == 140
        assert model.hyperparams["max_depth"] == 3

    def test_the_factory_keeps_the_switches_out_of_the_hyperparameters(self, boosting):
        model = boosting.factory(
            {"objective": "tweedie", "anchor": "log_v_ewm20", "recency_halflife": 8,
             "max_depth": 3}, pd.DataFrame(),
        )
        assert model.objective == "tweedie"
        assert model.anchor == "log_v_ewm20"
        assert model.recency_halflife == 8.0
        assert "objective" not in model.hyperparams
        assert "anchor" not in model.hyperparams

    def test_an_explicit_tree_count_overrides_the_probe(self, boosting):
        model = boosting.factory(
            {"objective": "tweedie", "anchor": "none", "recency_halflife": 0,
             "max_depth": 2, "n_estimators": 42}, pd.DataFrame(),
        )
        assert model.hyperparams["n_estimators"] == 42

    def test_finalize_records_the_probe_budget(self, boosting):
        params = boosting.finalize(
            {"objective": "squarederror", "anchor": "log_v_ewm20", "max_depth": 2}
        )
        assert params["n_estimators"] == 120
        assert params["max_depth"] == 2

    def test_complexity_is_depth_plus_the_switch_penalty(self, boosting):
        config = {"max_depth": 4, "anchor": "log_v_ewm20", "objective": "tweedie",
                  "recency_halflife": 8}
        assert boosting.complexity_of(config) == 4.0 + 3.0

    def test_the_seed_is_forwarded_to_the_ensemble(self, boosting):
        model = boosting.factory(
            {"objective": "squarederror", "anchor": "none", "recency_halflife": 0,
             "max_depth": 2}, pd.DataFrame(),
        )
        assert model.seeds == [0]
        assert model.n_jobs == 1


class TestEarlyStoppingProbe:
    def test_one_entry_per_objective_and_anchor(self, small_features):
        folds = [(2013, small_features.iloc[:400], small_features.iloc[400:600])]
        mcfg = {"objectives": ["squarederror"], "anchors": ["none", "log_v_ewm20"]}
        trees, table = early_stopping_probe(
            ["log_v", "log_v_lag1", "log_v_ewm20"], folds, mcfg, seed=0, n_jobs=1
        )
        assert set(trees) == {("squarederror", "none"), ("squarederror", "log_v_ewm20")}
        assert len(table) == 2

    def test_the_table_documents_the_probe(self, small_features):
        folds = [(2013, small_features.iloc[:400], small_features.iloc[400:600])]
        mcfg = {"objectives": ["squarederror"], "anchors": ["none"]}
        _, table = early_stopping_probe(
            ["log_v", "log_v_lag1"], folds, mcfg, seed=0, n_jobs=1
        )
        assert list(table.columns) == [
            "objective", "anchor", "median_best_iteration", "n_estimators", "per_fold"
        ]

    def test_the_budget_is_ten_percent_above_the_median(self, small_features):
        folds = [
            (2013, small_features.iloc[:300], small_features.iloc[300:450]),
            (2014, small_features.iloc[:450], small_features.iloc[450:600]),
        ]
        mcfg = {"objectives": ["squarederror"], "anchors": ["none"]}
        trees, table = early_stopping_probe(
            ["log_v", "log_v_lag1"], folds, mcfg, seed=0, n_jobs=1
        )
        median = table["median_best_iteration"].iloc[0]
        assert trees[("squarederror", "none")] == int(median * 1.1)

    def test_every_budget_is_positive(self, small_features):
        folds = [(2013, small_features.iloc[:400], small_features.iloc[400:600])]
        mcfg = {"objectives": ["squarederror"], "anchors": ["none"]}
        trees, _ = early_stopping_probe(
            ["log_v", "log_v_lag1"], folds, mcfg, seed=0, n_jobs=1
        )
        assert all(value >= 1 for value in trees.values())

    def test_the_per_fold_counts_are_recorded(self, small_features):
        folds = [
            (2013, small_features.iloc[:300], small_features.iloc[300:450]),
            (2014, small_features.iloc[:450], small_features.iloc[450:600]),
        ]
        mcfg = {"objectives": ["squarederror"], "anchors": ["none"]}
        _, table = early_stopping_probe(
            ["log_v", "log_v_lag1"], folds, mcfg, seed=0, n_jobs=1
        )
        assert len(table["per_fold"].iloc[0].split(";")) == 2


@pytest.mark.slow
class TestTuneModelEndToEnd:
    """One real (tiny) Ray search, to prove the driver wiring holds together."""

    @pytest.fixture(scope="class")
    def searched(self, small_features):
        needs_ray()
        import ray

        folds = [
            (2013, small_features.iloc[:300], small_features.iloc[300:450]),
            (2014, small_features.iloc[:450], small_features.iloc[450:600]),
        ]
        spec = tune_ray.smoother_spec({"m1_halflives": [5, 20]}, num_samples=4)
        tcfg = {
            "search_alg": "random", "asha": False, "cpus_per_trial": 1,
            "mlflow_tracking_uri": None, "verbose": 0, "max_concurrent_trials": 2,
        }
        # Ray trials run in separate processes that do not inherit pytest's
        # sys.path, so the package has to be put on theirs explicitly.
        from conftest import SRC

        ray.init(
            num_cpus=2, include_dashboard=False, ignore_reinit_error=True,
            log_to_driver=False, configure_logging=False,
            runtime_env={"env_vars": {"PYTHONPATH": str(SRC)}},
        )
        try:
            import tempfile

            with tempfile.TemporaryDirectory() as storage:
                yield tune_ray.tune_model(spec, folds, tcfg, seed=0, storage_path=storage)
        finally:
            ray.shutdown()

    def test_it_returns_parameters_and_two_tables(self, searched):
        params, fold_frame, config_frame = searched
        assert set(params) == {"halflife", "lam"}
        assert isinstance(fold_frame, pd.DataFrame)
        assert isinstance(config_frame, pd.DataFrame)

    def test_every_trial_is_summarised(self, searched):
        _, _, config_frame = searched
        assert len(config_frame) == 4

    def test_without_asha_every_trial_runs_all_folds(self, searched):
        _, _, config_frame = searched
        assert set(config_frame["n_folds"]) == {2}
        assert not config_frame["pruned"].any()

    def test_one_fold_row_per_trial_and_fold(self, searched):
        _, fold_frame, _ = searched
        assert len(fold_frame) == 8

    def test_exactly_one_configuration_is_selected(self, searched):
        _, fold_frame, config_frame = searched
        assert config_frame["selected"].sum() == 1
        assert fold_frame["selected"].sum() == 2

    def test_the_selected_parameters_are_usable(self, searched, small_features):
        params, _, _ = searched
        model = SmootherBlend(halflife=int(params["halflife"]), lam=float(params["lam"]))
        assert np.all(model.predict(small_features) > 0)

    def test_the_parameters_are_json_safe(self, searched):
        import json

        params, _, _ = searched
        assert json.loads(json.dumps(params)) == params


class TestTuneModelGuards:
    """The selection guard, exercised against a stubbed Tuner (no cluster)."""

    @staticmethod
    def stub_tuner(monkeypatch, results):
        ray_tune = pytest.importorskip("ray").tune

        class StubTuner:
            def __init__(self, *args, **kwargs):
                self.kwargs = kwargs

            def fit(self):
                return results

        monkeypatch.setattr(ray_tune, "Tuner", StubTuner)

    def test_a_search_where_every_trial_was_pruned_is_an_error(
        self, monkeypatch, spec, tmp_path
    ):
        self.stub_tuner(monkeypatch, [fake_result({"lam": 0.5}, [0.1], [0.2], [2013])])
        with pytest.raises(RuntimeError, match="no trial completed all 2 folds"):
            tune_ray.tune_model(spec, [(2013, None, None), (2014, None, None)],
                                {"verbose": 0}, seed=0, storage_path=str(tmp_path))

    def test_the_error_suggests_how_to_loosen_asha(self, monkeypatch, spec, tmp_path):
        self.stub_tuner(monkeypatch, [fake_result({"lam": 0.5}, [0.1], [0.2], [2013])])
        with pytest.raises(RuntimeError, match="reduction_factor|grace_period"):
            tune_ray.tune_model(spec, [(2013, None, None), (2014, None, None)],
                                {"verbose": 0}, seed=0, storage_path=str(tmp_path))

    def test_the_one_standard_error_rule_picks_the_simplest_complete_trial(
        self, monkeypatch, spec, tmp_path
    ):
        results = [
            fake_result({"lam": 0.2}, [0.50, 0.60], [0.1, 0.1], [2013, 2014], "best"),
            fake_result({"lam": 0.9}, [0.48, 0.58], [0.1, 0.1], [2013, 2014], "simple"),
        ]
        self.stub_tuner(monkeypatch, results)
        params, fold_frame, config_frame = tune_ray.tune_model(
            spec, [(2013, None, None), (2014, None, None)], {"verbose": 0},
            seed=0, storage_path=str(tmp_path),
        )
        # complexity_of is 1 - lam, so the lam=0.9 trial is the simpler one.
        assert params == {"lam": 0.9}
        assert config_frame.loc[config_frame["trial_id"] == "simple", "selected"].all()
        assert fold_frame["selected"].sum() == 2

    def test_finalize_is_applied_to_the_selected_parameters(
        self, monkeypatch, tmp_path
    ):
        spec = SearchSpec(
            model="M4_xgboost", family="boosting", space={},
            factory=lambda p, f: None, complexity_of=lambda p: 0.0, num_samples=1,
            finalize=lambda p: {**p, "n_estimators": 250},
        )
        self.stub_tuner(
            monkeypatch,
            [fake_result({"lam": 0.5}, [0.5, 0.6], [0.1, 0.1], [2013, 2014])],
        )
        params, _, _ = tune_ray.tune_model(
            spec, [(2013, None, None), (2014, None, None)], {"verbose": 0},
            seed=0, storage_path=str(tmp_path),
        )
        assert params["n_estimators"] == 250
