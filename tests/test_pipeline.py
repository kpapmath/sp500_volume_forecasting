"""End-to-end checks that the pieces fit together on a miniature dataset.

These run the same sequence as the scripts -- build features, split, cross
validate, fit, score -- but on a few hundred synthetic sessions.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices, make_vix

from volume_forecast import PROJECT_ROOT, load_config
from volume_forecast.evaluate import by_period, diebold_mariano, metric_table
from volume_forecast.features import TARGET_DATE, build_from_config, feature_columns
from volume_forecast.models.baselines import Persistence, SmootherBlend
from volume_forecast.models.boosting import boosting_from_selected
from volume_forecast.models.linear import OlsLogModel, lag_columns
from volume_forecast.models.timeseries import DEFAULT_EXOG, ArxLogVolume
from volume_forecast.split import expanding_folds, train_test_split
from volume_forecast.tuning import cross_validate


def load_script(name: str):
    """Import one of the numbered pipeline scripts as a module."""
    spec = importlib.util.spec_from_file_location(
        name.replace(".py", ""), Path(PROJECT_ROOT) / "scripts" / name
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pipeline_cfg() -> dict:
    return {
        "split": {"train_end": "2015-12-31", "test_start": "2016-01-01",
                  "test_end": "2016-12-31", "cv_validation_years": [2014, 2015]},
        "features": {"include_vix": True, "include_fomc": True,
                     "volume_lags": [1, 2, 3], "rolling_windows": [5, 22],
                     "ewma_halflives": [5, 20], "realized_vol_windows": [5, 22]},
    }


@pytest.fixture(scope="module")
def frame(pipeline_cfg) -> pd.DataFrame:
    prices = make_prices("2012-01-03", "2016-12-30", seed=17)
    return build_from_config(prices, pipeline_cfg, vix=make_vix(prices.index))


@pytest.fixture(scope="module")
def ladder(frame, pipeline_cfg):
    split = train_test_split(frame, pipeline_cfg)
    columns = feature_columns(frame)
    models = [
        Persistence(),
        SmootherBlend(halflife=20, lam=0.65),
        OlsLogModel(lag_columns(frame, max_lag=3)),
        ArxLogVolume(p=3, exog=DEFAULT_EXOG),
        boosting_from_selected(
            columns, {"n_estimators": 30, "max_depth": 2, "learning_rate": 0.2},
            seeds=(0, 1), n_jobs=1,
        ),
    ]
    for model in models:
        model.fit(split.train)
    return split, models


class TestSplitting:
    def test_the_split_partitions_the_sample(self, frame, pipeline_cfg):
        split = train_test_split(frame, pipeline_cfg)
        assert len(split.train) > 0 and len(split.test) > 0
        assert len(split.train) + len(split.test) == len(frame)

    def test_training_targets_all_precede_the_test_period(self, frame, pipeline_cfg):
        split = train_test_split(frame, pipeline_cfg)
        assert split.train[TARGET_DATE].max() < split.test[TARGET_DATE].min()

    def test_the_folds_stay_inside_the_training_period(self, frame, pipeline_cfg):
        split = train_test_split(frame, pipeline_cfg)
        folds = list(expanding_folds(split.train, pipeline_cfg["split"]["cv_validation_years"]))
        assert len(folds) == 2
        for _, fit, val in folds:
            assert val[TARGET_DATE].max() <= split.train[TARGET_DATE].max()
            assert fit[TARGET_DATE].max() < val[TARGET_DATE].min()

    def test_no_test_row_leaks_into_a_fold(self, frame, pipeline_cfg):
        split = train_test_split(frame, pipeline_cfg)
        test_dates = set(split.test[TARGET_DATE])
        for _, fit, val in expanding_folds(split.train, [2014, 2015]):
            assert test_dates.isdisjoint(fit[TARGET_DATE])
            assert test_dates.isdisjoint(val[TARGET_DATE])


class TestLadder:
    def test_every_model_predicts_positive_volumes(self, ladder):
        split, models = ladder
        for model in models:
            predicted = model.predict(split.test)
            assert predicted.shape == (len(split.test),), model.name
            assert np.all(predicted > 0), model.name
            assert np.isfinite(predicted).all(), model.name

    def test_model_names_are_unique(self, ladder):
        _, models = ladder
        assert len({m.name for m in models}) == len(models)

    def test_every_model_reports_its_family(self, ladder):
        _, models = ladder
        assert all(isinstance(m.family, str) and m.family for m in models)

    def test_every_model_reports_parameters(self, ladder):
        _, models = ladder
        assert all(isinstance(m.params(), dict) for m in models)

    def test_each_model_beats_a_constant_forecast(self, ladder):
        split, models = ladder
        actual = split.test["v_next"].to_numpy()
        for model in models:
            assert metric_table(actual, model.predict(split.test))["r2"] > 0, model.name

    def test_the_learned_models_beat_persistence(self, ladder):
        split, models = ladder
        actual = split.test["v_next"].to_numpy()
        reference = Persistence().predict(split.test)
        baseline = metric_table(actual, reference)["r2"]
        for model in models[2:]:
            assert metric_table(actual, model.predict(split.test))["r2"] > baseline, (
                model.name
            )

    def test_metric_tables_are_complete(self, ladder):
        split, models = ladder
        actual = split.test["v_next"].to_numpy()
        reference = Persistence().predict(split.test)
        for model in models:
            table = metric_table(actual, model.predict(split.test), reference)
            assert set(table) == {"r2", "rmse", "mae", "mape", "r2_log",
                                  "skill_vs_persistence"}
            assert all(np.isfinite(v) for v in table.values()), model.name

    def test_yearly_breakdown_covers_the_test_period(self, ladder):
        split, models = ladder
        index = pd.DatetimeIndex(split.test[TARGET_DATE])
        actual = pd.Series(split.test["v_next"].to_numpy(), index=index)
        predicted = pd.Series(models[-1].predict(split.test), index=index)
        reference = pd.Series(Persistence().predict(split.test), index=index)
        table = by_period(actual, predicted, reference)
        assert table["period"].tolist() == [2016]

    def test_forecasts_can_be_compared_with_a_dm_test(self, ladder):
        split, models = ladder
        actual = split.test["v_next"].to_numpy()
        stat, pvalue = diebold_mariano(
            actual, Persistence().predict(split.test), models[-1].predict(split.test)
        )
        assert np.isfinite(stat) and 0.0 <= pvalue <= 1.0


class TestCrossValidationStage:
    def test_the_smoother_search_selects_a_configuration(self, frame, pipeline_cfg):
        split = train_test_split(frame, pipeline_cfg)
        folds = list(expanding_folds(split.train, [2014, 2015]))
        grid = [{"halflife": h, "lam": lam} for h in (5, 20) for lam in (0.5, 0.7, 1.0)]
        selected, fold_frame, summary = cross_validate(
            "M1_smoother", "smoother",
            lambda p: SmootherBlend(halflife=p["halflife"], lam=p["lam"]),
            grid, folds, complexity_of=lambda p: 1.0 - p["lam"],
        )
        assert selected.params in grid
        assert len(fold_frame) == len(grid) * len(folds)
        assert summary["selected"].sum() == 1

    def test_the_selected_model_can_be_rebuilt_and_fitted(self, frame, pipeline_cfg):
        split = train_test_split(frame, pipeline_cfg)
        folds = list(expanding_folds(split.train, [2014, 2015]))
        grid = [{"max_lag": n} for n in (1, 3, 5)]
        selected, _, _ = cross_validate(
            "M2_ols_lags", "linear",
            lambda p: OlsLogModel(lag_columns(frame, max_lag=p["max_lag"])),
            grid, folds, complexity_of=lambda p: float(p["max_lag"]),
        )
        rebuilt = OlsLogModel(lag_columns(frame, max_lag=selected.params["max_lag"]))
        rebuilt.fit(split.train)
        assert np.all(rebuilt.predict(split.test) > 0)


class TestScriptHelpers:
    @staticmethod
    @pytest.fixture(scope="class")
    def explore():
        return load_script("01_explore_data.py")

    @staticmethod
    @pytest.fixture(scope="class")
    def prices():
        return make_prices("2013-01-02", "2015-12-31", seed=23)

    def test_event_profile_covers_every_flag_plus_a_total(self, explore, prices):
        table = explore.event_profile(prices)
        assert list(table.columns) == ["event", "n_days", "relative_volume"]
        assert table["event"].iloc[-1] == "all days"
        assert table["n_days"].iloc[-1] == len(prices)

    def test_event_profile_relative_volumes_are_positive(self, explore, prices):
        table = explore.event_profile(prices)
        assert (table["relative_volume"].dropna() > 0).all()

    def test_weekday_profile_has_one_row_per_trading_weekday(self, explore, prices):
        table = explore.weekday_profile(prices)
        assert table["weekday"].tolist() == [
            "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
        ]

    def test_weekday_profile_counts_only_sessions_with_a_trailing_mean(
        self, explore, prices
    ):
        # The first 19 sessions have no 20-day average to compare against.
        table = explore.weekday_profile(prices)
        assert table["n_days"].sum() == len(prices) - 19

    def test_autocorrelation_decays_for_a_persistent_series(self, explore, prices):
        table = explore.autocorrelation(prices, max_lag=10)
        assert table["lag"].tolist() == list(range(1, 11))
        assert table["autocorrelation"].iloc[0] > table["autocorrelation"].iloc[-1]

    def test_autocorrelation_stays_in_range(self, explore, prices):
        values = explore.autocorrelation(prices, max_lag=20)["autocorrelation"]
        assert values.between(-1.0, 1.0).all()

    def test_build_ladder_returns_the_five_documented_models(self, frame):
        fit_script = load_script("04_fit_and_test.py")
        models = fit_script.build_ladder(
            frame, feature_columns(frame),
            {"M1_smoother": {"halflife": 20, "lam": 0.6},
             "M2_ols_lags": {"max_lag": 2},
             "M3_arx": {"p": 2, "use_exog": False},
             "M4_xgboost": {"n_estimators": 10, "max_depth": 2}},
            seed=0, n_seeds=1, n_jobs=1,
        )
        assert [m.name for m in models] == [
            "M0_persistence", "M1_smoother", "M2_ols_lags", "M3_arx", "M4_xgboost"
        ]

    def test_build_ladder_falls_back_to_defaults(self, frame):
        fit_script = load_script("04_fit_and_test.py")
        models = fit_script.build_ladder(
            frame, feature_columns(frame), {}, seed=0, n_seeds=1, n_jobs=1
        )
        assert models[1].params() == {"halflife": 20, "lam": 0.65}
        assert models[2].params()["n_features"] == 4  # log_v plus three lags

    def test_build_ladder_models_fit_and_predict(self, frame, pipeline_cfg):
        fit_script = load_script("04_fit_and_test.py")
        split = train_test_split(frame, pipeline_cfg)
        models = fit_script.build_ladder(
            frame, feature_columns(frame),
            {"M4_xgboost": {"n_estimators": 10, "max_depth": 2}},
            seed=0, n_seeds=1, n_jobs=1,
        )
        for model in models:
            model.fit(split.train)
            assert np.all(model.predict(split.test) > 0), model.name

    def test_the_grid_search_helpers_normalise_the_switches(self):
        cv_script = load_script("03_cross_validate.py")
        assert cv_script._anchor("none") is None
        assert cv_script._anchor("log_v_ewm20") == "log_v_ewm20"
        assert cv_script._halflife(0) is None
        assert cv_script._halflife(8) == 8.0


class TestPlotSelectionInputs:
    @staticmethod
    def table(value: str) -> pd.DataFrame:
        return pd.DataFrame({"source": [value]})

    def test_grid_tables_are_preferred_when_both_exist(self, tmp_path):
        plot_script = load_script("06_plots.py")
        self.table("grid").to_csv(tmp_path / "cv_selected.csv", index=False)
        self.table("tune").to_csv(tmp_path / "tune_selected.csv", index=False)

        result = plot_script.read_selection(tmp_path, "selected")

        assert result.loc[0, "source"] == "grid"

    def test_tune_tables_are_used_when_grid_tables_are_absent(self, tmp_path):
        plot_script = load_script("06_plots.py")
        self.table("tune").to_csv(tmp_path / "tune_config_scores.csv", index=False)

        result = plot_script.read_selection(tmp_path, "config_scores")

        assert result.loc[0, "source"] == "tune"

    def test_missing_selection_tables_name_both_recovery_commands(self, tmp_path):
        plot_script = load_script("06_plots.py")

        with pytest.raises(FileNotFoundError, match=r"make cv.*make tune"):
            plot_script.read_selection(tmp_path, "selected")


class TestShippedConfig:
    @staticmethod
    @pytest.fixture(scope="class")
    def cfg():
        return load_config()

    def test_paths_are_declared(self, cfg):
        assert set(cfg["paths"]) >= {"raw_csv", "vix_csv", "artifacts", "results"}

    def test_the_split_is_chronological_and_contiguous(self, cfg):
        split = cfg["split"]
        train_end = pd.Timestamp(split["train_end"])
        test_start = pd.Timestamp(split["test_start"])
        test_end = pd.Timestamp(split["test_end"])
        assert train_end < test_start < test_end

    def test_validation_years_precede_the_test_period(self, cfg):
        split = cfg["split"]
        assert max(split["cv_validation_years"]) <= pd.Timestamp(
            split["train_end"]
        ).year

    def test_validation_years_are_sorted_and_unique(self, cfg):
        years = cfg["split"]["cv_validation_years"]
        assert years == sorted(years)
        assert len(years) == len(set(years))

    def test_the_feature_windows_include_the_ones_the_code_requires(self, cfg):
        features = cfg["features"]
        assert 22 in features["rolling_windows"]
        assert 22 in features["realized_vol_windows"]

    def test_the_smoother_halflives_are_built_as_features(self, cfg):
        assert set(cfg["models"]["m1_halflives"]) <= set(cfg["features"]["ewma_halflives"])

    def test_the_boosting_anchor_is_an_available_column(self, cfg):
        anchors = {a for a in cfg["models"]["m4"]["anchors"] if a != "none"}
        available = {"log_v"} | {
            f"log_v_ewm{h}" for h in cfg["features"]["ewma_halflives"]
        }
        assert anchors <= available

    def test_every_recency_halflife_has_a_complexity_rank(self, cfg):
        from volume_forecast.tune_ray import HALFLIFE_COMPLEXITY

        assert set(cfg["models"]["m4"]["recency_halflives"]) <= set(HALFLIFE_COMPLEXITY)

    def test_every_objective_is_implemented(self, cfg):
        from volume_forecast.models.boosting import OBJECTIVES

        assert set(cfg["models"]["m4"]["objectives"]) <= set(OBJECTIVES)

    def test_the_tuning_section_is_coherent(self, cfg):
        tuning = cfg["tuning"]
        assert tuning["search_alg"] in ("optuna", "random")
        assert tuning["grace_period"] >= 1
        assert tuning["reduction_factor"] >= 2
        assert tuning["num_samples"] >= 1

    def test_the_run_seed_is_readable(self, cfg):
        from volume_forecast.cli import seed_of

        assert isinstance(seed_of(cfg), int)
