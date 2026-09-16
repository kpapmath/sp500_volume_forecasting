from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from volume_forecast.evaluate import r2, skill_score
from volume_forecast.models.base import Forecaster
from volume_forecast.tuning import (
    LABEL_SEP,
    CandidateResult,
    cross_validate,
    label_of,
    random_search_grid,
    score_candidate,
    select_one_se,
)


class Scaler(Forecaster):
    """A forecaster whose bias is dictated by its parameters, for exact scoring."""

    name = "scaler"
    family = "test"

    def __init__(self, factor: float = 1.0) -> None:
        self.factor = factor
        self.fitted_on: list[int] = []

    def fit(self, train: pd.DataFrame) -> Scaler:
        self.fitted_on.append(len(train))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["v_today"].to_numpy(dtype=float) * self.factor


def make_folds(n_folds: int = 3, n_rows: int = 60):
    rng = np.random.default_rng(0)
    folds = []
    for i in range(n_folds):
        today = np.exp(rng.normal(20.0, 0.3, n_rows))
        frame = pd.DataFrame({
            "v_today": today, "v_next": today * np.exp(rng.normal(0.0, 0.1, n_rows)),
        })
        folds.append((2014 + i, frame.iloc[: n_rows // 2], frame.iloc[n_rows // 2:]))
    return folds


def candidate(mean: float, *, spread: float = 0.0, complexity: float = 0.0):
    scores = [mean - spread, mean, mean + spread]
    return CandidateResult(
        params={"c": complexity}, fold_r2=scores, fold_skill=scores,
        complexity=complexity,
    )


class TestCandidateResult:
    def test_mean_over_folds(self):
        result = CandidateResult(params={}, fold_r2=[0.1, 0.3, 0.5])
        assert result.mean_r2 == pytest.approx(0.3)

    def test_standard_deviation_uses_the_sample_convention(self):
        result = CandidateResult(params={}, fold_r2=[0.1, 0.3, 0.5])
        assert result.sd_r2 == pytest.approx(float(np.std([0.1, 0.3, 0.5], ddof=1)))

    def test_standard_error_is_the_deviation_over_root_n(self):
        result = CandidateResult(params={}, fold_r2=[0.1, 0.3, 0.5])
        assert result.se_r2 == pytest.approx(result.sd_r2 / np.sqrt(3))

    def test_a_single_fold_has_no_dispersion(self):
        result = CandidateResult(params={}, fold_r2=[0.4])
        assert result.sd_r2 == 0.0
        assert result.se_r2 == 0.0

    def test_identical_folds_have_no_dispersion(self):
        result = CandidateResult(params={}, fold_r2=[0.2, 0.2, 0.2])
        assert result.se_r2 == pytest.approx(0.0)

    def test_mean_skill_is_reported_separately(self):
        result = CandidateResult(params={}, fold_r2=[0.1], fold_skill=[0.7, 0.9])
        assert result.mean_skill == pytest.approx(0.8)

    def test_score_lists_default_to_empty(self):
        result = CandidateResult(params={})
        assert result.fold_r2 == [] and result.fold_skill == []

    def test_each_instance_gets_its_own_lists(self):
        first, second = CandidateResult(params={}), CandidateResult(params={})
        first.fold_r2.append(1.0)
        assert second.fold_r2 == []

    def test_complexity_defaults_to_zero(self):
        assert CandidateResult(params={}).complexity == 0.0


class TestScoreCandidate:
    def test_one_score_per_fold(self):
        folds = make_folds(3)
        result = score_candidate(lambda p: Scaler(**p), {"factor": 1.0}, folds)
        assert len(result.fold_r2) == 3
        assert len(result.fold_skill) == 3

    def test_params_are_copied_onto_the_result(self):
        params = {"factor": 1.0}
        result = score_candidate(lambda p: Scaler(**p), params, make_folds(1))
        assert result.params == params
        assert result.params is not params

    def test_complexity_is_carried_through(self):
        result = score_candidate(
            lambda p: Scaler(**p), {"factor": 1.0}, make_folds(1), complexity=3.0
        )
        assert result.complexity == 3.0

    def test_scores_match_a_manual_evaluation(self):
        folds = make_folds(2)
        result = score_candidate(lambda p: Scaler(**p), {"factor": 1.1}, folds)
        for (_, _, val), score, skill in zip(
            folds, result.fold_r2, result.fold_skill, strict=True
        ):
            predicted = val["v_today"].to_numpy() * 1.1
            actual = val["v_next"].to_numpy()
            assert score == pytest.approx(r2(actual, predicted))
            assert skill == pytest.approx(
                skill_score(actual, predicted, val["v_today"].to_numpy())
            )

    def test_a_fresh_model_is_built_for_each_fold(self):
        built: list[Scaler] = []

        def factory(params):
            model = Scaler(**params)
            built.append(model)
            return model

        score_candidate(factory, {"factor": 1.0}, make_folds(3))
        assert len(built) == 3
        assert len({id(m) for m in built}) == 3

    def test_models_are_fitted_on_the_fit_frame_only(self):
        built: list[Scaler] = []

        def factory(params):
            model = Scaler(**params)
            built.append(model)
            return model

        folds = make_folds(2)
        score_candidate(factory, {"factor": 1.0}, folds)
        assert [m.fitted_on[0] for m in built] == [len(fit) for _, fit, _ in folds]

    def test_an_unbiased_forecast_scores_best(self):
        folds = make_folds(3)
        good = score_candidate(lambda p: Scaler(**p), {"factor": 1.0}, folds)
        poor = score_candidate(lambda p: Scaler(**p), {"factor": 2.0}, folds)
        assert good.mean_r2 > poor.mean_r2


class TestSelectOneSe:
    def test_no_candidates_is_an_error(self):
        with pytest.raises(ValueError, match="no candidates to select from"):
            select_one_se([])

    def test_the_simplest_candidate_within_one_standard_error_wins(self):
        best = candidate(0.50, spread=0.05, complexity=5.0)
        simple = candidate(0.48, spread=0.05, complexity=1.0)
        assert select_one_se([best, simple]) is simple

    def test_a_candidate_outside_the_band_is_rejected(self):
        best = candidate(0.50, spread=0.001, complexity=5.0)
        weak = candidate(0.20, spread=0.001, complexity=1.0)
        assert select_one_se([best, weak]) is best

    def test_ties_on_complexity_are_broken_by_the_mean_score(self):
        strong = candidate(0.50, spread=0.05, complexity=2.0)
        weaker = candidate(0.48, spread=0.05, complexity=2.0)
        assert select_one_se([weaker, strong]) is strong

    def test_a_single_candidate_is_returned_unchanged(self):
        only = candidate(0.3)
        assert select_one_se([only]) is only

    def test_the_threshold_uses_the_best_candidates_own_error(self):
        # A noisy leader widens the band and lets a much simpler model through.
        noisy_best = candidate(0.50, spread=0.30, complexity=9.0)
        simple = candidate(0.35, spread=0.01, complexity=1.0)
        assert select_one_se([noisy_best, simple]) is simple

    def test_selection_does_not_depend_on_input_order(self):
        best = candidate(0.50, spread=0.05, complexity=5.0)
        simple = candidate(0.48, spread=0.05, complexity=1.0)
        assert select_one_se([best, simple]).complexity == select_one_se(
            [simple, best]
        ).complexity

    def test_zero_complexity_everywhere_falls_back_to_the_best_score(self):
        best = candidate(0.50, spread=0.05)
        other = candidate(0.49, spread=0.05)
        assert select_one_se([other, best]) is best


class TestLabelOf:
    def test_joins_key_value_pairs(self):
        assert label_of({"p": 3, "use_exog": True}) == f"p=3{LABEL_SEP}use_exog=True"

    def test_an_empty_mapping_is_labelled_default(self):
        assert label_of({}) == "default"

    def test_insertion_order_is_preserved(self):
        assert label_of({"b": 1, "a": 2}) == f"b=1{LABEL_SEP}a=2"

    def test_the_label_is_stable_for_equal_parameters(self):
        assert label_of({"a": 1.5}) == label_of({"a": 1.5})

    def test_different_parameters_get_different_labels(self):
        assert label_of({"a": 1}) != label_of({"a": 2})


class TestCrossValidate:
    @pytest.fixture
    def run(self):
        folds = make_folds(3)
        grid = [{"factor": f} for f in (0.9, 1.0, 1.1)]
        selected, fold_frame, summary = cross_validate(
            "scaler", "test", lambda p: Scaler(**p), grid, folds,
            complexity_of=lambda p: abs(p["factor"] - 1.0),
        )
        return selected, fold_frame, summary, folds, grid

    def test_one_fold_row_per_config_and_fold(self, run):
        _, fold_frame, _, folds, grid = run
        assert len(fold_frame) == len(grid) * len(folds)

    def test_one_summary_row_per_config(self, run):
        _, _, summary, _, grid = run
        assert len(summary) == len(grid)

    def test_fold_rows_carry_the_run_metadata(self, run):
        _, fold_frame, _, _, _ = run
        assert set(fold_frame["model"]) == {"scaler"}
        assert set(fold_frame["family"]) == {"test"}
        assert set(fold_frame["stage"]) == {"single"}

    def test_the_stage_label_is_configurable(self):
        _, fold_frame, _ = cross_validate(
            "m", "f", lambda p: Scaler(**p), [{"factor": 1.0}], make_folds(1),
            stage="second-pass",
        )
        assert set(fold_frame["stage"]) == {"second-pass"}

    def test_validation_years_are_recorded(self, run):
        _, fold_frame, _, folds, _ = run
        assert sorted(set(fold_frame["validation_year"])) == [y for y, _, _ in folds]

    def test_parameters_are_flattened_into_both_tables(self, run):
        _, fold_frame, summary, _, _ = run
        assert "factor" in fold_frame.columns
        assert "factor" in summary.columns

    def test_summary_statistics_are_present(self, run):
        _, _, summary, _, _ = run
        assert {"mean_r2", "sd_r2", "se_r2", "mean_skill", "complexity",
                "n_folds"} <= set(summary.columns)

    def test_fold_count_is_recorded(self, run):
        _, _, summary, folds, _ = run
        assert set(summary["n_folds"]) == {len(folds)}

    def test_exactly_one_configuration_is_marked_selected(self, run):
        _, fold_frame, summary, _, folds = run
        assert summary["selected"].sum() == 1
        assert fold_frame["selected"].sum() == len(folds)

    def test_the_selected_flag_matches_the_returned_candidate(self, run):
        selected, _, summary, _, _ = run
        chosen = summary.loc[summary["selected"], "config"].iloc[0]
        assert chosen == label_of(selected.params)

    def test_the_mean_matches_the_per_fold_rows(self, run):
        _, fold_frame, summary, _, _ = run
        for _, row in summary.iterrows():
            folds_of_config = fold_frame.loc[fold_frame["config"] == row["config"], "r2"]
            assert row["mean_r2"] == pytest.approx(folds_of_config.mean())

    def test_the_unbiased_configuration_is_chosen(self, run):
        selected, _, _, _, _ = run
        assert selected.params == {"factor": 1.0}

    def test_complexity_defaults_to_zero_without_a_callback(self):
        _, _, summary = cross_validate(
            "m", "f", lambda p: Scaler(**p), [{"factor": 1.0}], make_folds(1)
        )
        assert set(summary["complexity"]) == {0.0}

    def test_it_logs_the_selection(self, caplog):
        with caplog.at_level("INFO"):
            cross_validate("m", "f", lambda p: Scaler(**p), [{"factor": 1.0}],
                           make_folds(1))
        assert "selected" in caplog.text

    def test_a_single_config_grid_works(self):
        selected, fold_frame, summary = cross_validate(
            "m", "f", lambda p: Scaler(**p), [{"factor": 1.0}], make_folds(2)
        )
        assert selected.params == {"factor": 1.0}
        assert len(fold_frame) == 2
        assert bool(summary["selected"].iloc[0])


class TestRandomSearchGrid:
    def test_draws_the_requested_number_of_points(self):
        grid = random_search_grid({"a": [1, 2, 3]}, n_iter=7)
        assert len(grid) == 7

    def test_values_come_from_the_supplied_sequence(self):
        grid = random_search_grid({"a": [1, 2, 3]}, n_iter=50)
        assert {point["a"] for point in grid} <= {1, 2, 3}

    def test_every_key_is_drawn(self):
        grid = random_search_grid({"a": [1], "b": ["x"]}, n_iter=3)
        assert all(set(point) == {"a", "b"} for point in grid)

    def test_the_same_seed_reproduces_the_grid(self):
        space: dict[str, Any] = {"a": [1, 2, 3], "b": [0.1, 0.2]}
        assert random_search_grid(space, 20, seed=5) == random_search_grid(
            space, 20, seed=5
        )

    def test_different_seeds_give_different_grids(self):
        space: dict[str, Any] = {"a": list(range(50))}
        assert random_search_grid(space, 20, seed=1) != random_search_grid(
            space, 20, seed=2
        )

    def test_callables_are_handed_the_generator(self):
        seen: list[Any] = []

        def draw(rng):
            seen.append(rng)
            return float(rng.uniform(0.0, 1.0))

        grid = random_search_grid({"a": draw}, n_iter=4)
        assert len(seen) == 4
        assert all(isinstance(g, np.random.Generator) for g in seen)
        assert all(0.0 <= point["a"] <= 1.0 for point in grid)

    def test_sequences_and_callables_can_be_mixed(self):
        grid = random_search_grid(
            {"a": [1, 2], "b": lambda rng: int(rng.integers(10, 20))}, n_iter=6
        )
        assert all(point["a"] in (1, 2) and 10 <= point["b"] < 20 for point in grid)

    def test_a_single_valued_space_always_draws_the_same_point(self):
        assert random_search_grid({"a": ["only"]}, n_iter=3) == [{"a": "only"}] * 3

    def test_zero_iterations_gives_an_empty_grid(self):
        assert random_search_grid({"a": [1]}, n_iter=0) == []

    def test_it_explores_the_space(self):
        grid = random_search_grid({"a": list(range(20))}, n_iter=200)
        assert len({point["a"] for point in grid}) == 20
