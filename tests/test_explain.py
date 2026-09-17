"""Tests for the SHAP summaries.

The contributions come from a real (if tiny) boosted fit rather than from a
hand-written matrix: the summaries exist to survive a genuine decomposition,
including the features the trees never split on, which contribute an exact zero
and are easy to lose to a `groupby` or a merge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volume_forecast import explain
from volume_forecast.models.boosting import BoostedLogVolume

FAST = {"n_estimators": 15, "max_depth": 2, "learning_rate": 0.2}


@pytest.fixture(scope="module")
def cols() -> list[str]:
    # Three feature groups. A model this small spends every split on the
    # volume columns, so the two seasonality flags come back at an exact zero --
    # which is what makes `n_used` worth asserting on separately.
    return ["log_v", "log_v_ewm20", "abs_ret", "next_dow_4", "next_is_year_end"]


@pytest.fixture(scope="module")
def model(cols, small_features) -> BoostedLogVolume:
    return BoostedLogVolume(cols, params=FAST, seeds=(0, 1), n_jobs=1).fit(
        small_features.iloc[:400]
    )


@pytest.fixture(scope="module")
def frame(small_features) -> pd.DataFrame:
    return small_features.iloc[400:600]


@pytest.fixture(scope="module")
def shap(model, frame) -> pd.DataFrame:
    return model.shap_table(frame)


@pytest.fixture(scope="module")
def summary(shap) -> pd.DataFrame:
    return explain.summary_table(shap)


class TestFeatureMatrix:
    def test_the_base_value_is_dropped(self, shap, cols):
        assert list(explain.feature_matrix(shap).columns) == cols

    def test_a_frame_without_a_base_value_is_left_alone(self):
        frame = pd.DataFrame({"a": [1.0], "b": [2.0]})
        assert list(explain.feature_matrix(frame).columns) == ["a", "b"]


class TestSummaryTable:
    def test_one_row_per_feature(self, summary, cols):
        assert sorted(summary["feature"]) == sorted(cols)

    def test_it_is_sorted_by_mean_absolute_contribution(self, summary):
        values = summary["mean_abs_shap"].to_numpy()
        assert (np.diff(values) <= 1e-12).all()

    def test_the_rank_column_matches_the_row_order(self, summary):
        assert summary["rank"].tolist() == list(range(1, len(summary) + 1))

    def test_shares_sum_to_one(self, summary):
        assert summary["share"].sum() == pytest.approx(1.0)

    def test_the_statistics_describe_the_contributions(self, summary, shap):
        row = summary.iloc[0]
        column = shap[row["feature"]]
        assert row["mean_abs_shap"] == pytest.approx(column.abs().mean())
        assert row["mean_shap"] == pytest.approx(column.mean())
        assert row["min_shap"] == pytest.approx(column.min())
        assert row["max_shap"] == pytest.approx(column.max())

    def test_every_feature_is_given_a_group(self, summary):
        assert summary["group"].notna().all()

    def test_the_groups_are_the_ones_the_feature_names_imply(self, summary):
        groups = summary.set_index("feature")["group"]
        assert groups["log_v"] == "volume"
        assert groups["abs_ret"] == "price"
        assert groups["next_dow_4"] == "seasonality"

    def test_an_unused_feature_keeps_its_row_at_exactly_zero(self, summary):
        # `feature_importance` would drop it; the decomposition has to keep it,
        # because "this feature never moved a forecast" is a finding.
        unused = summary[summary["feature"] == "next_is_year_end"].iloc[0]
        assert unused["mean_abs_shap"] == 0.0
        assert unused["share"] == 0.0

    def test_a_matrix_of_zeros_does_not_divide_by_zero(self, shap):
        empty = explain.summary_table(shap * 0.0)
        assert (empty["share"] == 0.0).all()


class TestGroupTable:
    def test_one_row_per_group_present(self, summary):
        grouped = explain.group_table(summary)
        assert sorted(grouped["group"]) == sorted(summary["group"].unique())

    def test_shares_still_sum_to_one(self, summary):
        assert explain.group_table(summary)["share"].sum() == pytest.approx(1.0)

    def test_it_is_sorted_by_share(self, summary):
        shares = explain.group_table(summary)["share"].to_numpy()
        assert (np.diff(shares) <= 1e-12).all()

    def test_a_block_is_summed_not_averaged(self, summary):
        grouped = explain.group_table(summary).set_index("group")
        volume = summary[summary["group"] == "volume"]
        assert grouped.loc["volume", "mean_abs_shap"] == pytest.approx(
            volume["mean_abs_shap"].sum()
        )

    def test_the_used_count_excludes_features_never_split_on(self, summary):
        grouped = explain.group_table(summary).set_index("group")
        # Both seasonality columns are carried, and neither is ever split on.
        assert grouped.loc["seasonality", "n_features"] == 2
        assert grouped.loc["seasonality", "n_used"] == 0
        # The volume block is where every split goes.
        assert (grouped.loc["volume", "n_used"]
                == grouped.loc["volume", "n_features"])


class TestCompareWithGain:
    @pytest.fixture(scope="class")
    def comparison(self, summary, model) -> pd.DataFrame:
        return explain.compare_with_gain(summary, model.feature_importance())

    def test_one_row_per_feature(self, comparison, cols):
        assert sorted(comparison["feature"]) == sorted(cols)

    def test_both_rankings_are_carried(self, comparison):
        assert set(comparison.columns) >= {"shap_rank", "gain_rank", "rank_change"}

    def test_the_rank_change_is_the_difference(self, comparison):
        assert (
            comparison["rank_change"]
            == comparison["gain_rank"] - comparison["shap_rank"]
        ).all()

    def test_the_gain_frame_is_not_mutated(self, summary, model):
        gain = model.feature_importance()
        explain.compare_with_gain(summary, gain)
        assert "gain_rank" not in gain.columns


class TestTopFeatures:
    def test_it_returns_the_head_of_the_ranking(self, summary):
        assert explain.top_features(summary, 3) == summary["feature"].head(3).tolist()

    def test_asking_for_more_than_there_are_is_not_an_error(self, summary):
        assert len(explain.top_features(summary, 500)) == len(summary)


class TestMostMovedRow:
    def test_it_picks_the_largest_absolute_deviation(self, shap):
        row = explain.most_moved_row(shap)
        deviations = explain.feature_matrix(shap).sum(axis=1).abs()
        assert deviations.loc[row] == deviations.max()

    def test_the_label_indexes_the_frame(self, shap):
        assert explain.most_moved_row(shap) in shap.index


class TestSessionBreakdown:
    @pytest.fixture(scope="class")
    def breakdown(self, shap, frame) -> pd.DataFrame:
        return explain.session_breakdown(shap, frame, shap.index[0], n=2)

    def test_it_is_the_base_the_top_n_and_a_remainder(self, breakdown):
        assert breakdown["kind"].tolist() == ["base", "feature", "feature", "other"]

    def test_the_pieces_add_up_to_the_margin(self, breakdown, shap):
        assert breakdown["shap"].sum() == pytest.approx(
            float(shap.iloc[0].sum()), abs=1e-9
        )

    def test_the_cumulative_column_ends_at_the_margin(self, breakdown, shap):
        assert breakdown["cumulative"].iloc[-1] == pytest.approx(
            float(shap.iloc[0].sum()), abs=1e-9
        )

    def test_the_remainder_counts_the_features_it_folded_in(self, breakdown, cols):
        assert breakdown["feature"].iloc[-1] == f"other features ({len(cols) - 2})"

    def test_the_features_are_ordered_by_absolute_contribution(self, breakdown):
        picked = breakdown[breakdown["kind"] == "feature"]["shap"].abs().to_numpy()
        assert picked[0] >= picked[1]

    def test_it_carries_the_feature_values(self, breakdown, frame, shap):
        row = breakdown[breakdown["kind"] == "feature"].iloc[0]
        assert row["feature_value"] == pytest.approx(
            float(frame.loc[shap.index[0], row["feature"]])
        )

    def test_asking_for_every_feature_leaves_an_empty_remainder(self, shap, frame,
                                                                cols):
        frame = explain.session_breakdown(shap, frame, shap.index[0], n=len(cols))
        assert frame["shap"].iloc[-1] == pytest.approx(0.0)


class TestNormalisedValues:
    def test_values_land_inside_the_unit_interval(self, frame, cols):
        ranked = explain.normalised_values(frame, cols)
        assert ranked.to_numpy().min() >= 0.0
        assert ranked.to_numpy().max() <= 1.0

    def test_the_ordering_is_preserved(self, frame):
        ranked = explain.normalised_values(frame, ["log_v"])["log_v"]
        assert (ranked.rank() == frame["log_v"].rank()).all()

    def test_an_outlier_does_not_flatten_the_scale(self):
        # The point of ranking rather than min-max scaling: one value a
        # thousand times larger would push everything else into one shade.
        frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 4000.0]})
        ranked = explain.normalised_values(frame, ["a"])["a"]
        assert ranked.iloc[1] == pytest.approx(0.4)

    def test_a_missing_value_stays_missing(self):
        frame = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        assert explain.normalised_values(frame, ["a"])["a"].isna().tolist() == [
            False, True, False
        ]


class TestAdditivityError:
    def test_an_exact_decomposition_reads_as_zero(self, shap, model, frame):
        assert explain.additivity_error(shap, model.margin(frame)) < 1e-4

    def test_a_mismatched_margin_is_caught(self, shap, model, frame):
        wrong = model.margin(frame) + 1.0
        assert explain.additivity_error(shap, wrong) == pytest.approx(1.0, abs=1e-4)

    def test_it_reports_the_largest_gap_not_the_average(self, shap, model, frame):
        margin = model.margin(frame).copy()
        margin[0] += 5.0
        assert explain.additivity_error(shap, margin) == pytest.approx(5.0, abs=1e-4)
