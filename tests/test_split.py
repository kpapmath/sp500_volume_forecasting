from __future__ import annotations

from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from volume_forecast.features import TARGET_DATE
from volume_forecast.split import (
    Split,
    expanding_folds,
    train_test_split,
    validation_blocks,
)


def frame_with_targets(dates: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {TARGET_DATE: pd.to_datetime(dates), "value": range(len(dates))}
    )


@pytest.fixture
def cfg() -> dict:
    return {"split": {"train_end": "2016-12-31", "test_start": "2017-01-01",
                      "test_end": "2018-12-31"}}


@pytest.fixture
def spanning_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2014-01-01", "2019-12-31")
    return pd.DataFrame({TARGET_DATE: dates, "value": range(len(dates))})


class TestTrainTestSplit:
    def test_train_stops_at_train_end(self, spanning_frame, cfg):
        split = train_test_split(spanning_frame, cfg)
        assert split.train[TARGET_DATE].max() <= pd.Timestamp("2016-12-31")

    def test_test_is_bounded_on_both_sides(self, spanning_frame, cfg):
        split = train_test_split(spanning_frame, cfg)
        assert split.test[TARGET_DATE].min() >= pd.Timestamp("2017-01-01")
        assert split.test[TARGET_DATE].max() <= pd.Timestamp("2018-12-31")

    def test_boundary_dates_are_inclusive(self, cfg):
        frame = frame_with_targets(
            ["2016-12-31", "2017-01-01", "2018-12-31", "2019-01-01"]
        )
        split = train_test_split(frame, cfg)
        assert split.train[TARGET_DATE].tolist() == [pd.Timestamp("2016-12-31")]
        assert split.test[TARGET_DATE].tolist() == [
            pd.Timestamp("2017-01-01"), pd.Timestamp("2018-12-31")
        ]

    def test_rows_after_test_end_are_dropped(self, spanning_frame, cfg):
        split = train_test_split(spanning_frame, cfg)
        assert len(split.train) + len(split.test) < len(spanning_frame)

    def test_train_and_test_do_not_overlap(self, spanning_frame, cfg):
        split = train_test_split(spanning_frame, cfg)
        assert set(split.train.index) & set(split.test.index) == set()

    def test_parts_are_copies(self, spanning_frame, cfg):
        split = train_test_split(spanning_frame, cfg)
        split.train.loc[split.train.index[0], "value"] = -999
        assert spanning_frame["value"].iloc[0] != -999

    def test_all_columns_survive(self, spanning_frame, cfg):
        split = train_test_split(spanning_frame, cfg)
        assert list(split.train.columns) == list(spanning_frame.columns)

    def test_empty_parts_when_nothing_matches(self, cfg):
        split = train_test_split(frame_with_targets(["2020-06-01"]), cfg)
        assert split.train.empty
        assert len(split.test) == 0

    def test_split_is_frozen(self, spanning_frame, cfg):
        split = train_test_split(spanning_frame, cfg)
        with pytest.raises(FrozenInstanceError):
            split.train = spanning_frame  # type: ignore[misc]

    def test_repr_reports_row_counts_and_spans(self, cfg):
        frame = frame_with_targets(["2016-01-04", "2016-12-31", "2017-03-01"])
        text = repr(train_test_split(frame, cfg))
        assert "train=2 rows [2016-01-04..2016-12-31]" in text
        assert "test=1 rows [2017-03-01..2017-03-01]" in text


class TestExpandingFolds:
    def test_yields_one_fold_per_validation_year(self, spanning_frame):
        folds = list(expanding_folds(spanning_frame, [2015, 2016, 2017]))
        assert [year for year, _, _ in folds] == [2015, 2016, 2017]

    def test_validation_holds_only_that_year(self, spanning_frame):
        for year, _, val in expanding_folds(spanning_frame, [2015, 2016]):
            assert set(val[TARGET_DATE].dt.year) == {year}

    def test_fit_is_strictly_before_the_validation_year(self, spanning_frame):
        for year, fit, _ in expanding_folds(spanning_frame, [2016, 2017]):
            assert fit[TARGET_DATE].max() < pd.Timestamp(year=year, month=1, day=1)

    def test_fit_window_expands(self, spanning_frame):
        sizes = [len(fit) for _, fit, _ in expanding_folds(spanning_frame, [2015, 2016, 2017])]
        assert sizes == sorted(sizes)
        assert len(set(sizes)) == len(sizes)

    def test_first_year_is_skipped_because_it_has_no_history(self, spanning_frame):
        years = [year for year, _, _ in expanding_folds(spanning_frame, [2014, 2015])]
        assert years == [2015]

    def test_years_absent_from_the_data_are_skipped(self, spanning_frame):
        years = [year for year, _, _ in expanding_folds(spanning_frame, [2016, 2030])]
        assert years == [2016]

    def test_fit_and_validation_are_disjoint(self, spanning_frame):
        for _, fit, val in expanding_folds(spanning_frame, [2016]):
            assert set(fit.index) & set(val.index) == set()

    def test_frames_are_copies(self, spanning_frame):
        _, fit, _ = next(iter(expanding_folds(spanning_frame, [2016])))
        fit.loc[fit.index[0], "value"] = -1
        assert spanning_frame["value"].iloc[0] != -1

    def test_returns_a_lazy_iterator(self, spanning_frame):
        folds = expanding_folds(spanning_frame, [2015, 2016])
        assert not isinstance(folds, list)
        assert next(folds)[0] == 2015

    def test_empty_year_list_yields_nothing(self, spanning_frame):
        assert list(expanding_folds(spanning_frame, [])) == []

    def test_order_follows_the_requested_years(self, spanning_frame):
        years = [year for year, _, _ in expanding_folds(spanning_frame, [2017, 2015])]
        assert years == [2017, 2015]


def test_split_dataclass_holds_what_it_is_given():
    train = frame_with_targets(["2016-01-04"])
    test = frame_with_targets(["2017-01-04"])
    split = Split(train=train, test=test)
    assert split.train is train and split.test is test


class TestTrainStart:
    def test_absent_train_start_keeps_every_row(self, spanning_frame, cfg):
        split = train_test_split(spanning_frame, cfg)
        assert split.train[TARGET_DATE].min() == pd.Timestamp("2014-01-01")

    def test_train_start_trims_the_left_edge(self, spanning_frame, cfg):
        cfg["split"]["train_start"] = "2015-01-01"
        split = train_test_split(spanning_frame, cfg)
        assert split.train[TARGET_DATE].min() >= pd.Timestamp("2015-01-01")

    def test_train_start_is_inclusive(self, cfg):
        cfg["split"]["train_start"] = "2015-01-02"
        frame = frame_with_targets(["2015-01-01", "2015-01-02", "2015-01-03"])
        split = train_test_split(frame, cfg)
        assert split.train[TARGET_DATE].min() == pd.Timestamp("2015-01-02")

    def test_train_start_leaves_the_test_period_alone(self, spanning_frame, cfg):
        before = train_test_split(spanning_frame, cfg).test
        cfg["split"]["train_start"] = "2016-01-01"
        after = train_test_split(spanning_frame, cfg).test
        # The held-out period must not move when the training window is cut,
        # or two runs would not be scored on the same thing.
        assert before[TARGET_DATE].tolist() == after[TARGET_DATE].tolist()

    def test_null_train_start_is_ignored(self, spanning_frame, cfg):
        cfg["split"]["train_start"] = None
        split = train_test_split(spanning_frame, cfg)
        assert split.train[TARGET_DATE].min() == pd.Timestamp("2014-01-01")


class TestValidationBlocks:
    @pytest.fixture
    def train(self) -> pd.DataFrame:
        dates = pd.bdate_range("2009-01-01", "2016-12-31")
        return pd.DataFrame({TARGET_DATE: dates, "value": range(len(dates))})

    def test_twelve_months_matches_expanding_folds(self, train):
        years = [2011, 2012, 2013]
        blocks = [(str(label), len(f), len(v))
                  for label, f, v in validation_blocks(train, years, 12)]
        yearly = [(str(year), len(f), len(v))
                  for year, f, v in expanding_folds(train, years)]
        assert blocks == yearly

    def test_block_count_scales_with_length(self, train):
        years = [2011, 2012, 2013, 2014, 2015, 2016]
        assert len(list(validation_blocks(train, years, 6))) == 12
        assert len(list(validation_blocks(train, years, 12))) == 6
        assert len(list(validation_blocks(train, years, 24))) == 3

    def test_labels_are_readable(self, train):
        years = [2011, 2012]
        assert [lab for lab, _, _ in validation_blocks(train, years, 6)] == [
            "2011H1", "2011H2", "2012H1", "2012H2"
        ]
        assert [lab for lab, _, _ in validation_blocks(train, years, 24)] == ["2011-2012"]

    def test_every_block_length_covers_the_same_span(self, train):
        years = [2011, 2012, 2013, 2014, 2015, 2016]
        spans = set()
        for months in (6, 12, 24):
            rows = pd.concat([v for _, _, v in validation_blocks(train, years, months)])
            spans.add((rows[TARGET_DATE].min(), rows[TARGET_DATE].max(), len(rows)))
        # Re-cutting the span must not add or drop validation rows, or a block
        # length would be scored on more data rather than differently shaped data.
        assert len(spans) == 1

    def test_fit_window_never_overlaps_its_block(self, train):
        for months in (6, 12, 24):
            for _, fit, val in validation_blocks(train, [2011, 2012, 2013], months):
                assert fit[TARGET_DATE].max() < val[TARGET_DATE].min()

    def test_fit_window_expands(self, train):
        sizes = [len(f) for _, f, _ in validation_blocks(train, [2011, 2012, 2013], 6)]
        assert sizes == sorted(sizes)
        assert len(set(sizes)) == len(sizes)

    def test_block_without_history_is_skipped(self):
        # Training data starts inside the first validation year, so that block
        # has nothing in front of it to fit on.
        train = pd.DataFrame({TARGET_DATE: pd.bdate_range("2011-01-01", "2012-12-31")})
        labels = [lab for lab, _, _ in validation_blocks(train, [2011, 2012], 12)]
        assert labels == ["2012"]

    def test_rejects_a_non_positive_block(self, train):
        with pytest.raises(ValueError, match="must be positive"):
            list(validation_blocks(train, [2011], 0))
