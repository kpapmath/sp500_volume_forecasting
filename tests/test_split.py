from __future__ import annotations

from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from volume_forecast.features import TARGET_DATE
from volume_forecast.split import Split, expanding_folds, train_test_split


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
