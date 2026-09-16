from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices, make_vix

from volume_forecast import PROJECT_ROOT
from volume_forecast.data import (
    REQUIRED_COLUMNS,
    VIX_COLUMNS,
    DataValidationError,
    _resolve,
    align_vix,
    describe_by_year,
    load_prices,
    load_vix,
    validate_prices,
)


@pytest.fixture
def clean_prices() -> pd.DataFrame:
    return make_prices("2015-01-01", "2016-12-30", seed=1)


def write_csv(path: Path, frame: pd.DataFrame) -> Path:
    frame.to_csv(path, index_label="Date")
    return path


class TestResolve:
    def test_relative_paths_hang_off_the_project_root(self):
        assert _resolve("data/prices.csv") == PROJECT_ROOT / "data/prices.csv"

    def test_absolute_paths_are_left_alone(self, tmp_path):
        assert _resolve(tmp_path / "x.csv") == tmp_path / "x.csv"

    def test_accepts_path_objects(self):
        assert _resolve(Path("data")) == PROJECT_ROOT / "data"


class TestValidatePrices:
    def test_accepts_a_clean_frame(self, clean_prices):
        assert validate_prices(clean_prices) is None

    @pytest.mark.parametrize("column", REQUIRED_COLUMNS)
    def test_every_required_column_is_required(self, clean_prices, column):
        with pytest.raises(DataValidationError, match="missing columns"):
            validate_prices(clean_prices.drop(columns=[column]))

    def test_duplicate_dates_are_rejected(self, clean_prices):
        doubled = pd.concat([clean_prices, clean_prices.iloc[[0]]]).sort_index()
        with pytest.raises(DataValidationError, match="duplicate dates"):
            validate_prices(doubled)

    def test_unsorted_dates_are_rejected(self, clean_prices):
        with pytest.raises(DataValidationError, match="not sorted ascending"):
            validate_prices(clean_prices.iloc[::-1])

    def test_missing_values_are_rejected(self, clean_prices):
        broken = clean_prices.copy()
        broken.iloc[5, broken.columns.get_loc("Close")] = np.nan
        with pytest.raises(DataValidationError, match="missing values"):
            validate_prices(broken)

    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_non_positive_volume_is_rejected(self, clean_prices, value):
        broken = clean_prices.copy()
        broken.iloc[3, broken.columns.get_loc("Volume")] = value
        with pytest.raises(DataValidationError, match="non-positive"):
            validate_prices(broken)

    def test_high_below_low_is_rejected(self, clean_prices):
        broken = clean_prices.copy()
        row = broken.index[10]
        broken.loc[row, ["High", "Low"]] = [10.0, 20.0]
        with pytest.raises(DataValidationError, match="High < Low"):
            validate_prices(broken)

    def test_close_above_high_is_rejected(self, clean_prices):
        broken = clean_prices.copy()
        broken.loc[broken.index[7], "Close"] = broken["High"].iloc[7] * 2
        with pytest.raises(DataValidationError, match=r"outside \[Low, High\]"):
            validate_prices(broken)

    def test_open_below_low_is_rejected(self, clean_prices):
        broken = clean_prices.copy()
        broken.loc[broken.index[7], "Open"] = broken["Low"].iloc[7] * 0.5
        with pytest.raises(DataValidationError, match=r"outside \[Low, High\]"):
            validate_prices(broken)

    def test_the_error_counts_the_offending_rows(self, clean_prices):
        broken = clean_prices.copy()
        rows = broken.index[[1, 2, 3]]
        broken.loc[rows, "Close"] = broken.loc[rows, "High"] * 2
        with pytest.raises(DataValidationError, match="on 3 rows"):
            validate_prices(broken)

    def test_extra_columns_are_tolerated(self, clean_prices):
        extra = clean_prices.assign(Sentiment=1.0)
        assert validate_prices(extra) is None

    def test_validation_error_is_a_value_error(self):
        assert issubclass(DataValidationError, ValueError)


class TestLoadPrices:
    def test_round_trips_a_written_csv(self, tmp_path, clean_prices):
        path = write_csv(tmp_path / "p.csv", clean_prices)
        loaded = load_prices(path)
        assert len(loaded) == len(clean_prices)
        assert list(loaded.columns) == list(clean_prices.columns)
        assert loaded["Volume"].to_numpy() == pytest.approx(clean_prices["Volume"].to_numpy())

    def test_index_is_datetimes_named_date(self, tmp_path, clean_prices):
        loaded = load_prices(write_csv(tmp_path / "p.csv", clean_prices))
        assert isinstance(loaded.index, pd.DatetimeIndex)
        assert loaded.index.name == "Date"

    def test_shuffled_rows_are_sorted_on_load(self, tmp_path, clean_prices):
        shuffled = clean_prices.sample(frac=1.0, random_state=0)
        loaded = load_prices(write_csv(tmp_path / "p.csv", shuffled))
        assert loaded.index.is_monotonic_increasing

    def test_invalid_content_is_rejected_at_load_time(self, tmp_path, clean_prices):
        broken = clean_prices.copy()
        broken.iloc[0, broken.columns.get_loc("Volume")] = -5
        with pytest.raises(DataValidationError):
            load_prices(write_csv(tmp_path / "p.csv", broken))

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_prices(tmp_path / "nope.csv")


class TestDescribeByYear:
    def test_one_row_per_year(self, clean_prices):
        summary = describe_by_year(clean_prices)
        assert summary.index.tolist() == [2015, 2016]
        assert summary.index.name == "year"

    def test_columns_are_the_documented_statistics(self, clean_prices):
        summary = describe_by_year(clean_prices)
        assert list(summary.columns) == ["n_days", "mean", "median", "min", "max"]

    def test_counts_add_up_to_the_sample(self, clean_prices):
        assert describe_by_year(clean_prices)["n_days"].sum() == len(clean_prices)

    def test_statistics_match_a_manual_computation(self, clean_prices):
        year = clean_prices.loc["2016", "Volume"]
        row = describe_by_year(clean_prices).loc[2016]
        assert row["mean"] == pytest.approx(year.mean())
        assert row["min"] == pytest.approx(year.min())
        assert row["max"] == pytest.approx(year.max())

    def test_min_never_exceeds_max(self, clean_prices):
        summary = describe_by_year(clean_prices)
        assert (summary["min"] <= summary["max"]).all()


class TestLoadVix:
    def test_returns_only_the_ohlc_columns(self, tmp_path, clean_prices):
        frame = make_vix(clean_prices.index).assign(Junk=1.0)
        loaded = load_vix(write_csv(tmp_path / "v.csv", frame))
        assert list(loaded.columns) == list(VIX_COLUMNS)

    def test_sorts_by_date(self, tmp_path, clean_prices):
        frame = make_vix(clean_prices.index).sample(frac=1.0, random_state=1)
        assert load_vix(write_csv(tmp_path / "v.csv", frame)).index.is_monotonic_increasing

    @pytest.mark.parametrize("column", VIX_COLUMNS)
    def test_missing_columns_are_rejected(self, tmp_path, clean_prices, column):
        frame = make_vix(clean_prices.index).drop(columns=[column])
        with pytest.raises(DataValidationError, match="VIX file missing columns"):
            load_vix(write_csv(tmp_path / "v.csv", frame))

    def test_duplicate_dates_are_rejected(self, tmp_path, clean_prices):
        frame = make_vix(clean_prices.index)
        frame = pd.concat([frame, frame.iloc[[0]]])
        with pytest.raises(DataValidationError, match="duplicate dates"):
            load_vix(write_csv(tmp_path / "v.csv", frame))

    def test_missing_values_are_rejected(self, tmp_path, clean_prices):
        frame = make_vix(clean_prices.index)
        frame.iloc[4, frame.columns.get_loc("Close")] = np.nan
        with pytest.raises(DataValidationError, match="missing values"):
            load_vix(write_csv(tmp_path / "v.csv", frame))

    def test_non_positive_quotes_are_rejected(self, tmp_path, clean_prices):
        frame = make_vix(clean_prices.index)
        frame.iloc[4, frame.columns.get_loc("Low")] = 0.0
        with pytest.raises(DataValidationError, match="non-positive"):
            load_vix(write_csv(tmp_path / "v.csv", frame))


class TestAlignVix:
    def test_output_follows_the_requested_index(self, clean_prices):
        vix = make_vix(clean_prices.index)
        aligned = align_vix(vix, clean_prices.index)
        assert aligned.index.equals(clean_prices.index)

    def test_matching_sessions_keep_their_quotes(self, clean_prices):
        vix = make_vix(clean_prices.index)
        aligned = align_vix(vix, clean_prices.index)
        assert aligned["Close"].to_numpy() == pytest.approx(vix["Close"].to_numpy())

    def test_a_missing_session_is_forward_filled(self, clean_prices):
        vix = make_vix(clean_prices.index)
        gap_day = clean_prices.index[50]
        aligned = align_vix(vix.drop(index=gap_day), clean_prices.index)
        assert aligned.loc[gap_day, "Close"] == pytest.approx(
            vix["Close"].iloc[49]
        )

    def test_extra_vix_days_are_dropped(self, clean_prices):
        extended_index = clean_prices.index.union(
            pd.DatetimeIndex(["2016-12-31", "2017-01-02"])
        )
        vix = make_vix(extended_index)
        aligned = align_vix(vix, clean_prices.index)
        assert len(aligned) == len(clean_prices)

    def test_a_leading_gap_is_an_error(self, clean_prices):
        vix = make_vix(clean_prices.index).iloc[3:]
        with pytest.raises(DataValidationError, match="no VIX quote available"):
            align_vix(vix, clean_prices.index)

    def test_the_error_names_the_first_uncovered_session(self, clean_prices):
        vix = make_vix(clean_prices.index).iloc[3:]
        with pytest.raises(DataValidationError, match=str(clean_prices.index[0].date())):
            align_vix(vix, clean_prices.index)

    def test_no_missing_values_survive(self, clean_prices):
        vix = make_vix(clean_prices.index).drop(index=clean_prices.index[[10, 11, 12]])
        assert not align_vix(vix, clean_prices.index).isna().any().any()

    def test_warns_when_sessions_are_filled(self, clean_prices, caplog):
        vix = make_vix(clean_prices.index).drop(index=clean_prices.index[20])
        with caplog.at_level("WARNING"):
            align_vix(vix, clean_prices.index)
        assert "forward-filled" in caplog.text
