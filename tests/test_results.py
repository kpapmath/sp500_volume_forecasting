from __future__ import annotations

import pandas as pd
import pytest

from volume_forecast.results import CAPTIONS, TABLE_INDEX, write


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({"model": ["M0", "M4"], "r2": [0.1, 0.4]})


def read_index(directory) -> pd.DataFrame:
    return pd.read_csv(directory / TABLE_INDEX)


class TestWrite:
    def test_returns_the_written_path(self, tmp_path, frame):
        path = write(tmp_path, "test_metrics.csv", frame)
        assert path == tmp_path / "test_metrics.csv"
        assert path.exists()

    def test_creates_the_directory(self, tmp_path, frame):
        target = tmp_path / "deep" / "nested"
        write(target, "test_metrics.csv", frame)
        assert target.is_dir()

    def test_content_round_trips(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "test_metrics.csv"), frame)

    def test_the_row_index_is_not_written(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        header = (tmp_path / "test_metrics.csv").read_text().splitlines()[0]
        assert header == "model,r2"

    def test_an_empty_frame_is_written(self, tmp_path):
        write(tmp_path, "test_metrics.csv", pd.DataFrame(columns=["a"]))
        assert read_index(tmp_path)["n_rows"].iloc[0] == 0

    def test_rewriting_replaces_the_file(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        write(tmp_path, "test_metrics.csv", frame.head(1))
        assert len(pd.read_csv(tmp_path / "test_metrics.csv")) == 1


class TestIndex:
    def test_an_index_is_created(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        assert (tmp_path / TABLE_INDEX).exists()

    def test_index_columns(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        assert list(read_index(tmp_path).columns) == [
            "table_id", "file", "label", "caption", "n_rows", "n_columns", "columns"
        ]

    def test_the_row_describes_the_table(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        row = read_index(tmp_path).iloc[0]
        assert row["table_id"] == "test_metrics"
        assert row["file"] == "test_metrics.csv"
        assert row["n_rows"] == 2
        assert row["n_columns"] == 2
        assert row["columns"] == "model;r2"

    def test_known_tables_get_their_documented_caption(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        row = read_index(tmp_path).iloc[0]
        label, caption = CAPTIONS["test_metrics.csv"]
        assert row["label"] == label
        assert row["caption"] == caption

    def test_unknown_tables_get_a_derived_label_and_no_caption(self, tmp_path, frame):
        write(tmp_path, "scratch_table.csv", frame)
        row = read_index(tmp_path).iloc[0]
        assert row["label"] == "tab:scratch_table"
        assert pd.isna(row["caption"]) or row["caption"] == ""

    def test_each_file_appears_once(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        write(tmp_path, "test_metrics.csv", frame.head(1))
        index = read_index(tmp_path)
        assert len(index) == 1
        assert index["n_rows"].iloc[0] == 1

    def test_several_tables_accumulate(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        write(tmp_path, "predictions.csv", frame)
        write(tmp_path, "dm_tests.csv", frame)
        assert len(read_index(tmp_path)) == 3

    def test_known_tables_are_ordered_as_documented(self, tmp_path, frame):
        for name in ("dm_tests.csv", "predictions.csv", "test_metrics.csv"):
            write(tmp_path, name, frame)
        expected = [n for n in CAPTIONS if n in
                    {"dm_tests.csv", "predictions.csv", "test_metrics.csv"}]
        assert read_index(tmp_path)["file"].tolist() == expected

    def test_unknown_tables_sort_after_the_documented_ones(self, tmp_path, frame):
        write(tmp_path, "zzz_extra.csv", frame)
        write(tmp_path, "test_metrics.csv", frame)
        assert read_index(tmp_path)["file"].tolist() == ["test_metrics.csv",
                                                         "zzz_extra.csv"]

    def test_unknown_tables_sort_among_themselves_by_name(self, tmp_path, frame):
        write(tmp_path, "b_table.csv", frame)
        write(tmp_path, "a_table.csv", frame)
        assert read_index(tmp_path)["file"].tolist() == ["a_table.csv", "b_table.csv"]

    def test_the_sort_key_is_not_leaked_into_the_file(self, tmp_path, frame):
        write(tmp_path, "test_metrics.csv", frame)
        assert "_rank" not in read_index(tmp_path).columns

    def test_an_existing_index_is_preserved_across_writes(self, tmp_path, frame):
        write(tmp_path, "predictions.csv", frame)
        write(tmp_path, "test_metrics.csv", frame)
        assert set(read_index(tmp_path)["file"]) == {"predictions.csv", "test_metrics.csv"}


class TestCaptions:
    def test_every_caption_entry_is_a_label_and_a_sentence(self):
        for filename, (label, caption) in CAPTIONS.items():
            assert filename.endswith(".csv"), filename
            assert label.startswith("tab:"), filename
            assert caption.strip(), filename

    def test_labels_are_unique(self):
        labels = [label for label, _ in CAPTIONS.values()]
        assert len(labels) == len(set(labels))

    def test_labels_match_their_filenames(self):
        for filename, (label, _) in CAPTIONS.items():
            assert label == f"tab:{filename.removesuffix('.csv')}"

    def test_the_index_file_is_not_itself_a_documented_table(self):
        assert TABLE_INDEX not in CAPTIONS
