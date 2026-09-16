from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import make_prices, make_vix
from volume_forecast import PROJECT_ROOT, load_config
from volume_forecast import cli


class TestLoadConfig:
    def test_reads_an_explicit_path(self, tmp_path):
        path = tmp_path / "custom.yaml"
        path.write_text(yaml.safe_dump({"seed": 1, "paths": {"results": "r"}}))
        assert load_config(path)["seed"] == 1

    def test_accepts_a_string_path(self, tmp_path):
        path = tmp_path / "custom.yaml"
        path.write_text("seed: 2\n")
        assert load_config(str(path))["seed"] == 2

    def test_defaults_to_the_project_config(self):
        assert load_config() == load_config(PROJECT_ROOT / "config.yaml")

    def test_a_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "absent.yaml")

    def test_project_root_points_at_the_repository(self):
        assert (PROJECT_ROOT / "config.yaml").exists()
        assert (PROJECT_ROOT / "src" / "volume_forecast").is_dir()


class TestBaseParser:
    def test_defaults(self):
        args = cli.base_parser("desc").parse_args([])
        assert args.config is None
        assert args.quiet is False

    def test_config_is_accepted(self):
        assert cli.base_parser("d").parse_args(["--config", "x.yaml"]).config == "x.yaml"

    def test_quiet_is_a_flag(self):
        assert cli.base_parser("d").parse_args(["--quiet"]).quiet is True

    def test_the_description_is_carried(self):
        assert cli.base_parser("my description").description == "my description"

    def test_unknown_arguments_are_rejected(self):
        with pytest.raises(SystemExit):
            cli.base_parser("d").parse_args(["--nope"])

    def test_it_returns_a_parser(self):
        assert isinstance(cli.base_parser("d"), argparse.ArgumentParser)


class TestSetup:
    def test_returns_the_parsed_config(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("seed: 7\n")
        args = cli.base_parser("d").parse_args(["--config", str(path)])
        assert cli.setup(args) == {"seed": 7}

    @staticmethod
    def _configured_level(tmp_path, monkeypatch, argv: list[str]) -> int:
        # pytest owns the root logger, so basicConfig would be a no-op here;
        # capture the level it was asked for instead.
        captured: dict[str, int] = {}
        monkeypatch.setattr(
            logging, "basicConfig", lambda **kwargs: captured.update(kwargs)
        )
        path = tmp_path / "c.yaml"
        path.write_text("seed: 7\n")
        cli.setup(cli.base_parser("d").parse_args(["--config", str(path), *argv]))
        return captured["level"]

    def test_verbose_runs_log_at_info(self, tmp_path, monkeypatch):
        assert self._configured_level(tmp_path, monkeypatch, []) == logging.INFO

    def test_quiet_runs_log_at_warning(self, tmp_path, monkeypatch):
        assert self._configured_level(tmp_path, monkeypatch, ["--quiet"]) == logging.WARNING


class TestSeedOf:
    def test_reads_the_seed_key(self):
        assert cli.seed_of({"seed": 11}) == 11

    def test_tolerates_the_noseed_spelling(self):
        assert cli.seed_of({"noseed": 42}) == 42

    def test_seed_wins_over_noseed(self):
        assert cli.seed_of({"noseed": 1, "seed": 2}) == 2

    def test_falls_back_to_the_default(self):
        assert cli.seed_of({}) == 42

    def test_the_default_is_overridable(self):
        assert cli.seed_of({}, default=7) == 7

    def test_the_value_is_coerced_to_an_integer(self):
        assert cli.seed_of({"seed": "13"}) == 13

    def test_the_shipped_config_carries_a_seed(self):
        assert isinstance(cli.seed_of(load_config()), int)


class TestPaths:
    def test_relative_paths_hang_off_the_project_root(self):
        assert cli.resolve("artifacts") == PROJECT_ROOT / "artifacts"

    def test_absolute_paths_are_left_alone(self, tmp_path):
        assert cli.resolve(tmp_path) == tmp_path

    def test_path_objects_are_accepted(self):
        assert cli.resolve(Path("results")) == PROJECT_ROOT / "results"

    def test_artifacts_dir_is_created(self, cfg):
        directory = cli.artifacts_dir(cfg)
        assert directory.is_dir()
        assert directory == Path(cfg["paths"]["artifacts"])

    def test_results_dir_is_created(self, cfg):
        assert cli.results_dir(cfg).is_dir()

    def test_calling_twice_is_harmless(self, cfg):
        assert cli.artifacts_dir(cfg) == cli.artifacts_dir(cfg)

    def test_nested_directories_are_created(self, cfg, tmp_path):
        cfg["paths"]["results"] = str(tmp_path / "a" / "b" / "c")
        assert cli.results_dir(cfg).is_dir()


class TestBuildAllFeatures:
    def test_builds_from_the_configured_csv_files(self, cfg, tmp_path, monkeypatch):
        prices = make_prices("2012-01-03", "2014-12-31", seed=9)
        price_csv = tmp_path / "prices.csv"
        prices.to_csv(price_csv, index_label="Date")
        cfg["paths"]["raw_csv"] = str(price_csv)

        frame = cli.build_all_features(cfg)
        assert not frame.empty
        assert "log_v" in frame.columns
        assert not any(c.startswith("vix_") for c in frame.columns)

    def test_vix_is_loaded_and_aligned_when_requested(self, cfg, tmp_path):
        prices = make_prices("2012-01-03", "2014-12-31", seed=9)
        price_csv = tmp_path / "prices.csv"
        prices.to_csv(price_csv, index_label="Date")
        vix_csv = tmp_path / "vix.csv"
        make_vix(prices.index).to_csv(vix_csv, index_label="Date")
        cfg["paths"]["raw_csv"] = str(price_csv)
        cfg["paths"]["vix_csv"] = str(vix_csv)
        cfg["features"]["include_vix"] = True

        frame = cli.build_all_features(cfg)
        assert "vix_log" in frame.columns


class TestLoadFeatures:
    def test_an_existing_cache_is_reused(self, cfg, monkeypatch, small_features):
        path = cli.artifacts_dir(cfg) / "features.parquet"
        small_features.to_parquet(path)

        def fail(_cfg):
            raise AssertionError("features were rebuilt despite a cache")

        monkeypatch.setattr(cli, "build_all_features", fail)
        loaded = cli.load_features(cfg)
        assert len(loaded) == len(small_features)

    def test_a_missing_cache_is_built_and_stored(self, cfg, monkeypatch, small_features):
        calls: list[int] = []

        def build(_cfg):
            calls.append(1)
            return small_features

        monkeypatch.setattr(cli, "build_all_features", build)
        first = cli.load_features(cfg)
        assert len(calls) == 1
        assert (cli.artifacts_dir(cfg) / "features.parquet").exists()

        second = cli.load_features(cfg)
        assert len(calls) == 1  # served from the cache the second time
        assert len(second) == len(first)

    def test_the_cache_round_trips_the_frame(self, cfg, monkeypatch, small_features):
        monkeypatch.setattr(cli, "build_all_features", lambda _cfg: small_features)
        cli.load_features(cfg)
        cached = pd.read_parquet(cli.artifacts_dir(cfg) / "features.parquet")
        pd.testing.assert_frame_equal(cached, small_features)
