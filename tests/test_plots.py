"""Figure tests.

Rendering is checked by building each figure from the shipped result tables and
asserting the structure that carries meaning - how many marks, which colours,
the labels and the axis ranges - rather than comparing pixels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from conftest import make_prices  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from volume_forecast import PROJECT_ROOT, plots  # noqa: E402

TABLES = PROJECT_ROOT / "results" / "tables"


def table(name: str, **kwargs) -> pd.DataFrame:
    path = TABLES / name
    if not path.exists():
        pytest.skip(f"{name} has not been generated; run the pipeline first")
    return pd.read_csv(path, **kwargs)


@pytest.fixture(scope="module", autouse=True)
def style() -> None:
    plots.apply_style()


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def test_metrics() -> pd.DataFrame:
    return table("test_metrics.csv")


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    return table("predictions.csv", parse_dates=["target_date"])


class TestPalette:
    def test_every_colour_is_a_hex_triple(self):
        for name in ("SURFACE", "INK", "MUTED", "GRID", "AXIS", "SERIES_1",
                     "SERIES_2", "BLUE_LIGHT", "POS", "NEG", "CONTEXT"):
            value = getattr(plots, name)
            assert value.startswith("#") and len(value) == 7, name
            int(value[1:], 16)

    def test_the_two_series_slots_are_distinct(self):
        assert plots.SERIES_1 != plots.SERIES_2

    def test_the_diverging_poles_are_distinct(self):
        assert plots.POS != plots.NEG

    def test_mark_specs_stay_inside_the_house_limits(self):
        assert plots.BAR_CAP_PT <= 24.0
        assert plots.LINE_PT == 2.0
        assert plots.CORNER_PT == 4.0
        assert plots.GAP_PT == 2.0

    def test_apply_style_sets_the_surface(self):
        plots.apply_style()
        assert matplotlib.rcParams["figure.facecolor"] == plots.SURFACE
        assert matplotlib.rcParams["axes.facecolor"] == plots.SURFACE

    def test_apply_style_hides_the_top_and_right_spines(self):
        plots.apply_style()
        assert matplotlib.rcParams["axes.spines.top"] is False
        assert matplotlib.rcParams["axes.spines.right"] is False

    def test_apply_style_is_idempotent(self):
        plots.apply_style()
        first = dict(matplotlib.rcParams)
        plots.apply_style()
        assert matplotlib.rcParams["grid.color"] == first["grid.color"]


class TestHelpers:
    def test_billions_formats_to_whole_units(self):
        assert plots.billions(3.5e9) == "4"
        assert plots.billions(1.2e10) == "12"

    def test_model_label_falls_back_to_the_raw_name(self):
        assert plots.model_label("M4_xgboost") == "M4  XGBoost"
        assert plots.model_label("unknown") == "unknown"

    def test_header_returns_a_usable_top_fraction(self):
        fig = plt.figure(figsize=(8.0, 4.0))
        top = plots.header(fig, "A title", "A subtitle that explains the chart.")
        assert 0.5 < top < 1.0

    def test_a_subtitle_costs_vertical_room(self):
        fig = plt.figure(figsize=(8.0, 4.0))
        bare = plots.header(fig, "Title")
        fig2 = plt.figure(figsize=(8.0, 4.0))
        with_subtitle = plots.header(fig2, "Title", "Some explanatory prose here.")
        assert with_subtitle < bare

    def test_header_draws_the_text_it_was_given(self):
        fig = plt.figure(figsize=(8.0, 4.0))
        plots.header(fig, "My title", "My subtitle.")
        drawn = [t.get_text() for t in fig.texts]
        assert "My title" in drawn
        assert any("My subtitle" in text for text in drawn)

    def test_a_long_subtitle_is_wrapped(self):
        fig = plt.figure(figsize=(6.0, 4.0))
        plots.header(fig, "T", "word " * 60)
        subtitle = [t for t in fig.texts if t.get_text().startswith("word")][0]
        assert "\n" in subtitle.get_text()

    def test_band_fraction_respects_the_thickness_cap(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        fig.subplots_adjust(top=0.9, bottom=0.1)
        height_pt = ax.get_position().height * fig.get_figheight() * 72.0
        fraction = plots.band_fraction(ax, 4)
        assert fraction * height_pt / 4 <= plots.BAR_CAP_PT + 1e-9

    def test_band_fraction_always_leaves_air_in_the_band(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        assert plots.band_fraction(ax, 40) <= 0.62

    def test_grouped_geometry_separates_the_bars(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        fig.subplots_adjust(top=0.9, bottom=0.1)
        thickness, offsets = plots.grouped_geometry(ax, 5, 2)
        assert len(offsets) == 2
        assert offsets[0] == pytest.approx(-offsets[1])
        assert abs(offsets[1] - offsets[0]) > thickness  # a gap, not a butt joint

    def test_grouped_geometry_centres_a_single_series(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        _, offsets = plots.grouped_geometry(ax, 5, 1)
        assert offsets == [0.0]

    def test_rounded_bars_adds_one_patch_per_value(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.set_xlim(0, 10)
        ax.set_ylim(-1, 3)
        plots.rounded_bars(ax, [0, 1, 2], [1.0, 5.0, 9.0], thickness=0.5)
        assert len(ax.patches) == 3

    def test_rounded_bars_skips_zero_length_bars(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.set_xlim(0, 10)
        ax.set_ylim(-1, 3)
        plots.rounded_bars(ax, [0, 1], [0.0, 4.0], thickness=0.5)
        assert len(ax.patches) == 1

    def test_rounded_bars_spans_base_to_value(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.set_xlim(0, 10)
        ax.set_ylim(-1, 1)
        plots.rounded_bars(ax, [0.0], [6.0], base=1.0, thickness=0.4)
        bounds = ax.patches[0].get_path().get_extents()
        assert bounds.x0 == pytest.approx(1.0)
        assert bounds.x1 == pytest.approx(6.0)

    def test_rounded_bars_handles_negative_values(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.set_xlim(-5, 5)
        ax.set_ylim(-1, 1)
        plots.rounded_bars(ax, [0.0], [-3.0], thickness=0.4)
        bounds = ax.patches[0].get_path().get_extents()
        assert bounds.x0 == pytest.approx(-3.0)
        assert bounds.x1 == pytest.approx(0.0)

    def test_columns_grow_along_the_y_axis(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.set_xlim(-1, 3)
        ax.set_ylim(0, 10)
        plots.rounded_bars(ax, [1.0], [7.0], thickness=0.4, vertical=True)
        bounds = ax.patches[0].get_path().get_extents()
        assert bounds.y1 == pytest.approx(7.0)
        assert bounds.width == pytest.approx(0.4)

    def test_a_colour_per_bar_is_accepted(self):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.set_xlim(0, 10)
        ax.set_ylim(-1, 2)
        plots.rounded_bars(ax, [0, 1], [3.0, 6.0], thickness=0.4,
                           color=[plots.POS, plots.NEG])
        assert len({p.get_facecolor() for p in ax.patches}) == 2

    def test_save_writes_a_png_and_closes_the_figure(self, tmp_path):
        fig, _ = plt.subplots(figsize=(3.0, 2.0))
        path = plots.save(fig, tmp_path / "nested" / "figure.png")
        assert path.exists() and path.stat().st_size > 0
        assert not plt.fignum_exists(fig.number)

    def test_final_cv_rows_drops_the_intermediate_m4_stage(self):
        frame = pd.DataFrame({
            "model": ["M1_smoother", "M4_xgboost", "M4_xgboost"],
            "stage": ["single", "switches", "hyperparameters"],
            "mean_r2": [0.25, 0.52, 0.53], "se_r2": [0.04, 0.05, 0.04],
        })
        rows = plots.final_cv_rows(frame)
        assert len(rows) == 2
        assert set(rows["stage"]) == {"single", "hyperparameters"}

    def test_final_cv_rows_orders_by_the_model_ladder(self):
        frame = pd.DataFrame({
            "model": ["M3_arx", "M1_smoother"], "stage": ["single", "single"],
            "mean_r2": [0.46, 0.25], "se_r2": [0.04, 0.04],
        })
        assert plots.final_cv_rows(frame)["model"].tolist() == [
            "M1_smoother", "M3_arx"
        ]


class TestFigures:
    """Each figure builds from the real tables and carries the right marks."""

    def test_volume_history(self):
        prices = make_prices("2012-01-03", "2018-12-28", seed=5)
        fig = plots.volume_history(prices, test_start="2017-01-01")
        ax = fig.axes[0]
        assert isinstance(fig, Figure)
        labelled = [line for line in ax.lines if not line.get_label().startswith("_")]
        assert len(labelled) == 2  # daily and the 22-session average
        assert len(ax.get_legend().get_texts()) == 2
        assert ax.get_ylim()[0] == 0

    def test_volume_history_marks_the_split(self):
        prices = make_prices("2012-01-03", "2018-12-28", seed=5)
        fig = plots.volume_history(prices, test_start="2017-01-01")
        assert any(patch.get_alpha() == 0.07 for patch in fig.axes[0].patches)

    def test_log_volume_acf(self):
        acf = table("log_volume_acf.csv")
        fig = plots.log_volume_acf(acf)
        ax = fig.axes[0]
        assert len(ax.patches) == len(acf)
        assert ax.get_ylim() == (0, 1.12)

    def test_calendar_effects_has_two_panels(self):
        fig = plots.calendar_effects(
            table("event_profile.csv"), table("weekday_profile.csv")
        )
        assert len(fig.axes) == 2

    def test_calendar_effects_drops_the_all_days_row(self):
        events = table("event_profile.csv")
        fig = plots.calendar_effects(events, table("weekday_profile.csv"))
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert not any("all days" in label for label in labels)
        assert len(fig.axes[0].patches) == len(events) - 1

    def test_calendar_effects_colours_by_side_of_the_baseline(self):
        fig = plots.calendar_effects(
            table("event_profile.csv"), table("weekday_profile.csv")
        )
        colors = {p.get_facecolor() for p in fig.axes[0].patches}
        assert len(colors) == 2  # above and below the trailing mean

    def test_calendar_effects_uses_one_thickness_across_panels(self):
        fig = plots.calendar_effects(
            table("event_profile.csv"), table("weekday_profile.csv")
        )
        heights = [
            ax.patches[0].get_extents().height for ax in fig.axes
        ]
        assert heights[0] == pytest.approx(heights[1], rel=0.1)

    def test_one_se_rule_marks_the_selected_configuration(self):
        scores = table("cv_config_scores.csv")
        fig = plots.one_se_rule(scores)
        ax = fig.axes[0]
        chosen = scores[(scores["model"] == "M3_arx") & scores["selected"]].iloc[0]
        annotations = [t.get_text() for t in ax.texts]
        assert f"selected: p = {int(chosen['p'])}" in annotations

    def test_one_se_rule_draws_the_threshold(self):
        scores = table("cv_config_scores.csv")
        fig = plots.one_se_rule(scores)
        m3 = scores[scores["model"] == "M3_arx"]
        best = m3.loc[m3["mean_r2"].idxmax()]
        threshold = float(best["mean_r2"] - best["se_r2"])
        levels = [
            line.get_ydata()[0] for line in fig.axes[0].lines
            if len(set(line.get_ydata())) == 1 and len(line.get_ydata()) == 2
        ]
        assert any(level == pytest.approx(threshold) for level in levels)

    def test_one_se_rule_shows_both_exog_settings(self):
        fig = plots.one_se_rule(table("cv_config_scores.csv"))
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels == ["with calendar regressors", "lags only"]

    def test_cv_vs_test_pairs_every_model(self, test_metrics):
        fig = plots.cv_vs_test(table("cv_selected.csv"), test_metrics)
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == [plots.model_label(m) for m in
                          ("M1_smoother", "M2_ols_lags", "M3_arx", "M4_xgboost")]

    def test_cv_vs_test_legend_names_both_periods(self, test_metrics):
        fig = plots.cv_vs_test(table("cv_selected.csv"), test_metrics)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert any("cross-validation" in label for label in labels)
        assert any("test" in label for label in labels)

    def test_test_accuracy_sorts_worst_to_best(self, test_metrics):
        fig = plots.test_accuracy(test_metrics)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert labels[0] == plots.model_label("M0_persistence")
        assert labels[-1] == plots.model_label("M4_xgboost")

    def test_test_accuracy_labels_every_bar(self, test_metrics):
        fig = plots.test_accuracy(test_metrics)
        assert len(fig.axes[0].texts) == len(test_metrics)

    def test_test_accuracy_omits_the_skill_of_the_baseline(self, test_metrics):
        fig = plots.test_accuracy(test_metrics)
        first = sorted(fig.axes[0].texts, key=lambda t: t.xy[1])[0]
        assert "(" not in first.get_text()  # persistence has no skill against itself

    def test_accuracy_by_year_draws_two_series(self):
        by_year = table("test_metrics_by_year.csv")
        fig = plots.accuracy_by_year(by_year)
        ax = fig.axes[0]
        assert len(ax.patches) == len(by_year)
        assert len(ax.get_legend().get_texts()) == by_year["period"].nunique()

    def test_accuracy_by_year_keeps_room_for_negative_scores(self):
        by_year = table("test_metrics_by_year.csv")
        fig = plots.accuracy_by_year(by_year)
        assert fig.axes[0].get_xlim()[0] < float(by_year["r2"].min())

    def test_forecast_vs_actual_has_a_level_and_an_error_panel(self, predictions):
        fig = plots.forecast_vs_actual(predictions)
        assert len(fig.axes) == 2
        assert "billions" in fig.axes[0].get_ylabel()
        assert "%" in fig.axes[1].get_ylabel()

    def test_forecast_vs_actual_plots_both_series(self, predictions):
        fig = plots.forecast_vs_actual(predictions)
        assert len(fig.axes[0].lines) == 2
        assert len(fig.axes[0].get_legend().get_texts()) == 2

    def test_forecast_vs_actual_accepts_another_model(self, predictions):
        fig = plots.forecast_vs_actual(predictions, model="M3_arx")
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert any("AR(3)-X" in label for label in labels)

    def test_forecast_scatter_panels_share_one_square_scale(self, predictions,
                                                            test_metrics):
        fig = plots.forecast_scatter(predictions, test_metrics=test_metrics)
        assert len(fig.axes) == 2
        for ax in fig.axes:
            assert ax.get_xlim() == ax.get_ylim()
            assert ax.get_aspect() == 1.0

    def test_forecast_scatter_plots_every_session(self, predictions, test_metrics):
        fig = plots.forecast_scatter(predictions, test_metrics=test_metrics)
        assert fig.axes[0].collections[0].get_offsets().shape[0] == len(predictions)

    def test_forecast_scatter_reports_the_scores(self, predictions, test_metrics):
        fig = plots.forecast_scatter(predictions, test_metrics=test_metrics)
        headings = [t.get_text() for ax in fig.axes for t in ax.texts]
        assert any("R-squared 0.65" in text for text in headings)

    def test_forecast_scatter_works_without_scores(self, predictions):
        fig = plots.forecast_scatter(predictions)
        assert len(fig.axes) == 2

    def test_feature_importance_shows_the_requested_number(self):
        fig = plots.feature_importance(table("m4_feature_importance.csv"), top_n=10)
        assert len(fig.axes[0].patches) == 10

    def test_feature_importance_puts_the_largest_at_the_top(self):
        importance = table("m4_feature_importance.csv")
        fig = plots.feature_importance(importance, top_n=5)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        top = importance["feature"].iloc[0]
        assert labels[-1] == plots.FEATURE_LABELS.get(top, top.replace("_", " "))

    def test_feature_importance_labels_are_prose(self):
        fig = plots.feature_importance(table("m4_feature_importance.csv"))
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert not any("_" in label for label in labels)

    def test_m3_coefficients_drops_the_intercept_by_default(self):
        coefficients = table("m3_coefficients.csv")
        fig = plots.m3_coefficients(coefficients)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert len(labels) == len(coefficients) - 1
        assert "intercept" not in labels

    def test_m3_coefficients_can_keep_the_intercept(self):
        coefficients = table("m3_coefficients.csv")
        fig = plots.m3_coefficients(coefficients, drop_intercept=False)
        assert len(fig.axes[0].get_yticklabels()) == len(coefficients)

    def test_m3_coefficients_separates_significance(self):
        fig = plots.m3_coefficients(table("m3_coefficients.csv"))
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels == ["significant at 5%", "not significant"]

    def test_m3_coefficients_is_centred_on_zero(self):
        fig = plots.m3_coefficients(table("m3_coefficients.csv"))
        low, high = fig.axes[0].get_xlim()
        assert low == pytest.approx(-high)

    def test_m3_coefficients_sorts_by_effect(self):
        coefficients = table("m3_coefficients.csv")
        fig = plots.m3_coefficients(coefficients)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        expected = coefficients[coefficients["term"] != "const"].sort_values(
            "coefficient"
        )
        assert labels == [
            plots.TERM_LABELS.get(name, name.replace("_", " "))
            for name in expected["term"]
        ]

    def test_m3_coefficients_draws_a_marker_per_term(self):
        coefficients = table("m3_coefficients.csv")
        fig = plots.m3_coefficients(coefficients)
        drawn = np.concatenate([
            line.get_xdata() for line in fig.axes[0].lines
            if line.get_marker() == "o"
        ])
        assert sorted(drawn) == pytest.approx(
            sorted(coefficients.loc[coefficients["term"] != "const", "coefficient"])
        )


class TestEveryFigureRenders:
    """A last pass: each figure must survive an actual render to disk."""

    def test_all_figures_save(self, tmp_path: Path, predictions, test_metrics):
        prices = make_prices("2012-01-03", "2018-12-28", seed=5)
        figures = {
            "history": plots.volume_history(prices),
            "acf": plots.log_volume_acf(table("log_volume_acf.csv")),
            "calendar": plots.calendar_effects(
                table("event_profile.csv"), table("weekday_profile.csv")
            ),
            "one_se": plots.one_se_rule(table("cv_config_scores.csv")),
            "cv_vs_test": plots.cv_vs_test(table("cv_selected.csv"), test_metrics),
            "accuracy": plots.test_accuracy(test_metrics),
            "by_year": plots.accuracy_by_year(table("test_metrics_by_year.csv")),
            "series": plots.forecast_vs_actual(predictions),
            "scatter": plots.forecast_scatter(predictions, test_metrics=test_metrics),
            "importance": plots.feature_importance(table("m4_feature_importance.csv")),
            "coefficients": plots.m3_coefficients(table("m3_coefficients.csv")),
        }
        for name, figure in figures.items():
            path = plots.save(figure, tmp_path / f"{name}.png")
            assert path.stat().st_size > 5_000, name


class TestCaptionIndex:
    def test_every_figure_has_a_label_and_a_caption(self):
        for filename, (label, caption) in plots.CAPTIONS.items():
            assert filename.endswith(".png"), filename
            assert label.startswith("fig:"), filename
            assert caption.strip(), filename

    def test_labels_are_unique(self):
        labels = [label for label, _ in plots.CAPTIONS.values()]
        assert len(labels) == len(set(labels))

    def test_filenames_are_numbered_in_report_order(self):
        numbers = [int(name[:2]) for name in plots.CAPTIONS]
        assert numbers == sorted(numbers)
        assert numbers == list(range(1, len(numbers) + 1))

    def test_write_index_lists_every_figure(self, tmp_path):
        path = plots.write_index(tmp_path, list(plots.CAPTIONS))
        index = pd.read_csv(path)
        assert list(index.columns) == ["figure_id", "file", "label", "caption"]
        assert index["file"].tolist() == list(plots.CAPTIONS)

    def test_write_index_falls_back_for_unknown_figures(self, tmp_path):
        index = pd.read_csv(plots.write_index(tmp_path, ["99_extra.png"]))
        assert index["label"].iloc[0] == "fig:99_extra"


class TestAblationFigures:
    """Figures for the VIX ablation; they skip until script 07 has been run."""

    @staticmethod
    @pytest.fixture(scope="class")
    def seed_scores():
        return table("vix_seed_scores.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def significance():
        return table("vix_significance.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def fold_scores():
        return table("vix_fold_scores.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def ablation_metrics():
        return table("vix_test_metrics.csv")

    def test_ablation_plots_both_variants(self, seed_scores, significance):
        fig = plots.vix_ablation(seed_scores, significance)
        assert len(fig.axes) == 2
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert len(labels) == 2
        assert any("with VIX" in label for label in labels)

    def test_ablation_draws_one_marker_per_seed(self, seed_scores, significance):
        fig = plots.vix_ablation(seed_scores, significance)
        n_seeds = seed_scores["seed"].nunique()
        drawn = [line for line in fig.axes[0].lines if line.get_marker() == "o"]
        assert sum(len(line.get_xdata()) for line in drawn) == 2 * n_seeds

    def test_ablation_difference_panel_is_centred_on_zero(self, seed_scores,
                                                          significance):
        fig = plots.vix_ablation(seed_scores, significance)
        low, high = fig.axes[1].get_xlim()
        assert low == pytest.approx(-high)

    def test_by_period_covers_every_fold_plus_the_test(self, fold_scores,
                                                       ablation_metrics):
        fig = plots.vix_by_period(fold_scores, ablation_metrics)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert len(labels) == fold_scores["validation_year"].nunique() + 1
        assert "test" in labels[-1]

    def test_by_period_colours_gains_and_losses_differently(self, fold_scores,
                                                            ablation_metrics):
        wide = fold_scores.pivot(index="validation_year", columns="variant", values="r2")
        delta = wide["with_vix"] - wide["without_vix"]
        fig = plots.vix_by_period(fold_scores, ablation_metrics)
        expected = 2 if (delta > 0).any() and (delta < 0).any() else 1
        assert len({p.get_facecolor() for p in fig.axes[0].patches}) == expected

    def test_both_ablation_figures_save(self, tmp_path, seed_scores, significance,
                                        fold_scores, ablation_metrics):
        for name, figure in (
            ("ablation", plots.vix_ablation(seed_scores, significance)),
            ("by_period", plots.vix_by_period(fold_scores, ablation_metrics)),
        ):
            assert plots.save(figure, tmp_path / f"{name}.png").stat().st_size > 5_000


class TestIndexScansDisk:
    def test_index_without_a_list_picks_up_whatever_is_there(self, tmp_path):
        for name in ("11_m3_coefficients.png", "01_volume_history.png"):
            (tmp_path / name).write_bytes(b"x")
        index = pd.read_csv(plots.write_index(tmp_path))
        assert index["file"].tolist() == ["01_volume_history.png",
                                          "11_m3_coefficients.png"]

    def test_unknown_figures_sort_after_the_documented_ones(self, tmp_path):
        for name in ("zz_extra.png", "02_log_volume_acf.png"):
            (tmp_path / name).write_bytes(b"x")
        index = pd.read_csv(plots.write_index(tmp_path))
        assert index["file"].tolist() == ["02_log_volume_acf.png", "zz_extra.png"]

    def test_an_empty_directory_still_writes_a_parseable_header(self, tmp_path):
        index = pd.read_csv(plots.write_index(tmp_path))
        assert index.empty
        assert list(index.columns) == ["figure_id", "file", "label", "caption"]
