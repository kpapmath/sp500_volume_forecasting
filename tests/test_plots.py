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
        top = plots.header(fig, "A title", "A description of the chart.")
        assert 0.5 < top < 1.0

    def test_the_description_costs_no_vertical_room(self):
        fig = plt.figure(figsize=(8.0, 4.0))
        bare = plots.header(fig, "Title")
        fig2 = plt.figure(figsize=(8.0, 4.0))
        described = plots.header(fig2, "Title", "Some explanatory prose here. " * 8)
        assert described == pytest.approx(bare)

    def test_header_draws_the_title_only(self):
        fig = plt.figure(figsize=(8.0, 4.0))
        plots.header(fig, "My title", "My description.")
        drawn = [t.get_text() for t in fig.texts]
        assert drawn == ["My title"]

    def test_header_records_what_it_does_not_draw(self):
        fig = plt.figure(figsize=(8.0, 4.0))
        plots.header(fig, "My title", "My description.")
        meta = plots.figure_metadata(fig)
        assert meta["title"] == "My title"
        assert meta["description"] == "My description."

    def test_a_figure_without_a_description_records_only_its_title(self):
        fig = plt.figure(figsize=(8.0, 4.0))
        plots.header(fig, "My title")
        assert plots.figure_metadata(fig) == {"title": "My title"}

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


class TestMetadata:
    """The prose that is not drawn has to survive the trip to disk."""

    def test_set_metadata_accumulates_across_calls(self):
        fig = plt.figure(figsize=(3.0, 2.0))
        plots.set_metadata(fig, title="T")
        plots.set_metadata(fig, description="D")
        assert plots.figure_metadata(fig) == {"title": "T", "description": "D"}

    def test_empty_fields_are_ignored(self):
        fig = plt.figure(figsize=(3.0, 2.0))
        plots.set_metadata(fig, title="T", description=None, label="")
        assert plots.figure_metadata(fig) == {"title": "T"}

    def test_figure_metadata_is_a_copy(self):
        fig = plt.figure(figsize=(3.0, 2.0))
        plots.set_metadata(fig, title="T")
        plots.figure_metadata(fig)["title"] = "changed"
        assert plots.figure_metadata(fig)["title"] == "T"

    def test_png_metadata_uses_the_chunk_names(self):
        fig = plt.figure(figsize=(3.0, 2.0))
        plots.header(fig, "A title", "A description.")
        chunks = plots.png_metadata(fig)
        assert chunks["Title"] == "A title"
        assert chunks["Description"] == "A description."

    def test_png_metadata_folds_in_the_caption_index(self):
        fig = plt.figure(figsize=(3.0, 2.0))
        plots.header(fig, "A title")
        chunks = plots.png_metadata(fig, "02_log_volume_acf.png")
        label, caption = plots.CAPTIONS["02_log_volume_acf.png"]
        assert chunks["Label"] == label
        assert chunks["Caption"] == caption

    def test_png_metadata_omits_what_it_does_not_have(self):
        fig = plt.figure(figsize=(3.0, 2.0))
        plots.header(fig, "A title")
        assert plots.png_metadata(fig, "99_unknown.png") == {"Title": "A title"}

    def test_the_metadata_round_trips_through_the_file(self, tmp_path):
        fig = plt.figure(figsize=(3.0, 2.0))
        plots.header(fig, "A title", "A description.")
        path = plots.save(fig, tmp_path / "02_log_volume_acf.png")
        written = plots.read_metadata(path)
        assert written["Title"] == "A title"
        assert written["Description"] == "A description."
        assert written["Label"] == plots.CAPTIONS["02_log_volume_acf.png"][0]

    def test_read_metadata_tolerates_a_missing_file(self, tmp_path):
        assert plots.read_metadata(tmp_path / "absent.png") == {}

    def test_read_metadata_tolerates_a_file_that_is_not_a_png(self, tmp_path):
        path = tmp_path / "broken.png"
        path.write_bytes(b"not a png")
        assert plots.read_metadata(path) == {}

    def test_every_rendered_figure_carries_its_description(self, tmp_path):
        fig = plots.volume_history(make_prices("2015-01-02", "2018-12-28", seed=3))
        path = plots.save(fig, tmp_path / "01_volume_history.png")
        assert plots.read_metadata(path)["Description"].strip()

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
        # Read off the table rather than hard-coded: M4's score moves with the
        # XGBoost build, and what this figure owes the reader is the score the
        # results actually carry.
        score = float(
            test_metrics.loc[test_metrics["model"] == "M4_xgboost", "r2"].iloc[0]
        )
        assert any(f"R-squared {score:.2f}" in text for text in headings)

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
        assert list(index.columns) == ["figure_id", "file", "label", "caption",
                                       "title", "description"]
        assert index["file"].tolist() == list(plots.CAPTIONS)

    def test_write_index_falls_back_for_unknown_figures(self, tmp_path):
        index = pd.read_csv(plots.write_index(tmp_path, ["99_extra.png"]))
        assert index["label"].iloc[0] == "fig:99_extra"

    def test_write_index_carries_the_prose_out_of_the_png(self, tmp_path):
        fig = plt.figure(figsize=(3.0, 2.0))
        plots.header(fig, "A title", "A description.")
        plots.save(fig, tmp_path / "02_log_volume_acf.png")
        row = pd.read_csv(plots.write_index(tmp_path)).iloc[0]
        assert row["title"] == "A title"
        assert row["description"] == "A description."


class TestShapFigures:
    """The four SHAP figures; they skip until stage 4 has written their tables."""

    @staticmethod
    @pytest.fixture(scope="class")
    def shap_values():
        return table("m4_shap_values.csv", parse_dates=["date"])

    @staticmethod
    @pytest.fixture(scope="class")
    def shap_summary():
        return table("m4_shap_summary.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def by_group():
        return table("m4_shap_by_group.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def vs_gain():
        return table("m4_shap_vs_gain.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def session():
        return table("m4_shap_session.csv", parse_dates=["date", "target_date"])

    @staticmethod
    @pytest.fixture(scope="class")
    def features():
        from volume_forecast import cli, load_config

        return cli.load_features(load_config())

    def test_beeswarm_draws_one_strip_per_requested_feature(
        self, shap_values, shap_summary, features
    ):
        fig = plots.shap_beeswarm(shap_values, shap_summary, features, top_n=8)
        assert len(fig.axes[0].collections) == 8
        assert len(fig.axes[0].get_yticklabels()) == 8

    def test_beeswarm_plots_every_session_in_every_strip(
        self, shap_values, shap_summary, features
    ):
        fig = plots.shap_beeswarm(shap_values, shap_summary, features, top_n=4)
        for strip in fig.axes[0].collections:
            assert strip.get_offsets().shape[0] == len(shap_values)

    def test_beeswarm_puts_the_strongest_feature_at_the_top(
        self, shap_values, shap_summary, features
    ):
        fig = plots.shap_beeswarm(shap_values, shap_summary, features, top_n=5)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        # Tick labels run bottom-to-top, so the strongest feature is last.
        assert labels[-1] == plots.feature_label(shap_summary["feature"].iloc[0])

    def test_beeswarm_is_centred_on_zero(self, shap_values, shap_summary, features):
        low, high = plots.shap_beeswarm(
            shap_values, shap_summary, features, top_n=6
        ).axes[0].get_xlim()
        assert low == pytest.approx(-high)

    def test_beeswarm_colours_by_the_feature_value_not_the_contribution(
        self, shap_values, shap_summary, features
    ):
        # The whole point of the colour channel: it has to come from the
        # feature's own percentile, or the strips say nothing the x-axis
        # did not already say.
        top = shap_summary["feature"].iloc[0]
        fig = plots.shap_beeswarm(shap_values, shap_summary, features, top_n=1)
        drawn = fig.axes[0].collections[0].get_array()
        expected = features.loc[shap_values["date"], top].rank(pct=True)
        assert np.asarray(drawn) == pytest.approx(expected.to_numpy())

    def test_beeswarm_carries_a_value_legend(
        self, shap_values, shap_summary, features
    ):
        fig = plots.shap_beeswarm(shap_values, shap_summary, features, top_n=4)
        bar = fig.axes[-1]
        assert [t.get_text() for t in bar.get_yticklabels()] == ["low", "high"]

    def test_by_group_draws_every_group(self, by_group):
        fig = plots.shap_by_group(by_group)
        assert len(fig.axes[0].patches) == len(by_group)

    def test_by_group_puts_the_largest_share_at_the_top(self, by_group):
        fig = plots.shap_by_group(by_group)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        leader = by_group.sort_values("share")["group"].iloc[-1]
        assert labels[-1] == plots.GROUP_LABELS[leader]

    def test_by_group_reports_how_many_predictors_were_used(self, by_group):
        fig = plots.shap_by_group(by_group)
        annotations = [t.get_text() for t in fig.axes[0].texts]
        row = by_group.iloc[0]
        assert any(f"{row['n_used']}/{row['n_features']} used" in text
                   for text in annotations)

    def test_by_group_labels_every_group_in_prose(self, by_group):
        fig = plots.shap_by_group(by_group)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert not any("_" in label for label in labels)

    def test_vs_gain_draws_a_pair_of_markers_per_feature(self, vs_gain):
        fig = plots.shap_vs_gain(vs_gain, top_n=9)
        markers = [line for line in fig.axes[0].lines if line.get_marker() == "o"]
        assert len(markers) == 2
        assert all(len(line.get_xdata()) == 9 for line in markers)

    def test_vs_gain_connects_the_two_measures(self, vs_gain):
        fig = plots.shap_vs_gain(vs_gain, top_n=7)
        connectors = [line for line in fig.axes[0].lines if line.get_marker() == "None"]
        assert len(connectors) == 7

    def test_vs_gain_follows_the_shap_ranking(self, vs_gain):
        fig = plots.shap_vs_gain(vs_gain, top_n=6)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        ranked = vs_gain.sort_values("shap_rank")["feature"].head(6)
        assert labels == [plots.feature_label(name) for name in ranked][::-1]

    def test_vs_gain_names_both_measures(self, vs_gain):
        fig = plots.shap_vs_gain(vs_gain)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels == ["share of split gain", "share of SHAP contribution"]

    def test_waterfall_draws_a_step_for_every_row_but_the_base(self, session):
        fig = plots.shap_waterfall(session)
        assert len(fig.axes[0].patches) == len(session) - 1

    def test_waterfall_steps_start_where_the_last_one_ended(self, session):
        fig = plots.shap_waterfall(session)
        # Each bar spans [cumulative - shap, cumulative], so the union of the
        # bar extents has to reproduce the running total.
        spans = sorted(patch.get_path().get_extents().intervalx.tolist()
                       for patch in fig.axes[0].patches)
        expected = sorted(
            sorted((float(row.cumulative - row.shap), float(row.cumulative)))
            for row in session.itertuples() if row.kind != "base"
        )
        assert np.asarray(spans) == pytest.approx(np.asarray(expected), abs=1e-6)

    def test_waterfall_ignores_the_base_when_scaling(self, session):
        # The base is around +21.7 log points and the steps are hundredths of
        # one; including it would flatten every step the figure is drawn for.
        low, high = plots.shap_waterfall(session).axes[0].get_xlim()
        steps = session[session["kind"] != "base"]
        assert low > steps["cumulative"].min() - 1.0
        assert high < steps["cumulative"].max() + 1.0

    def test_waterfall_colours_the_two_directions_apart(self, session):
        fig = plots.shap_waterfall(session)
        colors = {patch.get_facecolor() for patch in fig.axes[0].patches}
        steps = session[session["kind"] != "base"]["shap"]
        assert len(colors) == (2 if (steps > 0).any() and (steps < 0).any() else 1)

    def test_waterfall_names_the_session_it_explains(self, session):
        fig = plots.shap_waterfall(session)
        date = str(pd.Timestamp(session["target_date"].iloc[0]).date())
        assert date in plots.figure_metadata(fig)["title"]

    def test_all_shap_figures_save(self, tmp_path, shap_values, shap_summary,
                                   features, by_group, vs_gain, session):
        figures = {
            "beeswarm": plots.shap_beeswarm(shap_values, shap_summary, features),
            "by_group": plots.shap_by_group(by_group),
            "vs_gain": plots.shap_vs_gain(vs_gain),
            "waterfall": plots.shap_waterfall(session),
        }
        for name, figure in figures.items():
            path = plots.save(figure, tmp_path / f"{name}.png")
            assert path.stat().st_size > 5_000, name


class TestFeatureLabels:
    def test_every_predictor_the_pipeline_builds_has_prose(self):
        # The SHAP figures surface features the gain chart never reached, so a
        # missing label now shows up as a raw column name on a published figure.
        summary = table("m4_shap_summary.csv")
        missing = [name for name in summary["feature"]
                   if name not in plots.FEATURE_LABELS]
        assert missing == []

    def test_a_label_never_falls_back_to_the_raw_name(self):
        for name, label in plots.FEATURE_LABELS.items():
            assert "_" not in label, name

    def test_an_unknown_feature_is_de_underscored(self):
        assert plots.feature_label("some_new_column") == "some new column"

    def test_every_feature_group_has_a_label(self):
        from volume_forecast.features import feature_groups

        assert set(plots.GROUP_LABELS) == set(feature_groups([]))


class TestResidualFigures:
    """The six residual diagnostic figures; they skip until stage 6 has run."""

    @staticmethod
    @pytest.fixture(scope="class")
    def residual_frame():
        return table("residuals.csv", parse_dates=["target_date"])

    @staticmethod
    @pytest.fixture(scope="class")
    def summary():
        return table("residual_summary.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def acf():
        return table("residual_acf.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def profile():
        return table("residual_variance_profile.csv")

    @staticmethod
    @pytest.fixture(scope="class")
    def scoreboard_tables():
        return {
            "summary": table("residual_summary.csv"),
            "ljung_box": table("residual_ljung_box.csv"),
            "arch": table("residual_arch_lm.csv"),
            "hetero": table("residual_heteroscedasticity.csv"),
            "normality": table("residual_normality.csv"),
        }

    def test_the_series_palette_has_no_duplicate_colours(self):
        # POS and SERIES_1 are the same hex, so slicing the palette in order
        # would draw two models identically.
        assert len(set(plots.RESIDUAL_SERIES)) == len(plots.RESIDUAL_SERIES)

    def test_distribution_draws_one_panel_per_model(self, residual_frame, summary):
        fig = plots.residual_distribution(residual_frame, summary)
        assert len(fig.axes) == 5

    def test_distribution_panels_share_one_x_scale(self, residual_frame, summary):
        fig = plots.residual_distribution(residual_frame, summary)
        limits = {ax.get_xlim() for ax in fig.axes}
        assert len(limits) == 1

    def test_distribution_overlays_a_normal_curve(self, residual_frame, summary):
        fig = plots.residual_distribution(residual_frame, summary)
        curve = fig.axes[0].lines[0].get_ydata()
        # The standard normal peaks at 1/sqrt(2*pi).
        assert curve.max() == pytest.approx(0.3989, abs=1e-3)

    def test_distribution_reports_the_shape_statistics(self, residual_frame, summary):
        fig = plots.residual_distribution(residual_frame, summary)
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        assert any("skew" in text and "kurt" in text for text in texts)

    def test_qq_panels_are_all_the_same_size(self, residual_frame):
        # Regression guard: per-panel limits under `sharey` left the five
        # panels different sizes, which destroys the comparison.
        fig = plots.residual_qq(residual_frame)
        boxes = [tuple(np.round(ax.get_position().size, 6)) for ax in fig.axes]
        assert len(set(boxes)) == 1

    def test_qq_panels_share_one_square_scale(self, residual_frame):
        fig = plots.residual_qq(residual_frame)
        for ax in fig.axes:
            assert ax.get_xlim() == pytest.approx(ax.get_ylim())
        assert len({ax.get_xlim() for ax in fig.axes}) == 1

    def test_qq_plots_every_session(self, residual_frame):
        fig = plots.residual_qq(residual_frame)
        points = [line for line in fig.axes[0].lines if line.get_marker() == "o"]
        n = len(residual_frame[(residual_frame["model"] == "M0_persistence")
                               & (residual_frame["scale"] == "log")])
        assert len(points[0].get_xdata()) == n

    def test_acf_draws_an_acf_and_a_pacf_row(self, acf):
        fig = plots.residual_acf(acf)
        assert len(fig.axes) == 10
        labels = [ax.get_ylabel() for ax in fig.axes if ax.get_ylabel()]
        assert labels == ["ACF", "PACF"]

    def test_acf_stops_at_the_requested_lag(self, acf):
        fig = plots.residual_acf(acf, max_lag=12)
        assert fig.axes[0].get_xlim()[1] == pytest.approx(12.8)

    def test_acf_draws_one_stem_per_lag(self, acf):
        fig = plots.residual_acf(acf, max_lag=15)
        assert len(fig.axes[0].collections[0].get_segments()) == 15

    def test_acf_shades_the_white_noise_band(self, acf):
        fig = plots.residual_acf(acf)
        band = float(acf["wn_band"].iloc[0])
        # `axhspan` spans the axes in x and data coordinates in y, so the
        # rectangle's y position is the number worth asserting on.
        span = fig.axes[0].patches[0]
        assert span.get_y() == pytest.approx(-band)
        assert span.get_height() == pytest.approx(2 * band)

    def test_volatility_figure_has_a_lag_panel_and_a_time_panel(self, acf,
                                                               residual_frame):
        fig = plots.residual_volatility_clustering(acf, residual_frame)
        assert len(fig.axes) == 2

    def test_volatility_figure_plots_every_model(self, acf, residual_frame):
        fig = plots.residual_volatility_clustering(acf, residual_frame)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert len(labels) == 5

    def test_volatility_figure_gives_each_model_its_own_colour(self, acf,
                                                              residual_frame):
        fig = plots.residual_volatility_clustering(acf, residual_frame)
        drawn = [line.get_color() for line in fig.axes[0].lines
                 if line.get_marker() == "o"]
        assert len(set(drawn)) == len(drawn)

    def test_heteroscedasticity_draws_one_panel_per_model(self, residual_frame,
                                                         profile):
        fig = plots.residual_heteroscedasticity(residual_frame, profile)
        assert len(fig.axes) == 5

    def test_heteroscedasticity_draws_a_symmetric_envelope(self, residual_frame,
                                                          profile):
        fig = plots.residual_heteroscedasticity(residual_frame, profile)
        # The scatter also uses "o"; the envelope is the connected pair.
        envelope = [line for line in fig.axes[0].lines
                    if line.get_marker() == "o" and line.get_linestyle() != "None"]
        assert len(envelope) == 2
        upper, lower = (np.asarray(line.get_ydata()) for line in envelope)
        assert upper == pytest.approx(-lower)

    def test_scoreboard_has_a_row_per_test_and_a_column_per_model(
        self, scoreboard_tables
    ):
        fig = plots.residual_scoreboard(scoreboard_tables)
        ax = fig.axes[0]
        assert len(ax.get_yticklabels()) == len(plots.SCOREBOARD_ROWS)
        assert len(ax.get_xticklabels()) == 5

    def test_scoreboard_fills_every_cell(self, scoreboard_tables):
        fig = plots.residual_scoreboard(scoreboard_tables)
        assert len(fig.axes[0].patches) == len(plots.SCOREBOARD_ROWS) * 5

    def test_scoreboard_colours_rejections_apart_from_passes(self, scoreboard_tables):
        fig = plots.residual_scoreboard(scoreboard_tables)
        colours = {p.get_facecolor()[:3] for p in fig.axes[0].patches}
        assert len(colours) == 2

    def test_scoreboard_reads_top_to_bottom(self, scoreboard_tables):
        # An inverted y-axis: row 0 is the first test, at the top.
        low, high = plots.residual_scoreboard(scoreboard_tables).axes[0].get_ylim()
        assert low > high

    def test_all_residual_figures_save(self, tmp_path, residual_frame, summary,
                                       acf, profile, scoreboard_tables):
        figures = {
            "distribution": plots.residual_distribution(residual_frame, summary),
            "qq": plots.residual_qq(residual_frame),
            "acf": plots.residual_acf(acf),
            "clustering": plots.residual_volatility_clustering(acf, residual_frame),
            "hetero": plots.residual_heteroscedasticity(residual_frame, profile),
            "scoreboard": plots.residual_scoreboard(scoreboard_tables),
        }
        for name, figure in figures.items():
            path = plots.save(figure, tmp_path / f"{name}.png")
            assert path.stat().st_size > 5_000, name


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
        assert list(index.columns) == ["figure_id", "file", "label", "caption",
                                       "title", "description"]
