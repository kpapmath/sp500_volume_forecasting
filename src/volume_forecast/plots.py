"""Figures for the result tables in ``results/tables``.

Every figure here reads one or two of the CSVs written by the pipeline scripts
and returns a matplotlib ``Figure``; ``scripts/06_plots.py`` is the thin driver
that saves them into ``results/plots``.

The house style is a single light chart surface, hairline axes, thin marks with
a rounded data-end, and colour used only where it carries meaning: one hue for a
single measure, two for two series, blue/red about a baseline for signed
quantities, and a grey for context marks that are not the point of the chart.

A figure carries a title and the chart, and nothing else. The paragraph that
explains what to make of it is handed to `header` as the description, which
records it rather than drawing it: `save` writes it into the PNG's text chunks
and `write_index` copies it into `results/plots/index.csv`, so the prose stays
attached to the figure without competing with it for the reader's attention.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from PIL import Image

from volume_forecast.explain import normalised_values

# --------------------------------------------------------------------------
# palette
# --------------------------------------------------------------------------

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

SERIES_1 = "#2a78d6"  # blue  - slot 1
SERIES_2 = "#eb6834"  # orange - slot 2
BLUE_LIGHT = "#86b6ef"  # blue step 250, for the two-shade dumbbell
POS = "#2a78d6"  # diverging: above the baseline
NEG = "#e34948"  # diverging: below the baseline
CONTEXT = "#898781"  # de-emphasis grey for context marks

# One sequential ramp, light to dark, for the beeswarm's feature values. Colour
# there encodes a magnitude rather than a sign, so it stays inside one hue
# instead of borrowing the blue/red poles.
VALUE_RAMP = LinearSegmentedColormap.from_list(
    "volume_forecast_value", ["#dce9fa", BLUE_LIGHT, SERIES_1, "#164a8a"]
)

FONT_STACK = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]

# One point is treated as one CSS pixel: the figure is laid out in points and
# rendered at a higher dpi, so the mark specs (2px lines, <=24px bars, 4px
# corners) can be used directly as point values.
BAR_CAP_PT = 22.0
CORNER_PT = 4.0
GAP_PT = 2.0
LINE_PT = 2.0

MODEL_ORDER = ["M0_persistence", "M1_smoother", "M2_ols_lags", "M3_arx", "M4_xgboost"]
MODEL_LABELS = {
    "M0_persistence": "M0  persistence",
    "M1_smoother": "M1  smoother blend",
    "M2_ols_lags": "M2  OLS on lags",
    "M3_arx": "M3  AR(3)-X",
    "M4_xgboost": "M4  XGBoost",
}

# Figure captions, in report order. Mirrors results.CAPTIONS for the tables so
# the figures can be pulled into a write-up with their labels already attached.
CAPTIONS: dict[str, tuple[str, str]] = {
    "01_volume_history.png": (
        "fig:volume_history",
        "S&P 500 daily traded volume and its 22-session average, 2000-2018, with "
        "the 2017-2018 test period shaded.",
    ),
    "02_log_volume_acf.png": (
        "fig:log_volume_acf",
        "Autocorrelation of log traded volume at lags 1 to 40.",
    ),
    "03_calendar_effects.png": (
        "fig:calendar_effects",
        "Traded volume on scheduled-event sessions and by weekday, relative to the "
        "trailing 20-session mean.",
    ),
    "04_cv_one_se_rule.png": (
        "fig:cv_one_se_rule",
        "Cross-validated R-squared of every M3 configuration, with the "
        "one-standard-error threshold and the configuration it selects.",
    ),
    "05_cv_vs_test.png": (
        "fig:cv_vs_test",
        "Cross-validated and out-of-sample R-squared for each selected model.",
    ),
    "06_test_accuracy.png": (
        "fig:test_accuracy",
        "Out-of-sample R-squared on 2017-2018, with skill against persistence.",
    ),
    "07_accuracy_by_year.png": (
        "fig:accuracy_by_year",
        "Out-of-sample R-squared split by calendar year of the test period.",
    ),
    "08_forecast_vs_actual.png": (
        "fig:forecast_vs_actual",
        "M4 forecasts against realised volume over the test period, with the "
        "percentage forecast error.",
    ),
    "09_forecast_scatter.png": (
        "fig:forecast_scatter",
        "Forecast against realised volume for persistence and for M4, against the "
        "45-degree line.",
    ),
    "10_m4_feature_importance.png": (
        "fig:m4_feature_importance",
        "M4 XGBoost gain importance for the fifteen strongest features, averaged "
        "over the seed ensemble.",
    ),
    "11_m3_coefficients.png": (
        "fig:m3_coefficients",
        "Fitted M3 AR(3)-X coefficients with HAC 95% intervals.",
    ),
    "12_m4_shap_beeswarm.png": (
        "fig:m4_shap_beeswarm",
        "Per-session TreeSHAP contributions of the strongest M4 features over the "
        "2017-2018 test period, coloured by the feature's own value.",
    ),
    "13_m4_shap_by_group.png": (
        "fig:m4_shap_by_group",
        "Share of M4's total SHAP contribution carried by each of the five "
        "feature groups.",
    ),
    "14_m4_shap_vs_gain.png": (
        "fig:m4_shap_vs_gain",
        "Each feature's share of SHAP contribution against its share of split "
        "gain, for the strongest features.",
    ),
    "15_m4_shap_waterfall.png": (
        "fig:m4_shap_waterfall",
        "SHAP breakdown of the single test-period forecast the features moved "
        "furthest from the base value.",
    ),
    "16_vix_ablation.png": (
        "fig:vix_ablation",
        "M4 out-of-sample R-squared with and without the VIX feature block, one "
        "fit per seed, and the paired per-seed difference.",
    ),
    "17_vix_by_period.png": (
        "fig:vix_by_period",
        "Change in M4 R-squared from adding the VIX block, by cross-validation "
        "year and over the test period.",
    ),
    "18_residual_distribution.png": (
        "fig:residual_distribution",
        "Distribution of each model's standardised test-period residuals against "
        "a standard normal.",
    ),
    "19_residual_qq.png": (
        "fig:residual_qq",
        "Normal quantile-quantile plot of each model's standardised test-period "
        "residuals.",
    ),
    "20_residual_acf.png": (
        "fig:residual_acf",
        "Autocorrelation and partial autocorrelation of each model's test-period "
        "residuals, with the white-noise band.",
    ),
    "21_residual_volatility_clustering.png": (
        "fig:residual_volatility_clustering",
        "Autocorrelation of the squared residuals for every model, and M4's error "
        "magnitude through the test period.",
    ),
    "22_residual_heteroscedasticity.png": (
        "fig:residual_heteroscedasticity",
        "Residual against forecast for each model, with the residual spread "
        "within each forecast quintile.",
    ),
    "23_residual_scoreboard.png": (
        "fig:residual_scoreboard",
        "p-values of every residual diagnostic, for every model, on the log scale.",
    ),
}

FEATURE_LABELS = {
    "log_v": "log volume, today",
    "log_v_mean22": "22-day mean log volume",
    "log_v_mean5": "5-day mean log volume",
    "log_v_mean66": "66-day mean log volume",
    "log_v_ewm5": "EWMA log volume, hl 5",
    "log_v_ewm20": "EWMA log volume, hl 20",
    "log_v_lag1": "log volume, yesterday",
    "log_v_lag2": "log volume, lag 2",
    "log_v_lag3": "log volume, lag 3",
    "log_v_lag4": "log volume, lag 4",
    "log_v_lag5": "log volume, lag 5",
    "log_v_dev22": "deviation from the 22-day mean",
    "log_v_std22": "22-day volume dispersion",
    "next_is_triple_witching": "next session is triple witching",
    "next_is_before_holiday": "next session before a holiday",
    "next_is_opex": "next session is an option expiry",
    "next_is_month_end": "next session is a month end",
    "spike_ratio22": "volume vs its 22-day high",
    "next_is_half_day": "next session is a half day",
    "next_is_holiday_week": "next session in holiday week",
    "next_gap_days": "days to the next session",
    "vix_log": "log VIX",
    "log_v_lag10": "log volume, lag 10",
    "log_v_dev5": "deviation from the 5-day mean",
    "log_v_dev66": "deviation from the 66-day mean",
    "dlog_v1": "1-day change in log volume",
    "dlog_v5": "5-day change in log volume",
    "gap": "overnight gap",
    "ret": "return, today",
    "abs_ret": "absolute return",
    "ret_sq": "squared return",
    "ret_sign": "sign of the return",
    "close_loc": "close within the day's range",
    "park_range": "high-low range",
    "park5": "5-day Parkinson volatility",
    "park22": "22-day Parkinson volatility",
    "rv5": "5-day realised volatility",
    "rv22": "22-day realised volatility",
    "drawdown22": "drawdown from the 22-day high",
    "absret_x_dev22": "absolute return x volume deviation",
    "next_is_fomc": "next session is an FOMC day",
    "today_is_fomc": "today is an FOMC day",
    "today_is_half_day": "today is a half day",
    "today_is_triple_witching": "today is triple witching",
    "next_is_after_holiday": "next session after a holiday",
    "next_is_long_weekend": "next session after a long weekend",
    "next_is_quarter_end": "next session is a quarter end",
    "next_is_year_end": "next session is a year end",
    "next_is_month_start": "next session is a month start",
    "next_is_msci_review": "next session is an MSCI review",
    "next_is_russell_recon": "next session is a Russell reconstitution",
    "next_is_earnings_season": "next session in earnings season",
    "next_days_to_month_end": "sessions to the month end",
    "vix_dlog1": "1-day change in log VIX",
    "vix_dlog5": "5-day change in log VIX",
    "vix_dev22": "log VIX vs its 22-day mean",
    "vix_dev66": "log VIX vs its 66-day mean",
    "vix_range": "VIX high-low range",
    "vix_gap": "VIX overnight gap",
    "vix_pct252": "VIX percentile, 252 days",
    "vix_minus_rv22": "VIX minus realised volatility",
}

# The one-hot weekday and month blocks are spelled out rather than listed by
# hand: they are 17 columns of the same two shapes, and the day and month
# numbers are the ones `build_features` one-hot encodes.
FEATURE_LABELS.update({
    f"next_dow_{day}": f"next session is {name}"
    for day, name in enumerate(
        ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
    )
})
FEATURE_LABELS.update({
    f"next_month_{month}": f"next session in {name}"
    for month, name in enumerate(
        ("January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"), start=1,
    )
})

GROUP_LABELS = {
    "volume": "volume history",
    "price": "price and returns",
    "implied_vol": "implied volatility",
    "seasonality": "seasonality",
    "events": "calendar events",
}

EVENT_LABELS = {
    "half_day": "half day",
    "triple_witching": "triple witching",
    "opex": "option expiry",
    "fomc": "FOMC announcement",
    "after_holiday": "after a holiday",
    "before_holiday": "before a holiday",
    "month_end": "month end",
    "quarter_end": "quarter end",
    "msci_review": "MSCI review",
    "holiday_week": "holiday week",
}

TERM_LABELS = {
    "const": "intercept",
    "log_v": "log volume, today",
    "log_v_lag1": "log volume, lag 1",
    "log_v_lag2": "log volume, lag 2",
    "next_is_half_day": "half day",
    # today_is_half_day = 1 means the session being forecast follows a half day,
    # which is where the rebound shows up.
    "today_is_half_day": "day after a half day",
    "next_is_triple_witching": "triple witching",
    "next_is_opex": "option expiry",
    "next_is_after_holiday": "after a holiday",
    "next_is_month_end": "month end",
    "next_is_quarter_end": "quarter end",
    "next_is_russell_recon": "Russell reconstitution",
    "next_is_fomc": "FOMC announcement",
    "next_is_msci_review": "MSCI review",
    "next_is_holiday_week": "holiday week",
    "next_is_before_holiday": "before a holiday",
    "next_dow_1": "Tuesday",
    "next_dow_2": "Wednesday",
    "next_dow_3": "Thursday",
    "next_dow_4": "Friday",
}


# --------------------------------------------------------------------------
# figure metadata
# --------------------------------------------------------------------------

# The prose that explains a figure is not drawn on it. It is recorded here and
# travels with the PNG, in its text chunks, so a viewer or a write-up can pick
# the context back up; `write_index` reads it off disk into the caption index.
META_ATTR = "_volume_forecast_meta"
META_KEYS = {"title": "Title", "description": "Description",
             "label": "Label", "caption": "Caption"}


def set_metadata(fig: Figure, **fields: str | None) -> dict[str, str]:
    """Record context on a figure instead of drawing it. Empties are ignored."""
    meta = getattr(fig, META_ATTR, None)
    if meta is None:
        meta = {}
        setattr(fig, META_ATTR, meta)
    meta.update({key: value for key, value in fields.items() if value})
    return meta


def figure_metadata(fig: Figure) -> dict[str, str]:
    """Whatever ``set_metadata`` has recorded on this figure."""
    return dict(getattr(fig, META_ATTR, None) or {})


def png_metadata(fig: Figure, filename: str = "") -> dict[str, str]:
    """Figure context as PNG text chunks, with the caption index folded in."""
    meta = figure_metadata(fig)
    label, caption = CAPTIONS.get(filename, ("", ""))
    meta.setdefault("label", label)
    meta.setdefault("caption", caption)
    return {META_KEYS[key]: value for key, value in meta.items()
            if key in META_KEYS and value}


def read_metadata(path: Path) -> dict[str, str]:
    """The text chunks ``save`` wrote, by chunk name. Empty if there are none.

    Pillow comes in with matplotlib and is the short way to the tEXt chunks; a
    file that is missing or is not a readable PNG reads as no metadata rather
    than raising, because the index is built from whatever is on disk.
    """
    try:
        with Image.open(path) as image:
            return dict(getattr(image, "text", {}) or {})
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------
# style and drawing helpers
# --------------------------------------------------------------------------


def apply_style() -> None:
    """Install the house rcParams. Idempotent."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "font.size": 9.0,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "axes.labelcolor": INK_SECONDARY,
        "axes.labelsize": 9.5,
        "axes.titlesize": 12.5,
        "axes.titlecolor": INK,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "legend.fontsize": 9.0,
        "legend.labelcolor": INK_SECONDARY,
        "legend.handlelength": 1.6,
        "legend.borderpad": 0.0,
        "legend.columnspacing": 1.4,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.dpi": 100,
        "savefig.dpi": 200,
    })


def header(fig: Figure, title: str, description: str | None = None, *,
           gap_pt: float = 12.0) -> float:
    """Pin a title to the top-left of the figure and record its description.

    The description is the prose that explains what the chart shows. It is not
    drawn: `set_metadata` keeps it on the figure, `save` writes it into the
    PNG, and it reaches the reader through `index.csv` and the file's own text
    chunks. Keeping it off the canvas leaves the chart to carry the point.

    Returns the ``top`` fraction to hand to ``subplots_adjust`` so the axes
    start below the title, whatever the figure's height.
    """
    height_pt = fig.get_figheight() * 72.0
    width_pt = fig.get_figwidth() * 72.0
    x = 6.0 / width_pt

    fig.text(x, 1.0 - 4.0 / height_pt, title, ha="left", va="top",
             fontsize=12.5, fontweight="semibold", color=INK)
    set_metadata(fig, title=title, description=description)
    return 1.0 - (20.0 + gap_pt) / height_pt


def panel_heading(ax, text: str) -> None:
    """Label one panel of a small-multiple, just above its axes."""
    ax.text(0.0, 1.02, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, color=INK, fontweight="semibold")


def grid_on(ax, axis: str = "y") -> None:
    """Gridlines on the measure axis only, drawn behind the data."""
    ax.grid(True, axis=axis, color=GRID, linewidth=1.0, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def hide_spines(ax, keep: Sequence[str] = ("left", "bottom")) -> None:
    """Keep only the named spines, hairline and in the axis colour."""
    for name, spine in ax.spines.items():
        spine.set_visible(name in keep)
        if name in keep:
            spine.set_color(AXIS)
            spine.set_linewidth(1.0)


def band_fraction(ax, n_bands: int, target_pt: float = BAR_CAP_PT,
                  vertical: bool = False) -> float:
    """Bar thickness as a fraction of its band, capped at ``target_pt`` points."""
    fig = ax.figure
    position = ax.get_position()
    extent_pt = (
        position.width * fig.get_figwidth() if vertical
        else position.height * fig.get_figheight()
    ) * 72.0
    band = extent_pt / max(n_bands, 1)
    return float(min(0.62, target_pt / band)) if band > 0 else 0.55


def _data_per_point(ax) -> tuple[float, float]:
    """How many data units one typographic point spans on each axis."""
    inverse = ax.transData.inverted()
    scale = ax.figure.dpi / 72.0
    x0, y0 = inverse.transform((0.0, 0.0))
    x1, y1 = inverse.transform((scale, scale))
    return abs(x1 - x0), abs(y1 - y0)


def rounded_bars(
    ax, positions: Sequence[float], values: Sequence[float], *,
    base: float = 0.0, thickness: float, color: Any = SERIES_1,
    vertical: bool = False, radius_pt: float = CORNER_PT, zorder: float = 3,
) -> None:
    """Bars with a rounded data-end and a square baseline end.

    Call this after the axis limits are final: the corner radius is converted
    from points into data units through the current transform.
    """
    per_x, per_y = _data_per_point(ax)
    colors = [color] * len(values) if isinstance(color, str) else list(color)
    for centre, value, fill in zip(positions, values, colors, strict=True):
        low, high = centre - thickness / 2.0, centre + thickness / 2.0
        span = value - base
        if span == 0:
            continue
        # The corner radius is 4pt on both axes, so it converts separately.
        along_per_pt, across_per_pt = (per_y, per_x) if vertical else (per_x, per_y)
        radius_along = min(radius_pt * along_per_pt, abs(span))
        radius_across = min(radius_pt * across_per_pt, thickness / 2.0)
        path = _bar_path(
            low, high, base, value, radius_along, radius_across, flip=vertical
        )
        ax.add_patch(PathPatch(path, facecolor=fill, edgecolor="none", zorder=zorder))


def _bar_path(
    low: float, high: float, base: float, tip: float,
    radius_along: float, radius_across: float, *, flip: bool,
) -> MplPath:
    """Path for one bar; ``flip`` swaps the along/across axes for columns."""
    sign = 1.0 if tip >= base else -1.0
    near = tip - sign * radius_along
    inner_low = low + radius_across
    inner_high = high - radius_across

    points = [
        (base, low), (near, low), (tip, low), (tip, inner_low),
        (tip, inner_high), (tip, high), (near, high), (base, high), (base, low),
    ]
    codes = [
        MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
        MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    if flip:
        points = [(y, x) for x, y in points]
    return MplPath(points, codes)


def billions(value: float, _pos: int | None = None) -> str:
    """Tick formatter for share counts. The unused second argument is the
    position matplotlib passes to a `FuncFormatter`."""
    return f"{value / 1e9:,.0f}"


def save(fig: Figure, path: Path) -> Path:
    """Write a figure at 200 dpi, with its metadata, and close it.

    The title and description recorded by `header` go into the PNG's text
    chunks alongside the figure's label and caption, so the file explains
    itself wherever it ends up.

    Closing matters: a stage renders a dozen figures in one process, and
    matplotlib keeps every unclosed one alive.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # facecolor is passed explicitly because `bbox_inches="tight"` re-renders
    # the canvas and would otherwise fall back to a white background.
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.3,
                metadata=png_metadata(fig, path.name))
    plt.close(fig)
    return path


def write_index(directory: Path, filenames: Sequence[str] | None = None) -> Path:
    """A caption index for the figures, mirroring the one the tables carry.

    Each row carries the figure's label and caption from `CAPTIONS` and the
    title and description read back out of the PNG, which is where the prose
    that explains the chart lives once it is no longer drawn on it.

    With no explicit list it indexes whatever PNGs are on disk, so a script that
    renders only part of the set does not drop the rest from the index.
    """
    if filenames is None:
        filenames = sorted(p.name for p in directory.glob("*.png"))
    order = list(CAPTIONS)
    rows = []
    for name in sorted(
        filenames, key=lambda n: (order.index(n) if n in order else len(order), n)
    ):
        # Title and description come off the PNG rather than from this module,
        # so a figure whose prose is computed from the data is indexed with the
        # sentence it was actually saved with.
        meta = read_metadata(directory / name)
        rows.append({
            "figure_id": Path(name).stem,
            "file": name,
            "label": CAPTIONS.get(name, (f"fig:{Path(name).stem}", ""))[0],
            "caption": CAPTIONS.get(name, ("", ""))[1],
            "title": meta.get("Title", ""),
            "description": meta.get("Description", ""),
        })
    path = directory / "index.csv"
    # Explicit columns so an empty directory still writes a parseable header.
    frame = pd.DataFrame(rows, columns=["figure_id", "file", "label", "caption",
                                        "title", "description"])
    frame.to_csv(path, index=False)
    return path


def model_label(name: str) -> str:
    """Display name for a model id, falling back to the id itself."""
    return MODEL_LABELS.get(name, name)


def _ordered(frame: pd.DataFrame, column: str = "model") -> pd.DataFrame:
    """Sort rows into ladder order, M0 first — never alphabetical or by score.

    Every figure uses the same running order, so a reader comparing two charts
    finds the models in the same places.
    """
    rank = {name: i for i, name in enumerate(MODEL_ORDER)}
    out = frame.copy()
    # An unrecognised model sorts to the end rather than raising.
    out["_rank"] = out[column].map(lambda m: rank.get(m, len(rank)))
    return out.sort_values("_rank").drop(columns="_rank").reset_index(drop=True)


def grouped_geometry(
    ax, n_bands: int, n_series: int, *, vertical: bool = False,
    target_pt: float = BAR_CAP_PT,
) -> tuple[float, list[float]]:
    """Bar thickness and per-series offsets, with a 2pt surface gap between bars."""
    fig = ax.figure
    position = ax.get_position()
    extent_pt = (
        position.width * fig.get_figwidth() if vertical
        else position.height * fig.get_figheight()
    ) * 72.0
    band_pt = extent_pt / max(n_bands, 1)
    usable = band_pt * 0.82 - GAP_PT * (n_series - 1)
    bar_pt = max(min(target_pt, usable / n_series), 1.0)
    thickness = bar_pt / band_pt
    step = (bar_pt + GAP_PT) / band_pt
    offsets = [(i - (n_series - 1) / 2.0) * step for i in range(n_series)]
    return thickness, offsets


FINAL_STAGES = ("single", "hyperparameters", "ray")


def final_cv_rows(cv_selected: pd.DataFrame) -> pd.DataFrame:
    """One row per model: the stage whose configuration was carried forward.

    M4 is searched in two passes (``switches`` then ``hyperparameters``); only
    the second one describes the model that was actually fitted.
    """
    kept = cv_selected[cv_selected["stage"].isin(FINAL_STAGES)]
    return _ordered(kept.groupby("model", as_index=False).last())


# --------------------------------------------------------------------------
# 01 - what the series looks like
# --------------------------------------------------------------------------


def volume_history(prices: pd.DataFrame, *, test_start: str = "2017-01-01") -> Figure:
    """Figure 01: the raw series, its 22-session average, and the test period."""
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    top = header(
        fig, "S&P 500 traded volume, 2000-2018",
        "Volume moves in slow regimes - it rose more than fivefold into the 2008-09 "
        "crisis, then drifted back - so the level itself is easy to follow. What has "
        "to be forecast is the deviation around it.",
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=top, bottom=0.11)

    volume = prices["Volume"].astype(float)
    smooth = volume.rolling(22).mean()
    split = pd.Timestamp(test_start)

    ax.set_xlim(prices.index[0], prices.index[-1])
    ax.set_ylim(0, float(volume.max()) * 1.05)
    grid_on(ax, "y")
    hide_spines(ax)

    ax.axvspan(split, prices.index[-1], color=SERIES_1, alpha=0.07, lw=0, zorder=1)
    ax.axvline(split, color=AXIS, lw=1.0, zorder=2)
    ax.plot(volume.index, volume, color=CONTEXT, lw=0.6, alpha=0.5, zorder=3,
            label="daily volume")
    ax.plot(smooth.index, smooth, color=SERIES_1, lw=LINE_PT, zorder=4,
            label="22-session average")

    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(billions))
    ax.set_ylabel("shares traded (billions)")
    ax.annotate(
        "test period\n2017-2018", xy=(split, float(volume.max()) * 0.62),
        xytext=(7, 0), textcoords="offset points", ha="left", va="center",
        fontsize=9, color=INK_SECONDARY,
    )
    ax.legend(loc="upper left")
    return fig


def log_volume_acf(acf: pd.DataFrame) -> Figure:
    """Figure 02: autocorrelation of log volume out to lag 40."""
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    top = header(
        fig, "Log volume is strongly and persistently autocorrelated",
        "Still 0.86 forty sessions out. The level carries most of the signal, which "
        "is why every model in the ladder is built on lags and moving averages.",
    )
    fig.subplots_adjust(left=0.085, right=0.99, top=top, bottom=0.155)

    lags = acf["lag"].to_numpy(dtype=float)
    values = acf["autocorrelation"].to_numpy(dtype=float)

    ax.set_xlim(0.2, lags.max() + 0.8)
    ax.set_ylim(0, 1.12)  # headroom for the two direct labels
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    grid_on(ax, "y")
    hide_spines(ax)

    thickness = band_fraction(ax, len(lags), target_pt=9.0, vertical=True)
    rounded_bars(ax, lags, values, base=0.0, thickness=thickness,
                 color=SERIES_1, vertical=True)

    for lag in (1, 40):
        value = float(acf.loc[acf["lag"] == lag, "autocorrelation"].iloc[0])
        ax.annotate(f"{value:.2f}", xy=(lag, value), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=INK_SECONDARY)

    ax.set_xlabel("lag (trading sessions)")
    ax.set_ylabel("autocorrelation")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
    return fig


def calendar_effects(events: pd.DataFrame, weekday: pd.DataFrame) -> Figure:
    """Figure 03: event and weekday volume, relative to the trailing mean.

    Two panels on one shared scale so the size of the two effects can be
    compared directly — which is the point being made.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), width_ratios=(1.4, 1.0))
    top = header(
        fig, "Calendar effects are large enough to be worth modelling",
        "Half days trade at half the usual volume and triple witching at a third "
        "above it; weekday effects are real but an order of magnitude smaller. "
        "Session counts in brackets.", gap_pt=26.0,
    )
    fig.subplots_adjust(left=0.19, right=0.985, top=top, bottom=0.115, wspace=0.40)

    panels = (
        (axes[0], events[events["event"] != "all days"], "event", "Scheduled events",
         EVENT_LABELS),
        (axes[1], weekday, "weekday", "Weekday", {}),
    )
    # Both panels share one bar thickness, set by whichever has more rows, so the
    # two small multiples read as one figure.
    bar_pt = min(
        BAR_CAP_PT,
        min(
            ax.get_position().height * fig.get_figheight() * 72.0 / len(frame) * 0.62
            for ax, frame, *_ in panels
        ),
    )
    for ax, frame, key, heading, names in panels:
        rows = len(frame)
        frame = frame.sort_values("relative_volume").reset_index(drop=True)
        labels = [
            f"{names.get(str(name), str(name).replace('_', ' '))}  ({int(n):,})"
            for name, n in zip(frame[key], frame["n_days"], strict=True)
        ]
        values = frame["relative_volume"].to_numpy(dtype=float)
        positions = np.arange(len(values), dtype=float)
        spread = max(abs(values - 1.0).max(), 0.05)

        ax.set_ylim(-0.7, len(values) - 0.3)
        ax.set_xlim(1.0 - spread * 1.5, 1.0 + spread * 1.5)
        grid_on(ax, "x")
        hide_spines(ax, keep=("bottom",))
        ax.set_yticks(positions, labels)
        ax.tick_params(axis="y", length=0)

        band_pt = ax.get_position().height * fig.get_figheight() * 72.0 / rows
        thickness = bar_pt / band_pt
        colors = [POS if value >= 1.0 else NEG for value in values]
        rounded_bars(ax, positions, values, base=1.0, thickness=thickness, color=colors)
        ax.axvline(1.0, color=AXIS, lw=1.0, zorder=2)

        for position, value in zip(positions, values, strict=True):
            ax.annotate(
                f"{value:.2f}", xy=(value, position),
                xytext=(7 if value >= 1.0 else -7, 0), textcoords="offset points",
                va="center", ha="left" if value >= 1.0 else "right",
                fontsize=9, color=INK_SECONDARY,
            )
        ax.set_xlabel("volume / trailing 20-session mean")
        panel_heading(ax, heading)
    return fig


# --------------------------------------------------------------------------
# 02 - how the configuration was chosen
# --------------------------------------------------------------------------


def one_se_rule(config_scores: pd.DataFrame, *, model: str = "M3_arx") -> Figure:
    """The one-standard-error rule, on the model where it reads most clearly."""
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    top = header(
        fig, "Configurations are chosen by the one-standard-error rule",
        "The rule keeps the simplest configuration whose fold mean clears the best "
        "mean minus its own standard error. Here that is an AR(3), not the AR(8) "
        "with the highest mean; the same rule cuts M2 from ten lags to three.",
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=top, bottom=0.125)

    frame = config_scores[config_scores["model"] == model].sort_values("p")
    best = frame.loc[frame["mean_r2"].idxmax()]
    threshold = float(best["mean_r2"] - best["se_r2"])

    ax.set_xlim(0.4, float(frame["p"].max()) + 0.6)
    ax.set_ylim(0.0, float(frame["mean_r2"].max() + frame["se_r2"].max()) * 1.12)
    grid_on(ax, "y")
    hide_spines(ax)

    labels = {True: "with calendar regressors", False: "lags only"}
    for index, key in enumerate((True, False)):
        part = frame[frame["use_exog"] == key]
        color = (SERIES_1, SERIES_2)[index]
        xs = part["p"].to_numpy(dtype=float)
        means = part["mean_r2"].to_numpy(dtype=float)
        errors = part["se_r2"].to_numpy(dtype=float)
        ax.fill_between(xs, means - errors, means + errors, color=color, alpha=0.13,
                        lw=0, zorder=2)
        ax.plot(xs, means, color=color, lw=LINE_PT, zorder=4, label=labels[key])
        ax.plot(xs, means, "o", color=color, markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=2.0, zorder=5, linestyle="none")

    ax.axhline(threshold, color=MUTED, lw=1.0, zorder=3)
    ax.annotate(
        "best fold mean, minus its standard error", xy=(0.5, threshold),
        xytext=(4, -6), textcoords="offset points", ha="left", va="top",
        fontsize=9, color=MUTED,
    )

    chosen = frame[frame["selected"]]
    if not chosen.empty:
        row = chosen.iloc[0]
        ax.plot([float(row["p"])], [float(row["mean_r2"])], "o", color=SERIES_1,
                markersize=12, markeredgecolor=SURFACE, markeredgewidth=2.5, zorder=6)
        ax.annotate(
            f"selected: p = {int(row['p'])}",
            xy=(float(row["p"]), float(row["mean_r2"])), xytext=(0, 14),
            textcoords="offset points", ha="center", va="bottom", fontsize=9,
            color=INK, fontweight="semibold",
        )

    ax.set_xlabel("autoregressive order p")
    ax.set_ylabel("cross-validated R-squared")
    ax.set_xticks(sorted({int(v) for v in frame["p"]}))
    ax.legend(loc="lower right")
    return fig


def cv_vs_test(cv_selected: pd.DataFrame, test_metrics: pd.DataFrame) -> Figure:
    """Did the cross-validated score survive contact with the held-out years?"""
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    top = header(
        fig, "Cross-validation ranked the models correctly",
        "The ordering on 2017-2018 is identical to the ordering on the 2011-2016 "
        "folds, and the two strongest models did better out of sample than in "
        "cross-validation. Whiskers are +/-1 standard error of the fold mean.",
    )
    fig.subplots_adjust(left=0.23, right=0.97, top=top, bottom=0.145)

    cv = final_cv_rows(cv_selected).set_index("model")
    test = test_metrics.set_index("model")
    models = [m for m in MODEL_ORDER if m in cv.index and m in test.index]
    positions = np.arange(len(models), dtype=float)

    cv_values = np.array([float(cv.loc[m, "mean_r2"]) for m in models])
    cv_errors = np.array([float(cv.loc[m, "se_r2"]) for m in models])
    test_values = np.array([float(test.loc[m, "r2"]) for m in models])

    high = max(cv_values.max(), test_values.max())
    ax.set_xlim(-0.02, high + 0.17)
    ax.set_ylim(-0.6, len(models) - 0.4)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))

    for position, start, end in zip(positions, cv_values, test_values, strict=True):
        ax.plot([start, end], [position, position], color=AXIS, lw=1.5, zorder=2)
    ax.errorbar(cv_values, positions, xerr=cv_errors, fmt="none", ecolor=AXIS,
                elinewidth=1.0, capsize=0, zorder=3)
    ax.plot(cv_values, positions, "o", color=BLUE_LIGHT, markersize=9,
            markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=4, linestyle="none",
            label="cross-validation, 2011-2016")
    ax.plot(test_values, positions, "o", color=SERIES_1, markersize=9,
            markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=5, linestyle="none",
            label="test, 2017-2018")

    # Clear of the whisker as well as the dots, so no label is struck through.
    for position, right_edge, test_value in zip(
        positions, np.maximum(cv_values + cv_errors, test_values), test_values,
        strict=True,
    ):
        ax.annotate(
            f"{test_value:.2f}", xy=(right_edge, position), xytext=(9, 0),
            textcoords="offset points", va="center", ha="left",
            fontsize=9, color=INK_SECONDARY,
        )

    if "M0_persistence" in test.index:
        baseline = float(test.loc["M0_persistence", "r2"])
        ax.axvline(baseline, color=MUTED, lw=1.0, zorder=1)
        ax.annotate(
            "persistence on test", xy=(baseline, -0.5), xytext=(6, 0),
            textcoords="offset points", ha="left", va="bottom", fontsize=9, color=MUTED,
        )

    ax.set_yticks(positions, [model_label(m) for m in models])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("R-squared, raw volume scale")
    ax.legend(loc="lower right")
    return fig


# --------------------------------------------------------------------------
# 03 - how well the models did out of sample
# --------------------------------------------------------------------------


def test_accuracy(test_metrics: pd.DataFrame) -> Figure:
    """Figure 06: out-of-sample R-squared per model, with skill in brackets."""
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    # Read off the table rather than written into the sentence: this prose ends
    # up in the PNG and in index.csv, and M4's score moves with the selected
    # configuration, so an asserted number would ship stale.
    scores = test_metrics.set_index("model")["r2"]
    top = header(
        fig, "Out-of-sample accuracy on 2017-2018",
        "Brackets give the reduction in mean squared error against the persistence "
        f"baseline. Boosting explains {scores.get('M4_xgboost', float('nan')):.0%} "
        "of next-day variance where repeating yesterday explains "
        f"{scores.get('M0_persistence', float('nan')):.0%}.",
    )
    fig.subplots_adjust(left=0.235, right=0.97, top=top, bottom=0.155)

    frame = test_metrics.sort_values("r2").reset_index(drop=True)
    values = frame["r2"].to_numpy(dtype=float)
    positions = np.arange(len(values), dtype=float)

    ax.set_xlim(0, values.max() * 1.16)
    ax.set_ylim(-0.6, len(values) - 0.4)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))

    thickness = band_fraction(ax, len(values))
    rounded_bars(ax, positions, values, base=0.0, thickness=thickness, color=SERIES_1)

    for position, value, skill in zip(
        positions, values, frame["skill_vs_persistence"], strict=True
    ):
        note = f"{value:.2f}" if position == 0 else f"{value:.2f}   ({skill:+.0%})"
        ax.annotate(note, xy=(value, position), xytext=(8, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=9, color=INK_SECONDARY)

    ax.set_yticks(positions, [model_label(m) for m in frame["model"]])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("R-squared on 2017-2018, raw volume scale")
    return fig


def accuracy_by_year(by_year: pd.DataFrame) -> Figure:
    """Figure 07: the same R-squared, split into 2017 and 2018."""
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    top = header(
        fig, "Both test years tell the same story",
        "2017 was the harder year for every model, and persistence is outright "
        "negative there, but the ladder is unchanged: boosting first and AR(3)-X "
        "second in both years, with M1 and M2 swapping third place.",
    )
    fig.subplots_adjust(left=0.235, right=0.97, top=top, bottom=0.135)

    periods = sorted(by_year["period"].unique())
    wide = by_year.pivot(index="model", columns="period", values="r2")
    models = [m for m in MODEL_ORDER if m in wide.index]
    positions = np.arange(len(models), dtype=float)

    low = min(0.0, float(wide.to_numpy().min()))
    high = float(wide.to_numpy().max())
    ax.set_xlim(low - 0.05, high + 0.09)
    ax.set_ylim(-0.6, len(models) - 0.4)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))

    thickness, offsets = grouped_geometry(ax, len(models), len(periods))
    colors = [SERIES_1, SERIES_2]
    for index, period in enumerate(periods):
        values = [float(wide.loc[m, period]) for m in models]
        rounded_bars(ax, positions + offsets[index], values, base=0.0,
                     thickness=thickness, color=colors[index % len(colors)])
        ax.plot([], [], "s", color=colors[index % len(colors)], markersize=8,
                linestyle="none", label=str(period))

    ax.axvline(0.0, color=AXIS, lw=1.0, zorder=4)
    ax.set_yticks(positions, [model_label(m) for m in models])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("R-squared, raw volume scale")
    ax.legend(loc="lower right")
    return fig


def forecast_vs_actual(predictions: pd.DataFrame, *, model: str = "M4_xgboost") -> Figure:
    """Figure 08: forecast and realised volume over the test period, plus the error.

    The percentage error goes in its own panel below rather than on a second
    axis: the two quantities share a time axis but nothing else.
    """
    fig, axes = plt.subplots(
        2, 1, figsize=(9.6, 5.0), height_ratios=(2.1, 1.0), sharex=True,
    )
    error = (predictions[model] - predictions["actual"]) / predictions["actual"]
    within = float((error.abs() <= 0.10).mean())
    median = float(error.abs().median())
    top = header(
        fig, "Forecast against realised volume, 2017-2018",
        f"{within:.0%} of sessions land within +/-10% and the median miss is "
        f"{median:.1%}. The largest errors are all single-session surges, which "
        "the model under-shoots rather than misses entirely.",
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=top, bottom=0.085, hspace=0.16)

    dates = pd.DatetimeIndex(predictions["target_date"])
    actual = predictions["actual"].to_numpy(dtype=float)
    forecast = predictions[model].to_numpy(dtype=float)

    upper = axes[0]
    upper.set_ylim(0, actual.max() * 1.10)
    grid_on(upper, "y")
    hide_spines(upper)
    upper.plot(dates, actual, color=CONTEXT, lw=1.0, zorder=2, label="realised volume")
    upper.plot(dates, forecast, color=SERIES_1, lw=1.4, zorder=3,
               label=f"{model_label(model)} forecast")
    upper.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(billions))
    upper.set_ylabel("shares traded (billions)")
    upper.legend(loc="upper left", ncols=2)

    lower = axes[1]
    error = (forecast - actual) / actual * 100.0
    limit = float(np.abs(error).max()) * 1.12
    lower.set_ylim(-limit, limit)
    grid_on(lower, "y")
    hide_spines(lower)
    lower.axhspan(-10.0, 10.0, color=GRID, zorder=1)
    lower.axhline(0.0, color=AXIS, lw=1.0, zorder=2)
    lower.plot(dates, error, color=SERIES_1, lw=1.0, zorder=3)
    lower.set_ylabel("forecast error (%)")
    lower.annotate("within +/-10%", xy=(dates[-1], 10.0), xytext=(-4, 4),
                   textcoords="offset points", ha="right", va="bottom",
                   fontsize=9, color=MUTED)

    for ax in axes:
        ax.set_xlim(dates[0], dates[-1])
    return fig


def forecast_scatter(
    predictions: pd.DataFrame, *,
    models: Sequence[str] = ("M0_persistence", "M4_xgboost"),
    test_metrics: pd.DataFrame | None = None,
) -> Figure:
    """Figure 09: forecast against realised volume, against the 45-degree line.

    `sharex`/`sharey` are what make the panels comparable — on independent axes
    the two clouds would look alike.
    """
    fig, axes = plt.subplots(1, len(models), figsize=(7.6, 4.4), sharex=True, sharey=True)
    top = header(
        fig, "Where the two forecasts sit against the 45-degree line",
        "Persistence scatters symmetrically about the line because it only repeats "
        "yesterday. The boosted model pulls the cloud onto the line, at the cost of "
        "shrinking the busiest sessions back towards the middle.", gap_pt=26.0,
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=top, bottom=0.125, wspace=0.08)

    actual = predictions["actual"].to_numpy(dtype=float) / 1e9
    scores = None if test_metrics is None else test_metrics.set_index("model")["r2"]
    limit = max(
        actual.max(),
        max(predictions[m].to_numpy(dtype=float).max() / 1e9 for m in models),
    ) * 1.06

    panels = np.atleast_1d(axes)
    for ax, name in zip(panels, models, strict=True):
        forecast = predictions[name].to_numpy(dtype=float) / 1e9
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        grid_on(ax, "both")
        hide_spines(ax)
        ax.plot([0, limit], [0, limit], color=AXIS, lw=1.0, zorder=2)
        ax.scatter(actual, forecast, s=14, color=SERIES_1, alpha=0.4,
                   linewidths=0, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlabel("realised volume (billions)")
        heading = model_label(name)
        if scores is not None and name in scores.index:
            heading = f"{heading}    R-squared {scores[name]:.2f}"
        panel_heading(ax, heading)
    panels[0].set_ylabel("forecast (billions)")
    return fig


# --------------------------------------------------------------------------
# 04 - what the models learned
# --------------------------------------------------------------------------


def feature_importance(importance: pd.DataFrame, *, top_n: int = 15) -> Figure:
    """Figure 10: the strongest M4 features by share of total gain."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    covered = importance["share"].head(top_n).sum()
    # The run of volume levels at the head of the ranking, measured rather than
    # asserted: how many there are and what they carry both move with the
    # selected configuration.
    ranked = importance["feature"].tolist()
    n_levels = next(
        (i for i, name in enumerate(ranked) if not name.startswith("log_v")),
        len(ranked),
    )
    levels = importance["share"].head(n_levels).sum()
    # "Smoothed" means an average, not merely a lag: `log_v` and `log_v_lag1`
    # are both raw levels of a single session.
    smoothed = sum(1 for name in ranked[:n_levels]
                   if "mean" in name or "ewm" in name)
    top = header(
        fig, f"What the boosted model leans on: top {top_n} features",
        f"These carry {covered:.0%} of total gain, and the {n_levels} volume levels "
        f"at the head of the ranking - {smoothed} of them smoothed - take "
        f"{levels:.0%} on their own. The calendar flags and VIX refine the "
        "forecast rather than drive it.",
    )
    fig.subplots_adjust(left=0.315, right=0.97, top=top, bottom=0.105)

    frame = importance.head(top_n).iloc[::-1].reset_index(drop=True)
    values = frame["share"].to_numpy(dtype=float) * 100.0
    positions = np.arange(len(values), dtype=float)

    ax.set_xlim(0, values.max() * 1.14)
    ax.set_ylim(-0.6, len(values) - 0.4)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))

    thickness = band_fraction(ax, len(values))
    rounded_bars(ax, positions, values, base=0.0, thickness=thickness, color=SERIES_1)

    for position, value in zip(positions, values, strict=True):
        ax.annotate(f"{value:.1f}%", xy=(value, position), xytext=(7, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=9, color=INK_SECONDARY)

    ax.set_yticks(positions, [
        FEATURE_LABELS.get(name, str(name).replace("_", " ")) for name in frame["feature"]
    ])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of total gain (%)")
    return fig


def m3_coefficients(coefficients: pd.DataFrame, *, drop_intercept: bool = True) -> Figure:
    """Figure 11: M3 coefficients with HAC 95% intervals.

    The intercept is dropped by default: it is an order of magnitude larger
    than every other term and would flatten the scale they are read on.
    """
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    top = header(
        fig, "The AR(3)-X model puts numbers on the calendar",
        "A half day takes 0.69 off log volume, almost exactly a halving, while "
        "triple witching adds 24% and the Russell reconstitution 30%. Bars are HAC "
        "95% intervals; the intercept is omitted.",
    )
    fig.subplots_adjust(left=0.285, right=0.97, top=top, bottom=0.095)

    frame = coefficients.copy()
    if drop_intercept:
        frame = frame[frame["term"] != "const"]
    frame = frame.sort_values("coefficient").reset_index(drop=True)

    values = frame["coefficient"].to_numpy(dtype=float)
    # Normal rather than t critical value: with ~4,000 rows the two agree to
    # three decimals, and the HAC standard errors are the real approximation.
    errors = frame["std_error"].to_numpy(dtype=float) * 1.96
    significant = frame["p_value"].to_numpy(dtype=float) < 0.05
    positions = np.arange(len(values), dtype=float)

    span = float(np.abs(values).max() + errors.max())
    ax.set_xlim(-span * 1.1, span * 1.1)
    ax.set_ylim(-0.7, len(values) - 0.3)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))
    ax.axvline(0.0, color=AXIS, lw=1.0, zorder=2)

    ax.errorbar(values, positions, xerr=errors, fmt="none", ecolor=AXIS,
                elinewidth=1.0, capsize=0, zorder=3)
    for mask, color, label in (
        (significant, SERIES_1, "significant at 5%"),
        (~significant, CONTEXT, "not significant"),
    ):
        if mask.any():
            ax.plot(values[mask], positions[mask], "o", color=color, markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=4,
                    linestyle="none", label=label)

    ax.set_yticks(positions, [
        TERM_LABELS.get(name, str(name).replace("_", " ")) for name in frame["term"]
    ])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("coefficient on next-session log volume (HAC 95% interval)")
    ax.legend(loc="lower right")
    return fig


# --------------------------------------------------------------------------
# 05 - how the boosted model reaches one forecast
# --------------------------------------------------------------------------

# Contributions are in the margin's units. For the shipped configuration that
# is log volume, so this turns a contribution into the percentage move it is.
def _as_percent(contribution: float) -> float:
    """A log-point contribution read as a percentage change in volume."""
    return (float(np.exp(contribution)) - 1.0) * 100.0


def feature_label(name: str) -> str:
    """Display name for a predictor, falling back to a de-underscored id."""
    return FEATURE_LABELS.get(name, str(name).replace("_", " "))


def _swarm_offsets(
    values: Sequence[float], *, width: float, rng: np.random.Generator,
    bins: int = 48,
) -> np.ndarray:
    """Vertical offsets that spread one strip of points by local density.

    Plain uniform jitter fills the strip evenly and hides where the mass is.
    Scaling each point's jitter by how crowded its bin is gives the strip the
    waisted shape that makes a beeswarm readable: a lone outlier sits on the
    centre line, a dense cluster fans out to the full width.
    """
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.zeros(0)
    edges = np.histogram_bin_edges(array, bins=bins)
    counts, _ = np.histogram(array, bins=edges)
    # `digitize` is 1-based and puts the maximum in an extra bin of its own.
    index = np.clip(np.digitize(array, edges) - 1, 0, len(counts) - 1)
    peak = int(counts.max())
    # Square root, not the raw count: the width should grow with the crowd but
    # a bin holding half the sessions should not be twenty times taller.
    scale = np.sqrt(counts[index] / peak) if peak else np.zeros(array.size)
    return rng.uniform(-1.0, 1.0, array.size) * width * scale


def shap_beeswarm(
    shap_values: pd.DataFrame, summary: pd.DataFrame, features: pd.DataFrame,
    *, top_n: int = 12,
) -> Figure:
    """Figure 12: every session's contribution, feature by feature.

    Unlike the gain chart this shows the *spread*: one point per test session,
    placed at what that feature did to that day's forecast and coloured by the
    feature's own value, so a reader can see whether a feature only ever pushes
    one way and which end of its range does the pushing.

    ``features`` is the feature matrix the SHAP values were computed on; it is
    needed for the colour, and is aligned to ``shap_values`` on its ``date``
    column.
    """
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    order = summary["feature"].head(top_n).tolist()
    covered = summary["share"].head(top_n).sum() * 100.0
    strongest = feature_label(order[0])
    top = header(
        fig, f"Every session's contribution: top {top_n} features",
        f"One point per test session. These features carry {covered:.0f}% of the "
        f"total absolute contribution, and {strongest} alone spans the widest "
        "range. Colour is the feature's own value, so a strip that runs dark on "
        "one side and light on the other is a monotone effect.",
        gap_pt=16.0,
    )
    fig.subplots_adjust(left=0.30, right=0.895, top=top, bottom=0.10)

    # Aligned on the date rather than on row order: the two frames come from
    # different files, and a silent off-by-one would colour every point wrong.
    contributions = shap_values.set_index("date")[order]
    values = features.loc[contributions.index, order]
    shades = normalised_values(values, order)

    positions = np.arange(len(order), dtype=float)
    span = float(np.abs(contributions.to_numpy(dtype=float)).max())
    ax.set_xlim(-span * 1.08, span * 1.08)
    ax.set_ylim(-0.7, len(order) - 0.3)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))
    ax.axvline(0.0, color=AXIS, lw=1.0, zorder=2)

    rng = np.random.default_rng(0)
    for index, name in enumerate(reversed(order)):
        column = contributions[name].to_numpy(dtype=float)
        offsets = _swarm_offsets(column, width=0.32, rng=rng)
        ax.scatter(
            column, positions[index] + offsets, c=shades[name].to_numpy(dtype=float),
            cmap=VALUE_RAMP, vmin=0.0, vmax=1.0, s=9.0, linewidths=0.0,
            alpha=0.85, zorder=3,
        )

    ax.set_yticks(positions, [feature_label(name) for name in reversed(order)])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("contribution to the forecast margin (log points)")

    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap=VALUE_RAMP), ax=ax,
        fraction=0.022, pad=0.015, aspect=26,
    )
    bar.outline.set_visible(False)
    bar.set_ticks([0.0, 1.0], labels=["low", "high"])
    bar.ax.tick_params(length=0, labelsize=9, labelcolor=INK_SECONDARY)
    bar.set_label("feature value (percentile)", color=INK_SECONDARY, fontsize=9)
    return fig


def shap_by_group(by_group: pd.DataFrame) -> Figure:
    """Figure 13: the five feature blocks, by share of total contribution."""
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    frame = by_group.sort_values("share").reset_index(drop=True)
    leader = frame.iloc[-1]
    top = header(
        fig, "Where the forecast actually comes from",
        f"The {GROUP_LABELS.get(leader['group'], leader['group'])} block carries "
        f"{leader['share'] * 100:.0f}% of the model's total absolute contribution. "
        "The other four blocks together adjust that level rather than set it; "
        "the count on each bar is the predictors the trees ever split on.",
    )
    fig.subplots_adjust(left=0.235, right=0.97, top=top, bottom=0.165)

    values = frame["share"].to_numpy(dtype=float) * 100.0
    positions = np.arange(len(values), dtype=float)

    ax.set_xlim(0, values.max() * 1.22)
    ax.set_ylim(-0.6, len(values) - 0.4)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))

    thickness = band_fraction(ax, len(values))
    rounded_bars(ax, positions, values, base=0.0, thickness=thickness, color=SERIES_1)

    for position, value, row in zip(positions, values, frame.itertuples(), strict=True):
        ax.annotate(f"{value:.1f}%   {row.n_used}/{row.n_features} used",
                    xy=(value, position), xytext=(7, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9, color=INK_SECONDARY)

    ax.set_yticks(positions, [
        GROUP_LABELS.get(name, str(name).replace("_", " ")) for name in frame["group"]
    ])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of total absolute SHAP contribution (%)")
    return fig


def shap_vs_gain(comparison: pd.DataFrame, *, top_n: int = 12) -> Figure:
    """Figure 14: the two importance measures side by side.

    Gain counts how much a split improved the objective; SHAP counts how far
    the feature actually moved forecasts. A long connector is a feature the two
    measures disagree about, which is the only reason to draw both.
    """
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    frame = comparison.sort_values("shap_rank").head(top_n)
    frame = frame.iloc[::-1].reset_index(drop=True)
    gaps = (frame["share_shap"] - frame["share_gain"]).abs() * 100.0
    widest = frame.loc[gaps.idxmax()]
    direction = "more" if widest["share_shap"] > widest["share_gain"] else "less"
    top = header(
        fig, "Split gain and SHAP do not rank the features the same way",
        f"Each feature's share of the total, on both measures. {feature_label(widest['feature'])} "
        f"is the widest disagreement: it takes {direction} of the contribution than "
        "its gain implies. Gain is about where the trees split, SHAP about how far "
        "the forecast moved.",
        gap_pt=16.0,
    )
    fig.subplots_adjust(left=0.305, right=0.97, top=top, bottom=0.135)

    shap_share = frame["share_shap"].to_numpy(dtype=float) * 100.0
    gain_share = frame["share_gain"].to_numpy(dtype=float) * 100.0
    positions = np.arange(len(frame), dtype=float)

    ax.set_xlim(0, max(shap_share.max(), gain_share.max()) * 1.12)
    ax.set_ylim(-0.7, len(frame) - 0.3)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))

    for position, low, high in zip(positions, gain_share, shap_share, strict=True):
        ax.plot([low, high], [position, position], color=AXIS, lw=LINE_PT,
                solid_capstyle="round", zorder=2)
    for series, color, label in (
        (gain_share, BLUE_LIGHT, "share of split gain"),
        (shap_share, SERIES_1, "share of SHAP contribution"),
    ):
        ax.plot(series, positions, "o", color=color, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none",
                zorder=3, label=label)

    ax.set_yticks(positions, [feature_label(name) for name in frame["feature"]])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of the total (%)")
    ax.legend(loc="lower right", ncols=2)
    return fig


def shap_waterfall(session: pd.DataFrame) -> Figure:
    """Figure 15: one forecast, taken apart.

    The rows arrive already ordered by ``explain.session_breakdown`` and already
    carrying the running total, so this only has to draw each step from where
    the previous one left off.
    """
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    frame = session.reset_index(drop=True)
    margin = float(frame["cumulative"].iloc[-1])
    base = float(frame["shap"].iloc[0])
    date = pd.Timestamp(frame["target_date"].iloc[0]).date() if "target_date" in frame else None
    moved = _as_percent(margin - base)
    top = header(
        fig, f"One forecast, taken apart{f': {date}' if date else ''}",
        f"The session the features moved furthest. Each step starts where the last "
        f"one ended, carrying the margin from its base of {base:.2f} (the dashed "
        f"line) to {margin:.2f} log points - about {moved:+.0f}% on raw volume. "
        "Blue steps push the forecast up, red steps down.",
        gap_pt=16.0,
    )
    fig.subplots_adjust(left=0.325, right=0.97, top=top, bottom=0.115)

    cumulative = frame["cumulative"].to_numpy(dtype=float)
    steps = frame["shap"].to_numpy(dtype=float)
    starts = cumulative - steps
    # Top-to-bottom reading order: the base value first, the margin last.
    positions = np.arange(len(frame), dtype=float)[::-1]
    is_base = (frame["kind"] == "base").to_numpy()

    # The base row is excluded from the limits on purpose. With no anchor the
    # margin is log volume itself, so the base is around +21.7 while the steps
    # are hundredths of a log point; a bar drawn from zero would flatten every
    # step that this figure exists to show. The base is drawn as the level the
    # steps start from instead.
    low = float(min(cumulative[~is_base].min(), starts[~is_base].min()))
    high = float(max(cumulative[~is_base].max(), starts[~is_base].max()))
    pad = (high - low) * 0.22 or 0.1
    ax.set_xlim(low - pad, high + pad)
    ax.set_ylim(-0.7, len(frame) - 0.3)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))
    ax.axvline(base, color=AXIS, lw=1.0, linestyle=(0, (4, 3)), zorder=2)

    thickness = band_fraction(ax, len(frame))
    for position, start, step, base_row in zip(
        positions, starts, steps, is_base, strict=True
    ):
        if base_row:
            # A marker on the dashed line, not a bar: the base is the level the
            # steps build on, and it has no direction to encode.
            ax.plot([base], [position], "o", color=CONTEXT, markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
            continue
        rounded_bars(ax, [position], [start + step], base=start,
                     thickness=thickness, color=POS if step >= 0 else NEG)

    for position, start, step, base_row in zip(
        positions, starts, steps, is_base, strict=True
    ):
        # The base is annotated with the level it sets, the steps with the move
        # they make; they are not the same kind of number.
        tip = base if base_row else start + step
        text = f"{base:.3f}" if base_row else f"{step:+.3f}"
        right = step >= 0 and not base_row
        ax.annotate(text, xy=(tip, position), xytext=(9 if right else -9, 0),
                    textcoords="offset points", va="center",
                    ha="left" if right else "right",
                    fontsize=9, color=INK_SECONDARY)

    # Where the walk ends, marked the same way as where it started. Annotated
    # rather than given a row of its own, so the rows stay exactly the
    # contributions `session_breakdown` returned.
    ax.axvline(margin, color=AXIS, lw=1.0, linestyle=(0, (4, 3)), zorder=2)
    ax.annotate(f"margin {margin:.3f}", xy=(margin, -0.42), xytext=(-7, 0),
                textcoords="offset points", ha="right", va="center",
                fontsize=9, color=INK)

    ax.set_yticks(positions, [
        name if kind != "feature" else feature_label(name)
        for name, kind in zip(frame["feature"], frame["kind"], strict=True)
    ])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("running forecast margin (log points)")
    return fig


# --------------------------------------------------------------------------
# 06 - residual diagnostics
# --------------------------------------------------------------------------

# Every residual figure is a small multiple across the ladder, so they all share
# one panel geometry and one way of finding a model's rows.
RESIDUAL_PANEL = (11.0, 3.5)

# One colour per model for the figures that overlay the whole ladder on one
# axes. Spelled out rather than taken from the palette in order, because POS is
# the same hex as SERIES_1 and slicing five colours off the front of the module
# would silently draw two models identically. M4 takes the ink so the model the
# project ships reads as the focus.
RESIDUAL_SERIES = (SERIES_1, SERIES_2, BLUE_LIGHT, NEG, INK)


def _models_in(frame: pd.DataFrame) -> list[str]:
    """The models present in a diagnostic table, in ladder order."""
    present = set(frame["model"])
    ordered = [m for m in MODEL_ORDER if m in present]
    return ordered + sorted(present - set(ordered))


def _scale(frame: pd.DataFrame, scale: str) -> pd.DataFrame:
    """One residual scale, or the whole frame when it carries no scale column."""
    return frame[frame["scale"] == scale] if "scale" in frame.columns else frame


def _short_label(model: str) -> str:
    """Two-line model label that fits a narrow small-multiple panel."""
    return model_label(model).replace("  ", "\n")


def residual_distribution(
    residual_frame: pd.DataFrame, summary: pd.DataFrame, *, scale: str = "log",
) -> Figure:
    """Figure 18: the shape of each model's error distribution.

    Standardised so the five panels share one x-axis and the comparison is about
    shape rather than width; the width is in the summary table. The Gaussian
    curve is drawn for reference, not as a claim -- see the normality tests.
    """
    rows = _scale(residual_frame, scale)
    stats_rows = _scale(summary, scale).set_index("model")
    models = _models_in(rows)
    fig, axes = plt.subplots(1, len(models), figsize=RESIDUAL_PANEL, sharey=True)
    axes = np.atleast_1d(axes)
    worst = stats_rows["excess_kurtosis"].max()
    top = header(
        fig, "Every model's errors are fat-tailed and none are Gaussian",
        f"Standardised {scale}-scale residuals against a standard normal. Excess "
        f"kurtosis runs up to {worst:.1f} where a normal is 0, so the tails hold "
        "far more sessions than the curve allows and an interval built on it "
        "would be too narrow.", gap_pt=34.0,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=top, bottom=0.175, wspace=0.12)

    grid = np.linspace(-5.0, 5.0, 400)
    edges = np.linspace(-5.0, 5.0, 41)
    for ax, model in zip(axes, models, strict=True):
        values = rows.loc[rows["model"] == model, "standardised"].to_numpy(dtype=float)
        ax.hist(values, bins=edges, density=True, color=BLUE_LIGHT,
                edgecolor=SURFACE, linewidth=0.5, zorder=2)
        ax.plot(grid, np.exp(-grid ** 2 / 2.0) / np.sqrt(2.0 * np.pi),
                color=INK, lw=1.4, zorder=3)
        ax.set_xlim(-5.0, 5.0)
        ax.set_xticks([-4, -2, 0, 2, 4])
        grid_on(ax, "y")
        hide_spines(ax, keep=("bottom",))
        ax.tick_params(axis="y", length=0)
        panel_heading(ax, _short_label(model))
        row = stats_rows.loc[model]
        ax.annotate(f"skew {row['skew']:+.2f}\nkurt {row['excess_kurtosis']:+.1f}",
                    xy=(0.97, 0.94), xycoords="axes fraction", ha="right", va="top",
                    fontsize=8.5, color=INK_SECONDARY)
    axes[0].set_ylabel("density")
    fig.supxlabel("standardised residual", fontsize=9.5, color=INK_SECONDARY, y=0.02)
    return fig


def residual_qq(residual_frame: pd.DataFrame, *, scale: str = "log") -> Figure:
    """Figure 19: normal Q-Q plot per model.

    The diagnostic the histogram cannot give: a histogram shows the middle, a
    Q-Q plot shows the tails, which is where forecast risk lives. Points below
    the line on the left and above it on the right mean tails heavier than
    normal; a systematic bend means skew.
    """
    rows = _scale(residual_frame, scale)
    models = _models_in(rows)
    fig, axes = plt.subplots(1, len(models), figsize=RESIDUAL_PANEL, sharey=True)
    axes = np.atleast_1d(axes)
    top = header(
        fig, "The tails are where the models fail",
        f"Standardised {scale}-scale residuals against normal quantiles. The "
        "points track the line through the middle of each distribution and leave "
        "it at both ends - the errors that matter most are the ones a Gaussian "
        "assumption understates.", gap_pt=34.0,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=top, bottom=0.175, wspace=0.12)

    # One limit for every panel. The axes share a y-axis, so per-panel limits
    # would silently be overridden by the last one drawn and the five panels
    # would stop being comparable -- which is the whole point of a small
    # multiple.
    limit = float(np.abs(rows["standardised"].to_numpy(dtype=float)).max()) * 1.08
    for ax, model in zip(axes, models, strict=True):
        values = np.sort(rows.loc[rows["model"] == model, "standardised"]
                         .to_numpy(dtype=float))
        n = len(values)
        # Blom plotting positions: the standard choice for a normal Q-Q and
        # better behaved in the tails than (i - 0.5) / n.
        quantiles = _norm_ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
        ax.plot([-limit, limit], [-limit, limit], color=CONTEXT, lw=1.2, zorder=2)
        ax.plot(quantiles, values, "o", color=SERIES_1, markersize=3.0,
                linestyle="none", alpha=0.75, zorder=3)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_xticks([-4, -2, 0, 2, 4])
        grid_on(ax, "both")
        hide_spines(ax)
        ax.tick_params(axis="y", length=0)
        panel_heading(ax, _short_label(model))
    axes[0].set_ylabel("observed quantile")
    fig.supxlabel("theoretical normal quantile", fontsize=9.5, color=INK_SECONDARY,
                  y=0.02)
    return fig


def _norm_ppf(probabilities: np.ndarray) -> np.ndarray:
    """Standard normal inverse CDF, without pulling scipy into this module."""
    from scipy import stats as _stats

    return _stats.norm.ppf(probabilities)


def residual_acf(
    acf_table: pd.DataFrame, *, scale: str = "log", max_lag: int = 20,
) -> Figure:
    """Figure 20: ACF and PACF of the residuals, model by model.

    A forecast that has extracted everything available leaves white noise
    behind, so every bar inside the shaded band is the model behaving and every
    bar outside it is signal the model left on the table.
    """
    rows = _scale(acf_table, scale)
    rows = rows[rows["lag"] <= max_lag]
    models = _models_in(rows)
    fig, axes = plt.subplots(2, len(models), figsize=(11.0, 5.2),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    band = float(rows["wn_band"].iloc[0])
    top = header(
        fig, "What the models left behind, lag by lag",
        f"ACF (top) and partial ACF (bottom) of the {scale}-scale residuals out to "
        f"lag {max_lag}. The band is the +/-{band:.3f} white-noise interval; bars "
        "crossing it are structure the model did not capture. The baselines "
        "overshoot and correct, which is the negative lag-1 spike.", gap_pt=30.0,
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=top, bottom=0.115,
                        wspace=0.12, hspace=0.22)

    limit = float(max(rows["acf"].abs().max(), rows["pacf"].abs().max())) * 1.2
    for column, model in enumerate(models):
        part = rows[rows["model"] == model].sort_values("lag")
        lags = part["lag"].to_numpy(dtype=float)
        for row, key, name in ((0, "acf", "ACF"), (1, "pacf", "PACF")):
            ax = axes[row, column]
            values = part[key].to_numpy(dtype=float)
            ax.axhspan(-band, band, color=GRID, zorder=1)
            ax.axhline(0.0, color=AXIS, lw=1.0, zorder=2)
            # Inside the band is noise, outside is a finding: colouring the two
            # differently means the reader does not have to trace each bar.
            colors = [SERIES_1 if abs(v) > band else CONTEXT for v in values]
            ax.vlines(lags, 0.0, values, colors=colors, lw=2.0, zorder=3)
            ax.set_ylim(-limit, limit)
            ax.set_xlim(0.2, max_lag + 0.8)
            hide_spines(ax, keep=("bottom",))
            # Shared axes keep the tick marks on every panel even where the
            # labels are suppressed, which leaves a column of floating dashes.
            ax.tick_params(axis="y", length=0)
            if column == 0:
                ax.set_ylabel(name)
            if row == 0:
                panel_heading(ax, _short_label(model))
            if row == 1:
                # Derived from `max_lag`, not fixed: a tick beyond the limit
                # makes a shared axis autoscale back out to it, and the figure
                # silently ignores the lag window it was asked for.
                ax.set_xticks([t for t in (1, 5, 10, 15, 20, 30, 40)
                               if t <= max_lag])
            # Re-applied after the ticks, which can expand a shared axis.
            ax.set_xlim(0.2, max_lag + 0.8)
    fig.supxlabel("lag (trading sessions)", fontsize=9.5, color=INK_SECONDARY, y=0.02)
    return fig


def residual_volatility_clustering(
    acf_table: pd.DataFrame, residual_frame: pd.DataFrame, *,
    scale: str = "log", model: str = "M4_xgboost", max_lag: int = 20,
    window: int = 22,
) -> Figure:
    """Figure 21: the errors are uncorrelated in level but not in magnitude.

    Left, the ACF of the *squared* residuals for every model -- the picture
    behind the ARCH-LM and McLeod-Li tests. Right, the magnitude of one model's
    errors through the test period, which is what that autocorrelation looks
    like as a time series: quiet stretches and violent ones, not a constant.
    """
    rows = _scale(acf_table, scale)
    rows = rows[rows["lag"] <= max_lag]
    models = _models_in(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), width_ratios=(1.0, 1.25))
    band = float(rows["wn_band"].iloc[0])
    top = header(
        fig, "The errors cluster: calm stretches and violent ones",
        f"Squared {scale}-scale residuals stay autocorrelated for weeks even where "
        "the residuals themselves do not, which is what ARCH means. A point "
        "forecast is unaffected; an interval around it is not, and would have to "
        "widen and narrow with the regime.", gap_pt=22.0,
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=top, bottom=0.155, wspace=0.2)

    left = axes[0]
    left.axhspan(-band, band, color=GRID, zorder=1)
    left.axhline(0.0, color=AXIS, lw=1.0, zorder=2)
    for index, name in enumerate(models):
        part = rows[rows["model"] == name].sort_values("lag")
        left.plot(part["lag"], part["acf_squared"], "-o",
                  color=RESIDUAL_SERIES[index % len(RESIDUAL_SERIES)],
                  lw=LINE_PT, markersize=3.0, label=model_label(name), zorder=3)
    left.set_xticks([t for t in (1, 5, 10, 15, 20, 30, 40) if t <= max_lag])
    left.set_xlim(0.5, max_lag + 0.5)
    grid_on(left, "y")
    hide_spines(left, keep=("bottom",))
    left.set_xlabel("lag (trading sessions)")
    left.set_ylabel("autocorrelation of squared residual")
    left.legend(loc="upper right", ncols=2)
    panel_heading(left, "Squared residuals stay correlated")

    right = axes[1]
    part = _scale(residual_frame, scale)
    part = part[part["model"] == model].sort_values("target_date")
    dates = pd.to_datetime(part["target_date"])
    magnitude = part["residual"].abs().to_numpy(dtype=float)
    right.vlines(dates, 0.0, magnitude, color=BLUE_LIGHT, lw=1.0, zorder=2)
    # The rolling standard deviation is the clustering made visible: a constant
    # -variance series would give a flat line here.
    rolling = part["residual"].rolling(window).std()
    right.plot(dates, rolling.to_numpy(dtype=float), color=SERIES_2, lw=LINE_PT,
               zorder=4, label=f"{window}-session rolling sd")
    right.axhline(float(part["residual"].std(ddof=1)), color=INK, lw=1.0,
                  linestyle=(0, (4, 3)), zorder=3, label="full-period sd")
    right.set_ylim(0, None)
    grid_on(right, "y")
    hide_spines(right)
    right.set_ylabel("|residual| (log points)")
    right.legend(loc="upper left", ncols=2)
    panel_heading(right, f"{model_label(model)}: error magnitude over the test period")
    return fig


def residual_heteroscedasticity(
    residual_frame: pd.DataFrame, variance_profile: pd.DataFrame, *,
    scale: str = "log",
) -> Figure:
    """Figure 22: does the error grow with the forecast?

    Residual against forecast, with the per-quintile spread drawn over it. The
    envelope is the point: it sags in the middle and lifts at both ends, so the
    dependence is U-shaped rather than monotone -- which is exactly why
    Breusch-Pagan, that can only fit a straight line, disagrees with White.
    """
    rows = _scale(residual_frame, scale)
    profile = _scale(variance_profile, scale)
    models = _models_in(rows)
    fig, axes = plt.subplots(1, len(models), figsize=RESIDUAL_PANEL,
                             sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    top = header(
        fig, "The models are least reliable at both ends of their own forecast",
        f"{scale.capitalize()}-scale residual against the forecast, with the "
        "residual spread inside each forecast quintile drawn over it. The "
        "envelope is U-shaped, not sloped: quiet days and busy days are both "
        "harder than the middle.", gap_pt=34.0,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=top, bottom=0.175, wspace=0.12)

    for ax, model in zip(axes, models, strict=True):
        part = rows[rows["model"] == model]
        fitted = np.log(part["predicted"].to_numpy(dtype=float))
        error = part["residual"].to_numpy(dtype=float)
        ax.axhline(0.0, color=AXIS, lw=1.0, zorder=2)
        ax.plot(fitted, error, "o", color=BLUE_LIGHT, markersize=2.6,
                linestyle="none", alpha=0.7, zorder=3)
        bins = profile[profile["model"] == model].sort_values("quantile")
        centres = np.log(
            np.sqrt(bins["forecast_low"].to_numpy(dtype=float)
                    * bins["forecast_high"].to_numpy(dtype=float))
        )
        spread = bins["sd"].to_numpy(dtype=float)
        for sign in (1.0, -1.0):
            ax.plot(centres, sign * spread, "-o", color=SERIES_2, lw=LINE_PT,
                    markersize=3.5, zorder=4)
        grid_on(ax, "y")
        hide_spines(ax)
        panel_heading(ax, _short_label(model))
    axes[0].set_ylabel("residual (log points)")
    fig.supxlabel("log forecast volume", fontsize=9.5, color=INK_SECONDARY, y=0.02)
    return fig


# Rows of the scoreboard: (label, table key, filter, p-value column).
SCOREBOARD_ROWS = (
    ("forecast is unbiased", "summary", None, "p_mean_hac"),
    ("no autocorrelation (LB, 10)", "ljung_box",
     {"series": "residual", "lag": 10}, "lb_pvalue"),
    ("no autocorrelation (LB, 20)", "ljung_box",
     {"series": "residual", "lag": 20}, "lb_pvalue"),
    ("no ARCH (LM, 5)", "arch", {"lags": 5}, "lm_pvalue"),
    ("no ARCH (LM, 10)", "arch", {"lags": 10}, "lm_pvalue"),
    ("no clustering (McLeod-Li, 10)", "ljung_box",
     {"series": "squared_residual", "lag": 10}, "lb_pvalue"),
    ("homoscedastic (Breusch-Pagan)", "hetero", None, "bp_pvalue"),
    ("homoscedastic (White)", "hetero", None, "white_pvalue"),
    ("normal (Jarque-Bera)", "normality", None, "jb_pvalue"),
    ("normal (Shapiro-Wilk)", "normality", None, "sw_pvalue"),
)


def residual_scoreboard(tables: dict[str, pd.DataFrame], *, scale: str = "log") -> Figure:
    """Figure 23: every diagnostic, every model, on one grid.

    Each cell is the p-value of a null hypothesis the model *wants* to keep, so
    blue is a pass and red is a rejection. Reading the grid rather than ten
    tables is the point; the tables carry the statistics behind it.
    """
    models = _models_in(_scale(tables["summary"], scale))
    labels = [row[0] for row in SCOREBOARD_ROWS]
    values = np.full((len(SCOREBOARD_ROWS), len(models)), np.nan)
    for r, (_, key, mask, column) in enumerate(SCOREBOARD_ROWS):
        frame = _scale(tables[key], scale)
        if mask:
            for field, wanted in mask.items():
                frame = frame[frame[field] == wanted]
        lookup = frame.set_index("model")[column]
        for c, model in enumerate(models):
            if model in lookup.index:
                values[r, c] = float(np.atleast_1d(lookup.loc[model])[0])

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    passes = int(np.nansum(values >= 0.05))
    top = header(
        fig, "One grid, every diagnostic",
        f"p-values on the {scale} scale; the null is always the well-behaved "
        f"outcome, so blue passes and red rejects. {passes} of "
        f"{int(np.isfinite(values).sum())} cells pass - the ladder is unbiased and "
        "little else, which is the honest summary of daily volume forecasting.",
        gap_pt=18.0,
    )
    fig.subplots_adjust(left=0.30, right=0.985, top=top, bottom=0.10)

    for r in range(len(labels)):
        for c in range(len(models)):
            value = values[r, c]
            if not np.isfinite(value):
                continue
            passed = value >= 0.05
            ax.add_patch(plt.Rectangle(
                (c - 0.5, r - 0.5), 1.0, 1.0,
                facecolor=POS if passed else NEG,
                alpha=0.16 if passed else 0.14, edgecolor=SURFACE, linewidth=2.0,
            ))
            text = "n/a" if not np.isfinite(value) else (
                f"{value:.2f}" if value >= 0.005 else "<0.01"
            )
            ax.annotate(text, xy=(c, r), ha="center", va="center", fontsize=9,
                        color=POS if passed else NEG,
                        fontweight="semibold" if passed else "normal")
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xticks(range(len(models)), [_short_label(m) for m in models])
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    ax.xaxis.set_ticks_position("top")
    hide_spines(ax, keep=())
    return fig


# --------------------------------------------------------------------------
# 07 - feature-block ablation
# --------------------------------------------------------------------------

VARIANT_LABELS = {
    "with_vix": "with VIX (78 features)",
    "without_vix": "without VIX (69 features)",
    "without_vix_retuned": "without VIX, re-tuned",
}


def vix_ablation(seed_scores: pd.DataFrame, significance: pd.DataFrame) -> Figure:
    """Per-seed R-squared for both variants, and the paired difference."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), width_ratios=(1.25, 1.0))
    top = header(
        fig, "Does the VIX block improve the boosted model?",
        "One fit per seed on the same training rows, scored on 2017-2018. The two "
        "distributions overlap heavily. The mean gap is reliable against seed "
        "noise, which is a weaker claim than a significant gain in forecast "
        "accuracy - for that, see the Diebold-Mariano test.", gap_pt=26.0,
    )
    fig.subplots_adjust(left=0.155, right=0.985, top=top, bottom=0.17, wspace=0.34)

    wide = seed_scores.pivot(index="seed", columns="variant", values="r2")
    variants = ["without_vix", "with_vix"]
    colors = {"with_vix": SERIES_1, "without_vix": SERIES_2}

    left = axes[0]
    positions = np.arange(len(variants), dtype=float)
    spread = 0.20
    rng = np.random.default_rng(0)
    for index, variant in enumerate(variants):
        values = wide[variant].to_numpy(dtype=float)
        jitter = rng.uniform(-spread, spread, len(values))
        left.plot(values, positions[index] + jitter, "o", color=colors[variant],
                  markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.2,
                  linestyle="none", alpha=0.85, zorder=3)
        left.plot([values.mean()], [positions[index]], "|", color=INK,
                  markersize=26, markeredgewidth=2.0, zorder=4)
        left.annotate(f"mean {values.mean():.3f}",
                      xy=(values.mean(), positions[index] - 0.40),
                      xytext=(0, 0), textcoords="offset points", ha="center",
                      va="top", fontsize=9, color=INK_SECONDARY)

    left.set_ylim(-0.75, len(variants) - 0.25)
    left.set_yticks(positions, [VARIANT_LABELS[v].replace(" (", "\n(") for v in variants])
    left.tick_params(axis="y", length=0)
    grid_on(left, "x")
    hide_spines(left, keep=("bottom",))
    left.set_xlabel("R-squared on 2017-2018")
    panel_heading(left, "Per-seed scores")

    right = axes[1]
    delta = (wide["with_vix"] - wide["without_vix"]).to_numpy(dtype=float)
    row = significance[significance["test"].str.startswith("seed sweep")]
    estimate_col = "delta_r2" if "delta_r2" in significance.columns else "estimate"
    limit = max(float(np.abs(delta).max()) * 1.25, 1e-6)
    right.set_xlim(-limit, limit)
    right.set_ylim(-0.75, 0.75)
    grid_on(right, "x")
    hide_spines(right, keep=("bottom",))

    jitter = rng.uniform(-0.28, 0.28, len(delta))
    right.plot(delta, jitter, "o", color=SERIES_1, markersize=6,
               markeredgecolor=SURFACE, markeredgewidth=1.2, linestyle="none",
               alpha=0.85, zorder=3)
    right.axvline(0.0, color=AXIS, lw=1.0, zorder=2)
    if not row.empty:
        mean = float(row[estimate_col].iloc[0])
        low, high = float(row["ci_low"].iloc[0]), float(row["ci_high"].iloc[0])
        right.plot([low, high], [-0.52, -0.52], color=INK, lw=2.0, zorder=5,
                   solid_capstyle="butt")
        right.plot([mean], [-0.52], "o", color=INK, markersize=7,
                   markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=6)
        right.annotate(
            f"mean {mean:+.4f}   95% CI [{low:+.4f}, {high:+.4f}]",
            xy=(mean, -0.62), xytext=(0, 0), textcoords="offset points",
            ha="center", va="top", fontsize=9, color=INK,
        )
    right.set_yticks([])
    right.set_xlabel("R-squared with VIX minus without")
    panel_heading(right, "Paired difference, by seed")
    return fig


def vix_by_period(fold_scores: pd.DataFrame, test_metrics: pd.DataFrame) -> Figure:
    """Where the block helps and where it hurts, period by period."""
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    top = header(
        fig, "The VIX block does not help consistently",
        "Change in R-squared from adding the block, holding the tuned "
        "hyperparameters fixed. Positive means VIX helped that period.",
    )
    fig.subplots_adjust(left=0.175, right=0.97, top=top, bottom=0.155)

    folds = fold_scores.pivot(index="validation_year", columns="variant", values="r2")
    labels = [str(int(y)) for y in folds.index]
    deltas = (folds["with_vix"] - folds["without_vix"]).tolist()

    test = test_metrics.set_index("variant")["r2"]
    if {"with_vix", "without_vix"} <= set(test.index):
        labels.append("2017-2018\ntest")
        deltas.append(float(test["with_vix"] - test["without_vix"]))

    values = np.asarray(deltas, dtype=float)
    positions = np.arange(len(values), dtype=float)
    limit = float(np.abs(values).max()) * 1.45

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.7, len(values) - 0.3)
    grid_on(ax, "x")
    hide_spines(ax, keep=("bottom",))

    thickness = band_fraction(ax, len(values))
    colors = [POS if value >= 0 else NEG for value in values]
    rounded_bars(ax, positions, values, base=0.0, thickness=thickness, color=colors)
    ax.axvline(0.0, color=AXIS, lw=1.0, zorder=4)

    for position, value in zip(positions, values, strict=True):
        ax.annotate(f"{value:+.4f}", xy=(value, position),
                    xytext=(7 if value >= 0 else -7, 0), textcoords="offset points",
                    va="center", ha="left" if value >= 0 else "right",
                    fontsize=9, color=INK_SECONDARY)

    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("change in R-squared from adding the VIX block")
    return fig

