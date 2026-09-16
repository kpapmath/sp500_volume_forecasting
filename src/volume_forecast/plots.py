"""Figures for the result tables in ``results/tables``.

Every figure here reads one or two of the CSVs written by the pipeline scripts
and returns a matplotlib ``Figure``; ``scripts/06_plots.py`` is the thin driver
that saves them into ``results/plots``.

The house style is a single light chart surface, hairline axes, thin marks with
a rounded data-end, and colour used only where it carries meaning: one hue for a
single measure, two for two series, blue/red about a baseline for signed
quantities, and a grey for context marks that are not the point of the chart.
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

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
    "12_vix_ablation.png": (
        "fig:vix_ablation",
        "M4 out-of-sample R-squared with and without the VIX feature block, one "
        "fit per seed, and the paired per-seed difference.",
    ),
    "13_vix_by_period.png": (
        "fig:vix_by_period",
        "Change in M4 R-squared from adding the VIX block, by cross-validation "
        "year and over the test period.",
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
    "next_gap_days": "days since previous session",
    "vix_log": "log VIX",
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


def header(fig: Figure, title: str, subtitle: str | None = None, *,
           gap_pt: float = 12.0) -> float:
    """Pin a title and a wrapped subtitle to the top-left of the figure.

    Returns the ``top`` fraction to hand to ``subplots_adjust`` so the axes
    start below the text, whatever the figure's height.
    """
    height_pt = fig.get_figheight() * 72.0
    width_pt = fig.get_figwidth() * 72.0
    x = 6.0 / width_pt

    fig.text(x, 1.0 - 4.0 / height_pt, title, ha="left", va="top",
             fontsize=12.5, fontweight="semibold", color=INK)
    used = 20.0
    if subtitle:
        lines = textwrap.wrap(subtitle, max(40, int(width_pt / 4.9)))
        fig.text(x, 1.0 - (used + 6.0) / height_pt, "\n".join(lines),
                 ha="left", va="top", fontsize=9.5, color=INK_SECONDARY,
                 linespacing=1.45)
        used += 6.0 + len(lines) * 13.0
    return 1.0 - (used + gap_pt) / height_pt


def panel_heading(ax, text: str) -> None:
    ax.text(0.0, 1.02, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, color=INK, fontweight="semibold")


def grid_on(ax, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=1.0, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def hide_spines(ax, keep: Sequence[str] = ("left", "bottom")) -> None:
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
    return f"{value / 1e9:,.0f}"


def save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    return path


def write_index(directory: Path, filenames: Sequence[str] | None = None) -> Path:
    """A caption index for the figures, mirroring the one the tables carry.

    With no explicit list it indexes whatever PNGs are on disk, so a script that
    renders only part of the set does not drop the rest from the index.
    """
    if filenames is None:
        filenames = sorted(p.name for p in directory.glob("*.png"))
    order = list(CAPTIONS)
    rows = [
        {
            "figure_id": Path(name).stem,
            "file": name,
            "label": CAPTIONS.get(name, (f"fig:{Path(name).stem}", ""))[0],
            "caption": CAPTIONS.get(name, ("", ""))[1],
        }
        for name in sorted(
            filenames, key=lambda n: (order.index(n) if n in order else len(order), n)
        )
    ]
    path = directory / "index.csv"
    # Explicit columns so an empty directory still writes a parseable header.
    frame = pd.DataFrame(rows, columns=["figure_id", "file", "label", "caption"])
    frame.to_csv(path, index=False)
    return path


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def _ordered(frame: pd.DataFrame, column: str = "model") -> pd.DataFrame:
    rank = {name: i for i, name in enumerate(MODEL_ORDER)}
    out = frame.copy()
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
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    top = header(
        fig, "Out-of-sample accuracy on 2017-2018",
        "Brackets give the reduction in mean squared error against the persistence "
        "baseline. Boosting explains 65% of next-day variance where repeating "
        "yesterday explains 3%.",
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
    fig, axes = plt.subplots(
        2, 1, figsize=(9.6, 5.0), height_ratios=(2.1, 1.0), sharex=True,
    )
    top = header(
        fig, "Forecast against realised volume, 2017-2018",
        "Three quarters of sessions land within +/-10% and the median miss is 5.6%. "
        "The largest errors are all single-session surges, which the model "
        "under-shoots rather than misses entirely.",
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
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    covered = importance["share"].head(top_n).sum() * 100.0
    top = header(
        fig, f"What the boosted model leans on: top {top_n} features",
        f"These carry {covered:.0f}% of total gain, and six volume levels - five of "
        "them smoothed - take 90% on their own. The calendar flags and VIX refine "
        "the forecast rather than drive it.",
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
# 05 - feature-block ablation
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
