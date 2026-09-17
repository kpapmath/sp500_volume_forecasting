"""Summaries of the SHAP contributions extracted from the boosted model.

``BoostedLogVolume.shap_table`` returns one contribution per feature per
session. These helpers turn that matrix into the tables the pipeline writes:
a global ranking, a group-level roll-up, a comparison against XGBoost's own
gain importance, and the row-level breakdown behind a single forecast.

Contributions are in the model's margin units. For the shipped configuration
(``objective=squarederror``, ``anchor=none``) that is log volume, so a
contribution of +0.10 means the feature pushed the forecast about 10% higher.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from volume_forecast.features import feature_groups

BASE = "base_value"


def feature_matrix(shap: pd.DataFrame) -> pd.DataFrame:
    """The contribution columns, with the base value dropped."""
    return shap.drop(columns=[BASE], errors="ignore")


def summary_table(shap: pd.DataFrame) -> pd.DataFrame:
    """One row per feature, ranked by mean absolute contribution."""
    values = feature_matrix(shap)
    absolute = values.abs()
    # Mean *absolute* contribution is the ranking statistic: a feature that
    # pushes forecasts hard in both directions matters, but its signed mean
    # would cancel to nothing. `mean_shap` is kept alongside to show direction.
    total = float(absolute.to_numpy().mean(axis=0).sum())
    frame = pd.DataFrame({
        "feature": values.columns,
        "mean_abs_shap": absolute.mean().to_numpy(),
        "mean_shap": values.mean().to_numpy(),
        "sd_shap": values.std(ddof=1).to_numpy(),
        "min_shap": values.min().to_numpy(),
        "max_shap": values.max().to_numpy(),
        "share": absolute.mean().to_numpy() / total if total else 0.0,
    })
    # Inverted to column -> group so the membership can be mapped on directly.
    groups = {c: g for g, cols in feature_groups(list(values.columns)).items()
              for c in cols}
    frame["group"] = frame["feature"].map(groups)
    frame = frame.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    # Materialised as a column, not left implicit in the row order, so the rank
    # survives the merge in `compare_with_gain`.
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    return frame


def group_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Roll the ranking up to the five feature groups."""
    # Summed, not averaged: a block's influence is what all its columns
    # contribute together, so a large block is not penalised for spreading its
    # signal thinly. `n_used` counts the columns the trees actually split on.
    grouped = summary.groupby("group", as_index=False).agg(
        n_features=("feature", "size"),
        mean_abs_shap=("mean_abs_shap", "sum"),
        share=("share", "sum"),
        n_used=("mean_abs_shap", lambda s: int((s > 0).sum())),
    )
    return grouped.sort_values("share", ascending=False).reset_index(drop=True)


def compare_with_gain(summary: pd.DataFrame, gain: pd.DataFrame) -> pd.DataFrame:
    """Put the SHAP ranking next to XGBoost's split-gain ranking.

    The two answer different questions -- gain measures how much a split
    improved the objective, SHAP how much the feature moved actual forecasts --
    so they routinely disagree, and the disagreement is informative.
    """
    # Copied before the new column is added: `gain` is the same frame that gets
    # written out as `m4_feature_importance.csv`.
    gain = gain.copy()
    # `feature_importance` already returns the frame sorted by gain, so position
    # is the rank.
    gain["gain_rank"] = np.arange(1, len(gain) + 1)
    merged = summary.merge(
        gain[["feature", "share", "gain_rank"]], on="feature", how="left",
        suffixes=("_shap", "_gain"),
    )
    merged = merged.rename(columns={"rank": "shap_rank"})
    # Positive means SHAP rates the feature higher than gain does — a feature
    # that moves few splits but moves them a long way.
    merged["rank_change"] = merged["gain_rank"] - merged["shap_rank"]
    return merged[[
        "feature", "group", "shap_rank", "gain_rank", "rank_change",
        "share_shap", "share_gain", "mean_abs_shap",
    ]]


def top_features(summary: pd.DataFrame, n: int = 15) -> list[str]:
    """The `n` highest-ranked feature names — `summary` is already sorted."""
    return summary["feature"].head(n).tolist()


def most_moved_row(shap: pd.DataFrame):
    """Index label of the session the features pushed furthest from the base.

    The base value is identical for every row, so the interesting session is
    the one whose *feature* contributions sum to the largest deviation — that
    is where a breakdown has something to show.
    """
    return feature_matrix(shap).sum(axis=1).abs().idxmax()


def session_breakdown(
    shap: pd.DataFrame, features: pd.DataFrame, row: int | str, *, n: int = 12
) -> pd.DataFrame:
    """The largest contributions behind one session's forecast.

    Everything outside the top ``n`` is folded into a single "other features"
    row, so the pieces still sum to the margin.
    """
    contributions = feature_matrix(shap).loc[row]
    base = float(shap.loc[row, BASE]) if BASE in shap.columns else 0.0
    # Ranked by absolute size, but `rest` sums the *signed* remainder so the
    # waterfall still adds up to the margin.
    order = contributions.abs().sort_values(ascending=False)
    head = order.head(n).index.tolist()
    rest = float(contributions.drop(index=head).sum())

    rows = [{"feature": "base value", "shap": base,
             "feature_value": float("nan"), "kind": "base"}]
    for name in head:
        rows.append({
            "feature": name, "shap": float(contributions[name]),
            "feature_value": float(features.loc[row, name]), "kind": "feature",
        })
    rows.append({"feature": f"other features ({len(contributions) - len(head)})",
                 "shap": rest, "feature_value": float("nan"), "kind": "other"})
    frame = pd.DataFrame(rows)
    # The running total a waterfall chart plots; its last value is the margin.
    frame["cumulative"] = frame["shap"].cumsum()
    return frame


def normalised_values(
    features: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    """Feature values mapped to [0, 1] by rank, for colouring a beeswarm.

    Rank rather than min-max so a single outlier cannot flatten the scale.
    """
    subset = features[list(columns)]
    ranked = subset.rank(pct=True, method="average")
    return ranked.where(subset.notna())


def additivity_error(shap: pd.DataFrame, margin: np.ndarray) -> float:
    """Largest gap between the summed contributions and the model margin."""
    # TreeSHAP is exact, so this is a floating-point residual — a number that
    # is not tiny means the contributions and the margin came from different
    # models or different rows, and the tables below them cannot be trusted.
    total = shap.to_numpy(dtype=float).sum(axis=1)
    return float(np.abs(total - np.asarray(margin, dtype=float)).max())
