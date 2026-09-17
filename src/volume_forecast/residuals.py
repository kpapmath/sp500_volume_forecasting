"""Residual diagnostics for the test-period forecasts.

A model can post a strong R-squared and still be wrong in ways the headline
number cannot show: errors that arrive in runs, errors that grow with the
forecast, errors whose variance clusters into calm and violent stretches. This
module asks those questions of every model in the ladder and writes the answers
as tables.

Two scales, always reported side by side, because they answer different
questions and routinely disagree:

*raw* -- ``actual - predicted``, in shares. This is the quantity the project is
scored on, so it is the one whose heteroscedasticity matters commercially. It is
also heteroscedastic almost by construction: a 5% miss on a 4-billion-share day
is four times the error of a 5% miss on a 1-billion-share day, so an ARCH test
on raw residuals partly just rediscovers that volume has a level.

*log* -- ``log(actual) - log(predicted)``, a relative error. This is the scale
every model is actually fitted on, and the one where "is the error variance
constant?" is a question about the model rather than about the units.

A note on degrees of freedom: these are *out-of-sample* forecast errors from
models fitted on 2000-2016 and never refitted. No parameter was estimated on the
test period, so the Ljung-Box and ARCH statistics take no ``model_df``
correction -- the textbook correction exists for in-sample residuals, and
applying it here would throw away power for nothing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    het_arch,
    het_breuschpagan,
    het_white,
)
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

RAW = "raw"
LOG = "log"
SCALES = (RAW, LOG)

# Lag grids. The Ljung-Box set spans one day to two months of sessions, because
# a test at a single lag is a test of one hypothesis about one horizon.
LJUNG_BOX_LAGS = (1, 2, 5, 10, 20, 40)
ARCH_LAGS = (1, 5, 10, 22)
ACF_LAGS = 40
ALPHA = 0.05

# Column names in the predictions table written by stage 4.
DATE = "target_date"
ACTUAL = "actual"


def residuals(
    actual: np.ndarray, predicted: np.ndarray, scale: str = RAW
) -> np.ndarray:
    """Forecast errors on the requested scale.

    The log scale clips the forecast at one share before taking its logarithm.
    Nothing in the ladder predicts a non-positive volume, but a clip is cheaper
    than a silent nan propagating through every test below.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if scale == RAW:
        return actual - predicted
    if scale == LOG:
        return np.log(actual) - np.log(np.clip(predicted, 1.0, None))
    raise ValueError(f"scale must be one of {SCALES}")


def model_columns(predictions: pd.DataFrame) -> list[str]:
    """The forecast columns of a predictions table, in the order stage 4 wrote."""
    return [c for c in predictions.columns if c not in (DATE, ACTUAL)]


def residual_frame(
    predictions: pd.DataFrame, models: Sequence[str] | None = None,
    scales: Sequence[str] = SCALES,
) -> pd.DataFrame:
    """One tidy row per session, model and scale.

    Every table below is a groupby over this frame, so the residual each test
    sees is computed exactly once and in exactly one place.
    """
    models = list(models) if models is not None else model_columns(predictions)
    dates = pd.to_datetime(predictions[DATE])
    actual = predictions[ACTUAL].to_numpy(dtype=float)
    rows = []
    for model in models:
        predicted = predictions[model].to_numpy(dtype=float)
        for scale in scales:
            error = residuals(actual, predicted, scale)
            rows.append(pd.DataFrame({
                DATE: dates.to_numpy(), "model": model, "scale": scale,
                "actual": actual, "predicted": predicted, "residual": error,
                # Kept alongside the raw error so a Q-Q plot and a normality
                # test are reading the same standardised quantity.
                "standardised": error / error.std(ddof=1) if error.std(ddof=1) else error,
            }))
    return pd.concat(rows, ignore_index=True)


def _unit_scale(values: np.ndarray) -> np.ndarray:
    """Rescale to unit standard deviation, preserving the mean's sign.

    Needed wherever a test squares the residuals. Raw-scale errors are of order
    1e8, so their squares are of order 1e16 and the lagged design matrices in
    the ARCH and White regressions come out numerically rank-deficient --
    statsmodels warns and the p-values that follow are noise. Every statistic
    that uses this is scale-invariant by construction (all are `n * R^2` of a
    regression whose both sides scale together), so dividing through costs
    nothing and buys a well-conditioned solve.
    """
    values = np.asarray(values, dtype=float)
    sd = float(values.std(ddof=1))
    return values / sd if sd > 0 else values


def _groups(frame: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    """(model, scale, rows) in the frame's own order, sorted by date within."""
    out = []
    for (model, scale), part in frame.groupby(["model", "scale"], sort=False):
        out.append((model, scale, part.sort_values(DATE).reset_index(drop=True)))
    return out


# --------------------------------------------------------------------------
# descriptives
# --------------------------------------------------------------------------


def summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Shape of each residual distribution, plus the two cheapest diagnostics.

    ``t_mean`` tests forecast unbiasedness -- whether the average error is
    distinguishable from zero. Its standard error is Newey-West corrected,
    because a mean computed from autocorrelated errors has a wider sampling
    distribution than the naive ``sd/sqrt(n)`` admits.
    """
    rows = []
    for model, scale, part in _groups(frame):
        error = part["residual"].to_numpy(dtype=float)
        n = len(error)
        stat, pvalue = bias_test(error)
        rows.append({
            "model": model, "scale": scale, "n": n,
            "mean": float(error.mean()), "sd": float(error.std(ddof=1)),
            "t_mean_hac": stat, "p_mean_hac": pvalue,
            "skew": float(stats.skew(error)),
            # Excess kurtosis: 0 is Gaussian, positive is fat-tailed.
            "excess_kurtosis": float(stats.kurtosis(error, fisher=True)),
            "min": float(error.min()),
            "q05": float(np.quantile(error, 0.05)),
            "median": float(np.median(error)),
            "q95": float(np.quantile(error, 0.95)),
            "max": float(error.max()),
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "durbin_watson": float(durbin_watson(error)),
            "acf1": float(acf(error, nlags=1, fft=False, result_object=False)[1]),
        })
    return pd.DataFrame(rows)


def bias_test(error: np.ndarray, lag: int | None = None) -> tuple[float, float]:
    """Newey-West t-test that the mean forecast error is zero.

    Returns (statistic, p-value). A significant result means the model is
    systematically over- or under-forecasting, which is a different and more
    fixable defect than being imprecise.
    """
    error = np.asarray(error, dtype=float)
    n = error.size
    if n < 3:
        return float("nan"), float("nan")
    mean = float(error.mean())
    centred = error - mean
    # The usual rule of thumb for a Bartlett bandwidth.
    lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if lag is None else lag
    var = float(np.dot(centred, centred) / n)
    for k in range(1, lag + 1):
        cov = float(np.dot(centred[k:], centred[:-k]) / n)
        var += 2.0 * (1.0 - k / (lag + 1)) * cov
    if var <= 0:
        return float("nan"), float("nan")
    stat = mean / np.sqrt(var / n)
    return float(stat), float(2.0 * (1.0 - stats.norm.cdf(abs(stat))))


# --------------------------------------------------------------------------
# serial correlation
# --------------------------------------------------------------------------


def acf_table(frame: pd.DataFrame, nlags: int = ACF_LAGS) -> pd.DataFrame:
    """ACF and PACF of the residuals, and the ACF of their squares.

    The squared-residual column is the volatility-clustering diagnostic: a
    residual series can be serially uncorrelated in level -- as a good forecast
    should be -- while its *magnitude* is strongly autocorrelated, which is what
    ARCH means.

    ``wn_band`` is the +/-1.96/sqrt(n) white-noise band. It is the right
    reference for a residual diagnostic and is what the figures draw; the
    Bartlett interval statsmodels returns widens with the estimated
    autocorrelation and would beg the question.
    """
    rows = []
    for model, scale, part in _groups(frame):
        error = part["residual"].to_numpy(dtype=float)
        n = len(error)
        values, ci = acf(error, nlags=nlags, alpha=ALPHA, fft=False,
                         result_object=False)
        partial, pci = pacf(error, nlags=nlags, alpha=ALPHA, result_object=False)
        squared = acf(error ** 2, nlags=nlags, fft=False, result_object=False)
        absolute = acf(np.abs(error), nlags=nlags, fft=False, result_object=False)
        band = float(stats.norm.ppf(1.0 - ALPHA / 2.0) / np.sqrt(n))
        for lag in range(1, nlags + 1):
            rows.append({
                "model": model, "scale": scale, "lag": lag,
                "acf": float(values[lag]),
                # statsmodels returns the interval around the estimate; centring
                # it gives the half-width, which is what a reader wants.
                "acf_ci_low": float(ci[lag, 0]), "acf_ci_high": float(ci[lag, 1]),
                "pacf": float(partial[lag]),
                "pacf_ci_low": float(pci[lag, 0]), "pacf_ci_high": float(pci[lag, 1]),
                "acf_squared": float(squared[lag]),
                "acf_absolute": float(absolute[lag]),
                "wn_band": band,
                "significant": bool(abs(float(values[lag])) > band),
            })
    return pd.DataFrame(rows)


def ljung_box_table(
    frame: pd.DataFrame, lags: Sequence[int] = LJUNG_BOX_LAGS
) -> pd.DataFrame:
    """Ljung-Box at several lags, on the residuals and on their squares.

    Run on the squared residuals this is the McLeod-Li test, the standard
    portmanteau check for ARCH effects, so the two series answer the user's
    "is it autocorrelated?" and "does its volatility cluster?" with one statistic
    family and no extra machinery.

    Several lags rather than one because the test is a joint hypothesis over
    lags 1..h: a short h misses slow structure, a long h dilutes a sharp lag-1
    effect. Reporting the grid is more honest than picking the h that suits.
    """
    lags = [int(h) for h in lags]
    rows = []
    for model, scale, part in _groups(frame):
        error = part["residual"].to_numpy(dtype=float)
        usable = [h for h in lags if h < len(error)]
        for series, label in ((error, "residual"), (error ** 2, "squared_residual")):
            table = acorr_ljungbox(series, lags=usable, return_df=True)
            for lag, row in table.iterrows():
                rows.append({
                    "model": model, "scale": scale, "series": label, "lag": int(lag),
                    "lb_stat": float(row["lb_stat"]),
                    "lb_pvalue": float(row["lb_pvalue"]),
                    "reject_5pct": bool(row["lb_pvalue"] < ALPHA),
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# conditional variance
# --------------------------------------------------------------------------


def arch_lm_table(
    frame: pd.DataFrame, lags: Sequence[int] = ARCH_LAGS
) -> pd.DataFrame:
    """Engle's ARCH-LM test at several lag orders.

    Regresses the squared residual on its own lags; a significant statistic says
    today's error magnitude is predictable from recent error magnitudes, which
    is volatility clustering. Both the LM (chi-squared) and F forms are kept:
    they agree in large samples and their disagreement in a 502-session window
    is itself worth seeing.
    """
    rows = []
    for model, scale, part in _groups(frame):
        error = part["residual"].to_numpy(dtype=float)
        for order in lags:
            order = int(order)
            # Each lag costs a row and a parameter; guard the degenerate case
            # rather than letting statsmodels raise on a short series.
            if order >= len(error) // 2:
                continue
            lm, lm_p, f_stat, f_p = het_arch(
                _unit_scale(error), nlags=order, result_object=False
            )
            rows.append({
                "model": model, "scale": scale, "lags": order,
                "lm_stat": float(lm), "lm_pvalue": float(lm_p),
                "f_stat": float(f_stat), "f_pvalue": float(f_p),
                "reject_5pct": bool(lm_p < ALPHA),
            })
    return pd.DataFrame(rows)


def heteroscedasticity_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Does the error variance depend on the size of the forecast?

    Three views of the same question, because they fail differently:

    - *Breusch-Pagan* regresses the squared residual on the forecast and tests
      for a linear trend in variance.
    - *White* adds the squared forecast, so it also catches a variance that is
      highest at both ends.
    - *tercile variance ratio* is the assumption-free version: sort the sessions
      by forecast, compare the residual variance of the busiest third against the
      quietest third, and test the ratio with an F. It cannot be fooled by a
      non-monotone pattern the way Breusch-Pagan can, and it reports an effect
      size rather than only a verdict.

    Spearman correlation of ``|residual|`` against the forecast is carried
    alongside as a rank-based direction, immune to the outliers that dominate
    the regressions.
    """
    rows = []
    for model, scale, part in _groups(frame):
        error = part["residual"].to_numpy(dtype=float)
        fitted = part["predicted"].to_numpy(dtype=float)
        # On the log scale the natural regressor is the log forecast, so that
        # both sides of the regression are in the units the model works in.
        regressor = fitted if scale == RAW else np.log(np.clip(fitted, 1.0, None))
        # Both sides centred and scaled to unit variance. White squares the
        # regressor, so an uncentred 1e9 forecast would give it a 1e18 column
        # and a rank-deficient design; the test is invariant to the transform.
        centred = (regressor - regressor.mean())
        design = np.column_stack([np.ones(len(regressor)), _unit_scale(centred)])
        scaled = _unit_scale(error)

        bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(scaled, design)
        white_lm, white_p, white_f, white_fp = het_white(scaled, design)
        ratio, f_p = tercile_variance_ratio(error, regressor)
        rho, rho_p = stats.spearmanr(np.abs(error), regressor)
        rows.append({
            "model": model, "scale": scale,
            "bp_stat": float(bp_lm), "bp_pvalue": float(bp_p),
            "white_stat": float(white_lm), "white_pvalue": float(white_p),
            "tercile_var_ratio": ratio, "tercile_pvalue": f_p,
            "spearman_abs_resid": float(rho), "spearman_pvalue": float(rho_p),
            "reject_5pct": bool(bp_p < ALPHA or white_p < ALPHA),
        })
    return pd.DataFrame(rows)


def tercile_variance_ratio(
    error: np.ndarray, ordering: np.ndarray
) -> tuple[float, float]:
    """Residual variance in the top third of ``ordering`` over the bottom third.

    A Goldfeld-Quandt test without its regression: returns the ratio and the
    two-sided p-value of an F test on it. A ratio of 4 means the model's errors
    are twice as wide, in standard deviations, on the busiest third of sessions.
    """
    error = np.asarray(error, dtype=float)
    order = np.argsort(np.asarray(ordering, dtype=float))
    third = len(error) // 3
    if third < 2:
        return float("nan"), float("nan")
    low = error[order[:third]]
    high = error[order[-third:]]
    var_low = float(low.var(ddof=1))
    var_high = float(high.var(ddof=1))
    if var_low <= 0:
        return float("nan"), float("nan")
    ratio = var_high / var_low
    df = third - 1
    # Two-sided: the variance is allowed to shrink with the forecast as well as
    # grow, and a model whose errors are widest on quiet days is just as broken.
    upper = float(stats.f.sf(ratio, df, df))
    return float(ratio), float(2.0 * min(upper, 1.0 - upper))


def variance_profile_table(frame: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Residual spread within each quintile of the forecast.

    The shape behind the Breusch-Pagan/White disagreement. Both tests answer
    "does the variance depend on the forecast?", but Breusch-Pagan can only see
    a straight line, and the dependence here is U-shaped: the models are least
    reliable on the quietest and the busiest sessions and most reliable in the
    middle. A monotone test looks straight through that; a table of bins does
    not, and it also says *how much* rather than only *whether*.
    """
    rows = []
    for model, scale, part in _groups(frame):
        error = part["residual"].to_numpy(dtype=float)
        fitted = part["predicted"].to_numpy(dtype=float)
        # Quantile bins, so every bin holds the same number of sessions and the
        # variances are comparable regardless of how the forecasts are spread.
        bins = pd.qcut(fitted, n_bins, labels=False, duplicates="drop")
        for index in range(int(bins.max()) + 1):
            mask = bins == index
            chunk = error[mask]
            rows.append({
                "model": model, "scale": scale, "quantile": index + 1,
                "n": int(mask.sum()),
                "forecast_low": float(fitted[mask].min()),
                "forecast_high": float(fitted[mask].max()),
                "mean": float(chunk.mean()),
                "sd": float(chunk.std(ddof=1)),
                "mae": float(np.abs(chunk).mean()),
            })
    frame_out = pd.DataFrame(rows)
    # Each bin's spread against the model's own overall spread, so the column
    # reads the same way for every model and both scales.
    overall = frame_out.groupby(["model", "scale"])["sd"].transform("mean")
    frame_out["sd_vs_average"] = frame_out["sd"] / overall
    return frame_out


# --------------------------------------------------------------------------
# distribution
# --------------------------------------------------------------------------


def normality_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Four normality tests per residual series.

    They are kept together because they weight the distribution differently:
    Jarque-Bera is driven by skew and kurtosis, so it is the tail test;
    Shapiro-Wilk is the most powerful general alternative at this sample size;
    D'Agostino's K-squared is the omnibus moment test; Anderson-Darling weights
    the tails more heavily than Kolmogorov-Smirnov would.

    Normality is not required for any claim the project makes -- the forecasts
    are point forecasts scored by squared error. It matters for what comes
    *next*: a prediction interval built on a Gaussian assumption will be too
    narrow if these reject, which they generally do.
    """
    rows = []
    for model, scale, part in _groups(frame):
        error = part["standardised"].to_numpy(dtype=float)
        jb_stat, jb_p = stats.jarque_bera(error)
        sw_stat, sw_p = stats.shapiro(error)
        k2_stat, k2_p = stats.normaltest(error)
        ad = stats.anderson(error, "norm", method="interpolate")
        rows.append({
            "model": model, "scale": scale,
            "jarque_bera": float(jb_stat), "jb_pvalue": float(jb_p),
            "shapiro_wilk": float(sw_stat), "sw_pvalue": float(sw_p),
            "dagostino_k2": float(k2_stat), "k2_pvalue": float(k2_p),
            "anderson_darling": float(ad.statistic), "ad_pvalue": float(ad.pvalue),
            "reject_5pct": bool(jb_p < ALPHA),
        })
    return pd.DataFrame(rows)


def stationarity_table(frame: pd.DataFrame) -> pd.DataFrame:
    """ADF and KPSS on the residuals, which test opposite null hypotheses.

    ADF's null is a unit root, KPSS's null is stationarity, so a clean residual
    series rejects ADF and fails to reject KPSS. Reporting one without the other
    invites reading "failed to reject" as evidence, which it is not.

    A residual series with a unit root would mean the model is missing the level
    of the series entirely -- a much deeper failure than autocorrelation.
    """
    rows = []
    for model, scale, part in _groups(frame):
        error = part["residual"].to_numpy(dtype=float)
        scaled = _unit_scale(error)
        adf_stat, adf_p = adfuller(scaled, autolag="AIC", result_object=False)[:2]
        # KPSS warns when the statistic falls outside its lookup table, which
        # is normal for a decisive result; the p-value is then a bound.
        kpss_stat, kpss_p = kpss(scaled, regression="c", nlags="auto",
                                 result_object=False)[:2]
        rows.append({
            "model": model, "scale": scale,
            "adf_stat": float(adf_stat), "adf_pvalue": float(adf_p),
            "kpss_stat": float(kpss_stat), "kpss_pvalue": float(kpss_p),
            # The verdict both tests agree on, which is the only one worth acting on.
            "stationary": bool(adf_p < ALPHA and kpss_p > ALPHA),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# structure the tests above cannot see
# --------------------------------------------------------------------------


def by_year_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Residual mean, spread and worst miss within each calendar year.

    A portmanteau test pools the whole window. If a model was unbiased in 2017
    and badly biased in 2018, every test above can still pass.
    """
    rows = []
    for model, scale, part in _groups(frame):
        for year, chunk in part.groupby(part[DATE].dt.year):
            error = chunk["residual"].to_numpy(dtype=float)
            stat, pvalue = bias_test(error)
            rows.append({
                "model": model, "scale": scale, "year": int(year), "n": len(error),
                "mean": float(error.mean()), "sd": float(error.std(ddof=1)),
                "mae": float(np.abs(error).mean()),
                "t_mean_hac": stat, "p_mean_hac": pvalue,
                "max_abs": float(np.abs(error).max()),
            })
    return pd.DataFrame(rows)


def extremes_table(frame: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The ``n`` worst misses per model, on the log scale, with their dates.

    Named days are how a reader checks whether the tail is a model defect or an
    event nobody could have forecast from yesterday's data.
    """
    rows = []
    for model, scale, part in _groups(frame):
        if scale != LOG:
            continue
        worst = part.reindex(part["residual"].abs().sort_values(ascending=False).index)
        for rank, row in enumerate(worst.head(n).itertuples(), start=1):
            rows.append({
                "model": model, "rank": rank,
                DATE: row.target_date.date().isoformat(),
                "actual": float(row.actual), "predicted": float(row.predicted),
                "log_residual": float(row.residual),
                # The log error read as the percentage miss it represents.
                "pct_error": float((np.exp(row.residual) - 1.0) * 100.0),
            })
    return pd.DataFrame(rows)


def verdict_table(
    summary: pd.DataFrame, ljung_box: pd.DataFrame, arch: pd.DataFrame,
    hetero: pd.DataFrame, normality: pd.DataFrame,
) -> pd.DataFrame:
    """One row per model and scale: which diagnostics pass and which fail.

    The tables above carry the statistics; this one carries the reading. Each
    column is a plain-language property that holds when the corresponding test
    fails to reject at 5%, so ``True`` is always the well-behaved answer.
    """
    keys = ["model", "scale"]
    # Sorted, because every lookup below is a partial key on a two-level index
    # and pandas otherwise falls back to a scan and warns about it.
    def indexed_by_keys(table: pd.DataFrame) -> pd.DataFrame:
        return table.set_index(keys).sort_index()

    lb = indexed_by_keys(ljung_box[ljung_box["series"] == "residual"])
    mcleod = indexed_by_keys(ljung_box[ljung_box["series"] == "squared_residual"])
    indexed = {"arch": indexed_by_keys(arch), "hetero": indexed_by_keys(hetero),
               "normality": indexed_by_keys(normality)}
    frame = summary[[*keys, "mean", "sd", "excess_kurtosis"]].copy()
    index = frame.set_index(keys).index

    def rejects(table: pd.DataFrame, key) -> int:
        """How many of a test's lag grid reject, as a plain count."""
        flags = table.loc[key, "reject_5pct"]
        return int(np.atleast_1d(np.asarray(flags)).sum())

    def grid(table: pd.DataFrame, key) -> int:
        return int(np.atleast_1d(np.asarray(table.loc[key, "reject_5pct"])).size)

    frame["unbiased"] = (summary["p_mean_hac"] >= ALPHA).to_numpy()
    # Counted, not just flagged. Every model fails most of these -- which is the
    # honest finding for daily financial forecast errors -- so a bare boolean
    # would make a model that rejects at one lag look like one that rejects at
    # every lag. The count is what separates them.
    frame["lb_rejects"] = [rejects(lb, k) for k in index]
    frame["lb_lags"] = [grid(lb, k) for k in index]
    frame["mcleod_rejects"] = [rejects(mcleod, k) for k in index]
    frame["arch_rejects"] = [rejects(indexed["arch"], k) for k in index]
    frame["arch_orders"] = [grid(indexed["arch"], k) for k in index]
    frame["uncorrelated"] = frame["lb_rejects"].eq(0).to_numpy()
    frame["no_arch"] = frame["arch_rejects"].eq(0).to_numpy()
    frame["no_volatility_clustering"] = frame["mcleod_rejects"].eq(0).to_numpy()
    frame["homoscedastic"] = [
        not bool(indexed["hetero"].loc[k, "reject_5pct"]) for k in index
    ]
    frame["normal"] = [
        not bool(indexed["normality"].loc[k, "reject_5pct"]) for k in index
    ]
    checks = ["unbiased", "uncorrelated", "no_arch",
              "no_volatility_clustering", "homoscedastic", "normal"]
    frame["n_passed"] = frame[checks].sum(axis=1)
    frame["n_checks"] = len(checks)
    return frame.reset_index(drop=True)
