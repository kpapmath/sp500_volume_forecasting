"""Residual diagnostic tests.

Two kinds of check run here. Most tests build a residual series with a known
defect -- white noise, an AR(1), a GARCH-like series, a fan -- and assert that
the test meant to catch it does, and that the tests meant to ignore it do. That
is the only way to know a diagnostic is wired up correctly: a p-value computed
from the wrong column still looks like a p-value.

The rest check the plumbing: shapes, keys, and the invariants the tables promise.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tools.sm_exceptions import InterpolationWarning

from volume_forecast import residuals

N = 400


def predictions_from(
    errors: dict[str, np.ndarray], seed: int = 0, spread: float = 1.0
) -> pd.DataFrame:
    """A predictions table whose log residuals are exactly ``errors``.

    Built backwards from the errors so a test can specify the defect it wants
    and know the diagnostic is seeing precisely that.

    ``spread`` is the dispersion of the realised series, and it is deliberately
    wide. Because every forecast here is ``actual * exp(-error)``, the regressor
    the heteroscedasticity tests use is mechanically correlated with the error
    -- an artefact of building the table backwards, not a property of any model.
    The wider the realised series, the more that artefact is diluted: at a
    spread of 0.3 the correlation is -0.36 and White rejects a clean series, at
    1.0 it is -0.14 and it does not.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=N)
    log_actual = np.log(1e9) + rng.normal(0.0, spread, N)
    frame = pd.DataFrame({residuals.DATE: dates, residuals.ACTUAL: np.exp(log_actual)})
    for name, error in errors.items():
        frame[name] = np.exp(log_actual - np.asarray(error, dtype=float))
    return frame


def white_noise(seed: int = 55, sd: float = 0.1) -> np.ndarray:
    """A draw that genuinely looks like noise, not merely one that is iid.

    The default seed is chosen, and guarded by ``TestTheFixturesThemselves``: a
    400-point Gaussian sample can easily land 2 standard errors off zero or
    carry a 3-sigma lag-1 autocorrelation, and such a draw would make the
    diagnostics below reject exactly as they are supposed to. Every "white noise
    does not reject" test would then fail for a correct implementation.
    """
    return np.random.default_rng(seed).normal(0.0, sd, N)


def ar1(rho: float = 0.6, seed: int = 2, sd: float = 0.1) -> np.ndarray:
    """A series with strong serial correlation in level."""
    shocks = np.random.default_rng(seed).normal(0.0, sd, N)
    out = np.empty(N)
    out[0] = shocks[0]
    for i in range(1, N):
        out[i] = rho * out[i - 1] + shocks[i]
    return out


def arch(seed: int = 0, omega: float = 0.01, alpha: float = 0.6) -> np.ndarray:
    """Uncorrelated in level, strongly autocorrelated in magnitude.

    ``alpha`` is kept at 0.6 rather than pushed towards 1. An ARCH(1) needs
    ``3 * alpha^2 < 1`` for a finite fourth moment, and beyond that the sample
    autocorrelations are driven by a handful of enormous draws -- which makes
    the series look serially correlated in level too, and the fixture stops
    isolating the defect it is supposed to isolate.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(N)
    variance = omega / (1.0 - alpha)
    for i in range(N):
        out[i] = rng.normal(0.0, np.sqrt(variance))
        variance = omega + alpha * out[i] ** 2
    return out


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return residuals.residual_frame(predictions_from({
        "clean": white_noise(), "correlated": ar1(), "clustered": arch(),
    }))


@pytest.fixture(scope="module")
def log_only(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["scale"] == residuals.LOG]


@pytest.fixture(autouse=True)
def quiet_kpss():
    """KPSS warns when its statistic leaves the lookup table; that is expected."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        yield


class TestTheFixturesThemselves:
    """The planted series must have the defects the tests below assume.

    Without this, a diagnostic that silently stopped working would still look
    correct: "white noise does not reject" passes trivially if the test never
    checks that the series really is white noise.
    """

    def test_the_white_noise_draw_looks_like_white_noise(self):
        error = white_noise()
        t_stat = abs(error.mean()) / (error.std(ddof=1) / np.sqrt(N))
        assert t_stat < 1.0
        correlations = [
            abs(np.corrcoef(error[:-k], error[k:])[0, 1]) for k in range(1, 21)
        ]
        assert max(correlations) < 1.96 / np.sqrt(N)

    def test_the_ar1_draw_really_is_correlated(self):
        error = ar1()
        assert np.corrcoef(error[:-1], error[1:])[0, 1] > 0.4

    def test_the_arch_draw_is_uncorrelated_but_clusters(self):
        error = arch()
        level = abs(np.corrcoef(error[:-1], error[1:])[0, 1])
        magnitude = np.corrcoef(error[:-1] ** 2, error[1:] ** 2)[0, 1]
        assert level < 1.96 / np.sqrt(N)
        assert magnitude > 0.2


class TestResiduals:
    def test_raw_is_the_plain_difference(self):
        assert residuals.residuals([10.0, 20.0], [4.0, 5.0]) == pytest.approx([6.0, 15.0])

    def test_log_is_a_ratio(self):
        out = residuals.residuals([100.0], [50.0], residuals.LOG)
        assert out == pytest.approx([np.log(2.0)])

    def test_a_log_residual_reads_as_a_percentage_miss(self):
        # +0.10 log points is the model under-forecasting by about 10.5%.
        out = float(residuals.residuals([110.0], [100.0], residuals.LOG)[0])
        assert (np.exp(out) - 1.0) == pytest.approx(0.10)

    def test_a_non_positive_forecast_does_not_produce_a_nan(self):
        assert np.isfinite(residuals.residuals([100.0], [0.0], residuals.LOG)).all()

    def test_an_unknown_scale_is_rejected(self):
        with pytest.raises(ValueError, match="scale must be one of"):
            residuals.residuals([1.0], [1.0], "percent")


class TestResidualFrame:
    def test_one_row_per_session_model_and_scale(self, frame):
        assert len(frame) == N * 3 * len(residuals.SCALES)

    def test_it_carries_both_scales(self, frame):
        assert set(frame["scale"]) == set(residuals.SCALES)

    def test_the_models_come_from_the_prediction_columns(self, frame):
        assert set(frame["model"]) == {"clean", "correlated", "clustered"}

    def test_standardised_residuals_have_unit_variance(self, log_only):
        for _, part in log_only.groupby("model"):
            assert part["standardised"].std(ddof=1) == pytest.approx(1.0)

    def test_the_planted_error_is_what_the_frame_holds(self):
        planted = white_noise(seed=7)
        frame = residuals.residual_frame(predictions_from({"m": planted}))
        got = frame[(frame["model"] == "m") & (frame["scale"] == residuals.LOG)]
        assert got["residual"].to_numpy() == pytest.approx(planted, abs=1e-9)

    def test_a_model_subset_is_honoured(self, ):
        frame = residuals.residual_frame(
            predictions_from({"a": white_noise(), "b": white_noise(2)}), models=["b"]
        )
        assert set(frame["model"]) == {"b"}


class TestSummary:
    def test_one_row_per_model_and_scale(self, frame):
        assert len(residuals.summary_table(frame)) == 3 * len(residuals.SCALES)

    def test_white_noise_is_reported_as_unbiased(self, frame):
        table = residuals.summary_table(frame).set_index(["model", "scale"])
        row = table.loc[("clean", residuals.LOG)]
        assert row["p_mean_hac"] > 0.05

    def test_a_constant_offset_is_caught_as_bias(self):
        # A model that is 5% low every single session.
        frame = residuals.residual_frame(predictions_from({"biased": white_noise() + 0.05}))
        table = residuals.summary_table(frame).set_index(["model", "scale"])
        row = table.loc[("biased", residuals.LOG)]
        assert row["mean"] == pytest.approx(0.05, abs=0.02)
        assert row["p_mean_hac"] < 0.05

    def test_durbin_watson_is_near_two_for_white_noise(self, frame):
        table = residuals.summary_table(frame).set_index(["model", "scale"])
        row = table.loc[("clean", residuals.LOG)]
        assert row["durbin_watson"] == pytest.approx(2.0, abs=0.25)

    def test_durbin_watson_falls_when_the_series_is_correlated(self, frame):
        table = residuals.summary_table(frame).set_index(["model", "scale"])
        assert table.loc[("correlated", residuals.LOG), "durbin_watson"] < 1.2

    def test_acf1_recovers_the_planted_coefficient(self, frame):
        table = residuals.summary_table(frame).set_index(["model", "scale"])
        assert table.loc[("correlated", residuals.LOG), "acf1"] == pytest.approx(0.6, abs=0.12)


class TestBiasTest:
    def test_a_zero_mean_series_does_not_reject(self):
        stat, pvalue = residuals.bias_test(white_noise())
        assert pvalue > 0.05
        assert abs(stat) < 2.0

    def test_a_shifted_series_rejects(self):
        assert residuals.bias_test(white_noise() + 0.05)[1] < 0.05

    def test_a_series_too_short_to_test_returns_nan(self):
        assert np.isnan(residuals.bias_test(np.array([1.0, 2.0]))[0])

    def test_autocorrelation_widens_the_interval(self):
        # The point of the HAC correction: the same mean, but errors that
        # arrive in runs carry less information, so the statistic must shrink.
        series = ar1(rho=0.8) + 0.03
        naive = float(series.mean() / (series.std(ddof=1) / np.sqrt(len(series))))
        assert abs(residuals.bias_test(series)[0]) < abs(naive)


class TestAcfTable:
    def test_one_row_per_lag_model_and_scale(self, frame):
        table = residuals.acf_table(frame, nlags=10)
        assert len(table) == 10 * 3 * len(residuals.SCALES)

    def test_the_band_narrows_with_the_sample(self, frame):
        band = float(residuals.acf_table(frame, nlags=5)["wn_band"].iloc[0])
        assert band == pytest.approx(1.959964 / np.sqrt(N), rel=1e-3)

    def test_white_noise_mostly_stays_inside_the_band(self, frame):
        table = residuals.acf_table(frame, nlags=20)
        clean = table[(table["model"] == "clean") & (table["scale"] == residuals.LOG)]
        assert clean["significant"].sum() <= 2

    def test_a_correlated_series_breaks_the_band_at_lag_one(self, frame):
        table = residuals.acf_table(frame, nlags=20).set_index(["model", "scale", "lag"])
        assert bool(table.loc[("correlated", residuals.LOG, 1), "significant"])

    def test_the_squared_acf_sees_clustering_the_plain_acf_misses(self, frame):
        table = residuals.acf_table(frame, nlags=10)
        row = table[(table["model"] == "clustered") & (table["scale"] == residuals.LOG)
                    & (table["lag"] == 1)].iloc[0]
        # An ARCH series is uncorrelated in level and correlated in magnitude,
        # which is exactly the pair of numbers that distinguishes the two.
        assert abs(row["acf"]) < row["wn_band"] * 2.0
        assert row["acf_squared"] > row["wn_band"]


class TestLjungBox:
    def test_both_series_are_tested_at_every_lag(self, frame):
        table = residuals.ljung_box_table(frame, lags=(1, 5))
        assert len(table) == 2 * 2 * 3 * len(residuals.SCALES)
        assert set(table["series"]) == {"residual", "squared_residual"}

    def test_white_noise_does_not_reject(self, frame):
        table = residuals.ljung_box_table(frame)
        clean = table[(table["model"] == "clean") & (table["scale"] == residuals.LOG)
                      & (table["series"] == "residual")]
        assert not clean["reject_5pct"].any()

    def test_a_correlated_series_rejects_everywhere(self, frame):
        table = residuals.ljung_box_table(frame)
        bad = table[(table["model"] == "correlated") & (table["scale"] == residuals.LOG)
                    & (table["series"] == "residual")]
        assert bad["reject_5pct"].all()

    def test_mcleod_li_catches_clustering_while_the_level_test_does_not(self, frame):
        table = residuals.ljung_box_table(frame).set_index(
            ["model", "scale", "series", "lag"]
        )
        assert bool(table.loc[("clustered", residuals.LOG, "squared_residual", 10),
                              "reject_5pct"])
        assert not bool(table.loc[("clustered", residuals.LOG, "residual", 10), "reject_5pct"])

    def test_lags_beyond_the_sample_are_dropped(self):
        frame = residuals.residual_frame(predictions_from({"m": white_noise()}))
        table = residuals.ljung_box_table(frame, lags=(5, 10_000))
        assert set(table["lag"]) == {5}


class TestArchLm:
    def test_one_row_per_lag_order(self, frame):
        assert len(residuals.arch_lm_table(frame, lags=(1, 5))) == 2 * 3 * len(residuals.SCALES)

    def test_white_noise_does_not_reject(self, frame):
        table = residuals.arch_lm_table(frame)
        clean = table[(table["model"] == "clean") & (table["scale"] == residuals.LOG)]
        assert not clean["reject_5pct"].any()

    def test_an_arch_series_rejects(self, frame):
        table = residuals.arch_lm_table(frame)
        bad = table[(table["model"] == "clustered") & (table["scale"] == residuals.LOG)]
        assert bad["reject_5pct"].all()

    def test_the_statistic_is_invariant_to_the_scale_of_the_residual(self):
        """The guarantee that makes `_unit_scale` safe.

        Scaling every share count by a million scales the raw residuals by a
        million and their squares by 1e12 -- which is what made the design
        matrix rank-deficient before the residuals were standardised. The
        verdict has to be identical either way.
        """
        rng = np.random.default_rng(11)
        dates = pd.bdate_range("2017-01-02", periods=N)
        actual = 1e9 * np.exp(rng.normal(0.0, 0.2, N))
        predicted = actual * np.exp(rng.normal(0.0, 0.1, N))
        small = pd.DataFrame({residuals.DATE: dates, residuals.ACTUAL: actual, "m": predicted})
        big = pd.DataFrame(
            {residuals.DATE: dates, residuals.ACTUAL: actual * 1e6, "m": predicted * 1e6}
        )

        def statistic(table: pd.DataFrame) -> float:
            rows = residuals.arch_lm_table(residuals.residual_frame(table), lags=(5,))
            return float(rows[rows["scale"] == residuals.RAW]["lm_stat"].iloc[0])

        assert statistic(small) == pytest.approx(statistic(big), rel=1e-6)

    def test_an_order_too_large_for_the_sample_is_skipped(self):
        frame = residuals.residual_frame(predictions_from({"m": white_noise()}))
        assert residuals.arch_lm_table(frame, lags=(10_000,)).empty


class TestHeteroscedasticity:
    def test_one_row_per_model_and_scale(self, frame):
        assert len(residuals.heteroscedasticity_table(frame)) == 3 * len(residuals.SCALES)

    def test_a_constant_variance_series_does_not_reject(self, frame):
        table = residuals.heteroscedasticity_table(frame).set_index(["model", "scale"])
        assert table.loc[("clean", residuals.LOG), "bp_pvalue"] > 0.05

    def test_a_fan_is_caught(self):
        # Errors that widen monotonically with the forecast: the textbook case
        # Breusch-Pagan exists for.
        rng = np.random.default_rng(5)
        level = np.linspace(0.0, 1.0, N)
        frame = residuals.residual_frame(
            predictions_from({"fan": rng.normal(0, 0.05 + level)}, spread=0.05)
        )
        row = residuals.heteroscedasticity_table(frame).set_index(["model", "scale"])
        assert row.loc[("fan", residuals.LOG), "reject_5pct"]

    def test_the_tercile_ratio_is_one_for_constant_variance(self, frame):
        table = residuals.heteroscedasticity_table(frame).set_index(["model", "scale"])
        assert table.loc[("clean", residuals.LOG), "tercile_var_ratio"] == pytest.approx(
            1.0, abs=0.6
        )


class TestTercileVarianceRatio:
    def test_a_doubled_spread_shows_up_as_a_ratio_of_four(self):
        rng = np.random.default_rng(6)
        ordering = np.arange(900, dtype=float)
        error = np.where(ordering < 300, rng.normal(0, 1, 900), rng.normal(0, 2, 900))
        ratio, pvalue = residuals.tercile_variance_ratio(error, ordering)
        assert ratio == pytest.approx(4.0, rel=0.35)
        assert pvalue < 0.01

    def test_constant_variance_gives_a_ratio_near_one(self):
        error = np.random.default_rng(7).normal(0, 1, 900)
        ratio, pvalue = residuals.tercile_variance_ratio(error, np.arange(900, dtype=float))
        assert ratio == pytest.approx(1.0, abs=0.3)
        assert pvalue > 0.05

    def test_a_series_too_short_to_split_returns_nan(self):
        assert np.isnan(residuals.tercile_variance_ratio(np.zeros(3), np.arange(3.0))[0])

    def test_it_is_two_sided(self):
        # A variance that *shrinks* with the forecast is just as much a defect.
        rng = np.random.default_rng(8)
        ordering = np.arange(900, dtype=float)
        error = np.where(ordering < 600, rng.normal(0, 3, 900), rng.normal(0, 1, 900))
        ratio, pvalue = residuals.tercile_variance_ratio(error, ordering)
        assert ratio < 1.0
        assert pvalue < 0.01


class TestVarianceProfile:
    def test_one_row_per_bin_model_and_scale(self, frame):
        table = residuals.variance_profile_table(frame, n_bins=5)
        assert len(table) == 5 * 3 * len(residuals.SCALES)

    def test_the_bins_hold_roughly_equal_counts(self, frame):
        counts = residuals.variance_profile_table(frame)["n"].to_numpy()
        assert counts.max() - counts.min() <= 2

    def test_sd_against_the_average_is_centred_on_one(self, frame):
        profile = residuals.variance_profile_table(frame)
        for _, part in profile.groupby(["model", "scale"]):
            assert part["sd_vs_average"].mean() == pytest.approx(1.0)

    def test_a_fan_shows_a_rising_profile(self):
        rng = np.random.default_rng(9)
        # The forecast and the error width rise together, so the bins must too.
        dates = pd.bdate_range("2017-01-02", periods=N)
        level = np.linspace(0.0, 2.0, N)
        actual = np.exp(np.log(1e9) + level)
        predicted = np.exp(np.log(actual) - rng.normal(0, 0.02 + level / 10.0))
        frame = residuals.residual_frame(pd.DataFrame(
            {residuals.DATE: dates, residuals.ACTUAL: actual, "fan": predicted}
        ))
        profile = residuals.variance_profile_table(frame)
        profile = profile[profile["scale"] == residuals.LOG].sort_values("quantile")
        assert profile["sd"].iloc[-1] > profile["sd"].iloc[0] * 2.0


class TestNormality:
    def test_gaussian_errors_are_not_rejected(self, frame):
        table = residuals.normality_table(frame).set_index(["model", "scale"])
        assert not bool(table.loc[("clean", residuals.LOG), "reject_5pct"])

    def test_every_test_reports_a_p_value(self, frame):
        table = residuals.normality_table(frame)
        for column in ("jb_pvalue", "sw_pvalue", "k2_pvalue", "ad_pvalue"):
            assert table[column].between(0.0, 1.0).all(), column

    def test_a_fat_tailed_series_is_rejected(self):
        heavy = np.random.default_rng(10).standard_t(2.5, N)
        frame = residuals.residual_frame(predictions_from({"heavy": heavy * 0.05}))
        table = residuals.normality_table(frame).set_index(["model", "scale"])
        assert bool(table.loc[("heavy", residuals.LOG), "reject_5pct"])
        assert table.loc[("heavy", residuals.LOG), "sw_pvalue"] < 0.05


class TestStationarity:
    def test_white_noise_is_stationary_on_both_tests(self, frame):
        table = residuals.stationarity_table(frame).set_index(["model", "scale"])
        assert bool(table.loc[("clean", residuals.LOG), "stationary"])

    def test_a_random_walk_is_not(self):
        walk = np.cumsum(np.random.default_rng(12).normal(0, 0.02, N))
        frame = residuals.residual_frame(predictions_from({"walk": walk}))
        table = residuals.stationarity_table(frame).set_index(["model", "scale"])
        assert not bool(table.loc[("walk", residuals.LOG), "stationary"])
        assert table.loc[("walk", residuals.LOG), "adf_pvalue"] > 0.05


class TestByYear:
    def test_it_splits_the_window(self, frame):
        table = residuals.by_year_table(frame)
        assert set(table["year"]) == {2017, 2018}

    def test_the_counts_add_back_to_the_whole(self, frame):
        table = residuals.by_year_table(frame)
        one = table[(table["model"] == "clean") & (table["scale"] == residuals.LOG)]
        assert one["n"].sum() == N

    def test_a_bias_confined_to_one_year_is_visible(self):
        dates = pd.bdate_range("2017-01-02", periods=N)
        error = white_noise(seed=13)
        error[dates.year == 2018] += 0.20
        frame = residuals.residual_frame(predictions_from({"drifting": error}))
        table = residuals.by_year_table(frame).set_index(["model", "scale", "year"])
        assert table.loc[("drifting", residuals.LOG, 2017), "p_mean_hac"] > 0.05
        assert table.loc[("drifting", residuals.LOG, 2018), "p_mean_hac"] < 0.05


class TestExtremes:
    def test_it_reports_the_requested_number_per_model(self, frame):
        table = residuals.extremes_table(frame, n=4)
        assert len(table) == 4 * 3

    def test_only_the_log_scale_is_listed(self, frame):
        # Two scales would list every session twice under different units.
        assert "scale" not in residuals.extremes_table(frame).columns

    def test_the_largest_miss_comes_first(self, frame, log_only):
        table = residuals.extremes_table(frame, n=3)
        one = table[table["model"] == "clean"]
        assert one["rank"].tolist() == [1, 2, 3]
        biggest = log_only.loc[log_only["model"] == "clean", "residual"].abs().max()
        assert abs(one["log_residual"].iloc[0]) == pytest.approx(biggest)

    def test_the_percentage_error_matches_the_log_residual(self, frame):
        row = residuals.extremes_table(frame, n=1).iloc[0]
        assert row["pct_error"] == pytest.approx(
            (np.exp(row["log_residual"]) - 1.0) * 100.0
        )


class TestVerdicts:
    @pytest.fixture(scope="class")
    def verdicts(self, frame) -> pd.DataFrame:
        return residuals.verdict_table(
            residuals.summary_table(frame), residuals.ljung_box_table(frame),
            residuals.arch_lm_table(frame), residuals.heteroscedasticity_table(frame),
            residuals.normality_table(frame),
        )

    def test_one_row_per_model_and_scale(self, verdicts):
        assert len(verdicts) == 3 * len(residuals.SCALES)

    def test_a_clean_series_passes_everything(self, verdicts):
        row = verdicts.set_index(["model", "scale"]).loc[("clean", residuals.LOG)]
        assert row["n_passed"] == row["n_checks"]

    def test_a_correlated_series_fails_the_autocorrelation_check(self, verdicts):
        row = verdicts.set_index(["model", "scale"]).loc[("correlated", residuals.LOG)]
        assert not row["uncorrelated"]
        assert row["lb_rejects"] == row["lb_lags"]

    def test_a_clustered_series_fails_arch_but_not_autocorrelation(self, verdicts):
        row = verdicts.set_index(["model", "scale"]).loc[("clustered", residuals.LOG)]
        assert row["uncorrelated"]
        assert not row["no_arch"]
        assert not row["no_volatility_clustering"]

    def test_the_counts_never_exceed_the_grid(self, verdicts):
        assert (verdicts["lb_rejects"] <= verdicts["lb_lags"]).all()
        assert (verdicts["arch_rejects"] <= verdicts["arch_orders"]).all()

    def test_every_check_is_a_property_worth_having(self, verdicts):
        # `n_passed` must count the True values, so that a higher number is
        # always the better-behaved model.
        checks = ["unbiased", "uncorrelated", "no_arch",
                  "no_volatility_clustering", "homoscedastic", "normal"]
        assert (verdicts[checks].sum(axis=1) == verdicts["n_passed"]).all()
