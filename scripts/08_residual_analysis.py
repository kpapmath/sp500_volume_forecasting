#!/usr/bin/env python3
"""Stage 6: residual diagnostics for every model on the test period.

Stage 4 says how big the errors are. This stage asks whether what is left over
looks like noise, which is a different and less flattering question. A forecast
that has extracted everything available leaves residuals that are unbiased,
serially uncorrelated, of constant variance and free of structure; anything else
is signal the model did not take.

Seven families of test, all of them on the 2017-2018 forecasts stage 4 wrote and
none of them refitting anything:

1. descriptives   - mean, spread, skew, kurtosis, and a HAC t-test of whether
                    the average error is distinguishable from zero.
2. ACF / PACF     - out to lag 40, against the white-noise band, plus the
                    autocorrelation of the squared and absolute residuals.
3. Ljung-Box      - the portmanteau version of the same question at six lags,
                    and on the squared residuals, where it is McLeod-Li.
4. ARCH-LM        - Engle's test for conditional heteroscedasticity at four
                    lag orders.
5. heteroscedasticity - Breusch-Pagan, White and a tercile variance ratio, plus
                    the per-quintile spread that shows their disagreement.
6. distribution   - four normality tests, and ADF/KPSS for stationarity.
7. structure      - residuals by calendar year, and the worst individual misses.

Everything is reported on both the raw and the log scale; `residuals.py`
explains why the two disagree and which question each one answers.
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statsmodels.tools.sm_exceptions import InterpolationWarning  # noqa: E402

from volume_forecast import cli, plots, residuals, results  # noqa: E402

log = logging.getLogger("residuals")

REPORT_SCALE = residuals.LOG


def load_predictions(tables: Path) -> pd.DataFrame:
    """Stage 4's per-session forecasts, which are this stage's only input."""
    path = tables / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run the pipeline (make test) before this stage"
        )
    return pd.read_csv(path, parse_dates=[residuals.DATE])


def main() -> int:
    """Write the residual tables and render the diagnostic figures."""
    args = cli.base_parser(
        "Residual diagnostics for every model on the 2017-2018 test period."
    ).parse_args()
    cfg = cli.setup(args)
    tables = cli.tables_dir(cfg)
    out = cli.plots_dir(cfg)

    predictions = load_predictions(tables)
    frame = residuals.residual_frame(predictions)
    models = residuals.model_columns(predictions)
    log.info("residuals for %d models x %d sessions on %d scales",
             len(models), len(predictions), len(residuals.SCALES))

    # KPSS warns whenever its statistic falls outside the lookup table, which is
    # what a decisive result looks like; the p-value it returns is then a bound,
    # and `stationarity_table` reports it as one. Silenced here rather than in
    # the module so a caller running the tests directly still sees it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        summary = residuals.summary_table(frame)
        acf = residuals.acf_table(frame)
        ljung_box = residuals.ljung_box_table(frame)
        arch = residuals.arch_lm_table(frame)
        hetero = residuals.heteroscedasticity_table(frame)
        profile = residuals.variance_profile_table(frame)
        normality = residuals.normality_table(frame)
        stationarity = residuals.stationarity_table(frame)
        by_year = residuals.by_year_table(frame)
        extremes = residuals.extremes_table(frame)
    verdicts = residuals.verdict_table(summary, ljung_box, arch, hetero, normality)

    # The per-session errors themselves, so the tables below can be rederived
    # and so a reader can plot anything this stage did not think of.
    results.write(tables, "residuals.csv", frame)
    results.write(tables, "residual_summary.csv", summary)
    results.write(tables, "residual_acf.csv", acf)
    results.write(tables, "residual_ljung_box.csv", ljung_box)
    results.write(tables, "residual_arch_lm.csv", arch)
    results.write(tables, "residual_heteroscedasticity.csv", hetero)
    results.write(tables, "residual_variance_profile.csv", profile)
    results.write(tables, "residual_normality.csv", normality)
    results.write(tables, "residual_stationarity.csv", stationarity)
    results.write(tables, "residual_by_year.csv", by_year)
    results.write(tables, "residual_extremes.csv", extremes)
    results.write(tables, "residual_verdicts.csv", verdicts)

    for row in verdicts[verdicts["scale"] == REPORT_SCALE].itertuples():
        log.info("%-16s unbiased=%-5s LB rejects %d/%d  ARCH rejects %d/%d  "
                 "passes %d/%d", row.model, row.unbiased, row.lb_rejects,
                 row.lb_lags, row.arch_rejects, row.arch_orders,
                 row.n_passed, row.n_checks)

    # -- figures ------------------------------------------------------------
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plots.apply_style()
    scoreboard = {"summary": summary, "ljung_box": ljung_box, "arch": arch,
                  "hetero": hetero, "normality": normality}
    figures = {
        "18_residual_distribution": lambda: plots.residual_distribution(
            frame, summary, scale=REPORT_SCALE
        ),
        "19_residual_qq": lambda: plots.residual_qq(frame, scale=REPORT_SCALE),
        "20_residual_acf": lambda: plots.residual_acf(acf, scale=REPORT_SCALE),
        "21_residual_volatility_clustering": (
            lambda: plots.residual_volatility_clustering(
                acf, frame, scale=REPORT_SCALE
            )
        ),
        "22_residual_heteroscedasticity": lambda: plots.residual_heteroscedasticity(
            frame, profile, scale=REPORT_SCALE
        ),
        "23_residual_scoreboard": lambda: plots.residual_scoreboard(
            scoreboard, scale=REPORT_SCALE
        ),
    }
    root = cli.resolve(cfg["paths"]["results"]).parent
    for name, build in figures.items():
        path = plots.save(build(), out / f"{name}.png")
        log.info("wrote %s", path.relative_to(root))

    # No filename list, so the index keeps whatever the other stages rendered.
    plots.write_index(out)
    log.info("wrote 12 residual tables to %s and %d figures to %s",
             tables, len(figures), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
