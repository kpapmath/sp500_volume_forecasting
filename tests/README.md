# Unit tests

1,146 collected tests over the `volume_forecast` package and the pipeline scripts. They run
on synthetic data — the CSVs in `data/` are never read — so the suite is fast,
deterministic, and works on a clean checkout. The one exception is
`test_plots.py`, which reads the generated tables in `results/tables` and skips
itself when they are not there.

```bash
make setup-dev     # venv + requirements-dev.txt (pytest, ruff)
make unit          # everything except the Ray cluster test
make unit-all      # including it
make lint          # ruff over src, scripts and tests
```

Ray, Optuna and MLflow are optional (`requirements-tune.txt`). The tests that
need them skip themselves when they are absent, so `make unit` is green on a
plain `make setup` environment too.

## Fixtures

`conftest.py` builds a miniature market: real NYSE sessions from
`pandas_market_calendars`, a random-walk price path, and an AR(1) log-volume
series. Holiday gaps, half days and expiry Fridays are therefore genuine, and
the volume series is persistent enough that the models have something to learn.
`make_prices` / `make_vix` are importable so individual tests can build their
own variants.

| Module | Covers |
| --- | --- |
| `test_transforms.py` | log/raw retransformation and the smearing, lognormal and naive corrections |
| `test_weights.py` | exponential recency weighting and its normalisation |
| `test_split.py` | chronological train/test split, expanding-window folds |
| `test_data.py` | CSV loading, every `validate_prices` rejection, VIX alignment |
| `test_evaluate.py` | R², RMSE, MAE, MAPE, skill, Diebold-Mariano, per-period breakdown |
| `test_calendar_events.py` | expiries, half days, FOMC dates, the full session calendar |
| `test_features.py` | feature construction, target alignment, grouping, look-ahead |
| `test_models_base.py` | the `Forecaster` / `LogTargetForecaster` contract |
| `test_baselines.py` | persistence, the smoother blend, the blend search |
| `test_linear.py` | OLS-on-lags and its coefficient reporting |
| `test_timeseries.py` | AR(p)-X, its design matrix, HAC errors and BIC |
| `test_boosting.py` | the custom objective's gradients, anchors, recency weights, XGBoost wiring |
| `test_explain.py` | TreeSHAP extraction, rankings, group roll-ups, and session waterfalls |
| `test_tuning.py` | fold scoring, the one-standard-error rule, the grid search |
| `test_ablation.py` | VIX removal, paired comparisons, and ablation output tables |
| `test_results.py` | CSV writing and the table index |
| `test_cli.py` | config loading, path resolution, the feature cache |
| `test_tune_ray.py` | config normalisation, complexity penalties, trial tables, the Ray driver |
| `test_plots.py` | the house style, the bar/marker geometry, and every figure's structure |
| `test_residuals.py` | residual summaries, serial-correlation tests, ARCH, normality, and verdicts |
| `test_pipeline.py` | the stages end to end, the script helpers, and `config.yaml` itself |

`test_plots.py` builds each figure from the CSVs in `results/tables` and asserts
the structure that carries meaning - mark counts, colours, labels, axis ranges -
rather than comparing pixels, so it catches a broken chart without being a
screenshot test. It skips itself when the tables have not been generated.

## Notes

Two tests pin behaviour that is easy to trip over rather than obviously
intended: `build_features` requires `22` in both `rolling_windows` and
`realized_vol_windows` (`absret_x_dev22` and `vix_minus_rv22` reach for those
columns), and `r2` raises `ZeroDivisionError` when the actuals are constant.
`test_pipeline.py` also checks `config.yaml` against the code — that the
selected smoother halflives are actually built as features, that every M4
objective is implemented, and that every recency halflife has a complexity rank.
