# Next-session S&P 500 volume forecasting

Forecast the number of shares that will trade on the **next** S&P 500 session,
from data available at the close of the current one. Nineteen years of daily
OHLCV (2000–2018), a chronological split — fit on 2000–2016, score once on
2017–2018 — and a ladder of five models from "repeat yesterday" to a
seed-averaged XGBoost ensemble.

The headline: **the boosted model explains 65% of next-day variance where
repeating yesterday explains 3%**.

---

## Quickstart

The input data is in the repository, so no API keys or data downloads are
needed. The reference run uses Ray Tune and an MLflow server:

```bash
git clone <this repo> && cd Qminers_technical_assessment
make setup-lock     # creates .venv from requirements.lock (pinned)
make all            # explore -> Ray Tune -> test -> plots -> diagnostics
```

Then compare `results/tables/test_metrics.csv` against
[What you should see](#what-you-should-see) below.

`make all` is the reference run and the one the current result files come from.
It starts MLflow with Docker, searches with Ray/Optuna, promotes the selected
parameters, and then scores and diagnoses them. `make all-grid` is the quick,
fully local alternative; it replaces adaptive tuning with the hand-written
grid and therefore produces different M2 and M4 selections.

`make setup-lock` installs the exact stack used for the current results,
including the tuning and test dependencies. `make setup` uses
`requirements.txt` and its lower bounds instead; it supports the grid pipeline,
but not Ray Tune, and M4's score can move across XGBoost versions — see
[Reproducibility](#reproducibility).

If your default `python3` is not 3.12 or 3.13:

```bash
make setup-lock PYTHON=python3.13
```

---

## Requirements

| | |
|---|---|
| **Python** | 3.12 or 3.13. `requirements.lock` was built on 3.13.15; the Docker image pins 3.12. |
| **Disk** | ~1 GB for the virtualenv, ~5 MB for the outputs. |
| **CPU** | Any. Selection is the slow stage: the grid uses up to 4 XGBoost threads; Ray reserves 3 CPUs per trial by default. |
| **Network** | No runtime data access; setup may need package/image downloads. |
| **Docker** | Required by `make all` for MLflow; optional for `make all-grid`. |

The input data is version-controlled:

- `data/Assignments_Analyst_EN_Data.csv` — the supplied OHLCV series, 4,779
  sessions, 2000-01-03 to 2018-12-31.
- `data/vix_daily.csv` — daily VIX, pulled once from Yahoo Finance.
  `data/vix_daily.provenance.json` records the ticker, range, row count and a
  SHA-256 of the file. You do **not** need to re-download it; `make download-vix`
  exists only to refresh it, and doing so may change the results.

---

## The pipeline

Each stage is a standalone script that reads `config.yaml` and writes CSVs into
`results/tables/`. `make all` runs the reference path; `make all-grid` swaps the
Ray search for the smaller grid. You can also run every stage separately.

| Stage | Command | Time | What it does | Writes |
|---|---|---|---|---|
| 1 | `make explore` | 3s | Validates the raw data and tabulates descriptive statistics | `data_summary`, `event_profile`, `weekday_profile`, `log_volume_acf` |
| 2 | `make features` | 1s | Builds the 78-predictor feature matrix and the CV folds | `feature_matrix`, `feature_groups`, `feature_group_counts`, `cv_folds`, `artifacts/features.parquet` |
| 3 | `make tune-mlflow` | hardware-dependent | Ray/Optuna search of M1–M4 on the 2011–2016 expanding folds, logged to MLflow | `tune_fold_scores`, `tune_config_scores`, `tune_selected`, `tune_early_stopping`, `selected_params_ray` |
| 3 alt. | `make cv` | **~6m** | Hand-written grid search on the same folds | `cv_fold_scores`, `cv_config_scores`, `cv_selected`, `selected_params`, `m4_early_stopping` |
| 4 | `make test` | 9s | Refits the selected models on 2000–2016 and scores 2017–2018 once | `test_metrics`, `test_metrics_by_year`, `predictions`, `dm_tests`, `m3_coefficients`, `m4_feature_importance`, `m4_shap_*` |
| 5 | `make plots` | 8s | Renders 15 model and accuracy figures | figures 01–15 + `results/plots/index.csv` |
| 6 | `make residuals` | 4s | Tests whether what the models leave behind looks like noise | `residuals`, `residual_summary`, `residual_acf`, `residual_ljung_box`, `residual_arch_lm`, `residual_heteroscedasticity`, `residual_*` + figures 18-23 |

The grid timings are from a 4-core Intel i5-7500 at 3.4 GHz — about seven
minutes end to end. The 1,000-trial reference search takes substantially longer
and scales with the Ray resources available.

Either selection stage needs stage 2, stage 4 needs a promoted selection, and
stages 5 and 6 read the tables written by the earlier stages. Stage 1 is
independent of the rest. Every script accepts
`--config <path>`, `--quiet` and `--train-start <YYYY-MM-DD>`.

Every flag, on every stage, is listed in
[Command-line reference](#command-line-reference) below.

`results/tables/index.csv` and `results/plots/index.csv` list every output with a
caption and a LaTeX label, so the tables and figures can be pulled straight into
a write-up. Nothing but the chart and its title is drawn on a figure: the prose
that explains it is the `title` and `description` of its row in the figure
index, and each PNG carries the same four fields in its own text chunks
(`plots.read_metadata` reads them back).

For what the 78 predictors are and why, see
[`documents/explanatory_docs/features.md`](documents/explanatory_docs/features.md).

### The model ladder

| | Model | What it is |
|---|---|---|
| M0 | persistence | Tomorrow = today. The reference every skill score is measured against. |
| M1 | smoother blend | A convex blend of today's volume and an exponentially-weighted average of it. |
| M2 | OLS on lags | Least squares on log volume and its lags. |
| M3 | AR(p)-X | Autoregression plus calendar dummies, HAC standard errors. |
| M4 | XGBoost | Gradient boosting on all 78 predictors, averaged over 5 seeds. |

M0 and M1 work directly on share counts. M2–M4 forecast **log** volume and are
back-transformed with a smearing correction, so every score in
`test_metrics.csv` is on the raw share-count scale.

---

## Command-line reference

Every stage is a plain script with a `--help`, and the Makefile is a thin
wrapper: one target is one script invocation, with the variables below spliced
in. Anything the Makefile does not expose can be run directly.

### Flags every stage accepts

| Flag | Default | What it does |
|---|---|---|
| `--config <path>` | `config.yaml` | Read a different config file. Paths inside it stay relative to the project root. |
| `--quiet` | off | Log warnings and errors only. On the tuning stages it also silences Ray's live trial table. |
| `--train-start <YYYY-MM-DD>` | unset | Left edge of the training period. Unset means every row the feature matrix has, from 2000-04-06. |

`--train-start` is the one that changes the numbers. It moves only the *training*
window — the 2017-2018 test period never moves, so two runs stay comparable:

```bash
# one stage at a time
python3 scripts/03_cross_validate.py --train-start 2008-01-01
python3 scripts/04_fit_and_test.py --train-start 2008-01-01 --quiet

# or the whole pipeline, which forwards it to all six stages
make all-grid TRAIN_START=2008-01-01
```

Cutting to 2008 drops training from 4211 rows to 2267 — half the sample, in
exchange for one drawn entirely from the post-crisis regime. What that costs is
measured in [Training window](#training-window).

### Stage-specific flags

| Stage | Flag | Default | What it does |
|---|---|---|---|
| `00_download_vix.py` | `--start <date>` | `1999-12-01` | First date to request from the VIX source |
| | `--end <date>` | `2018-12-31` | Last date to request |
| `05_ray_tune.py` | `--models <name…>` | all four | Subset of `M1_smoother M2_ols_lags M3_arx M4_xgboost` to tune |
| | `--num-samples <n>` | `tuning.num_samples` (1,000) | Trials per model |
| | `--promote` | off | Merge the result into `selected_params.json` so stage 4 fits it |
| | `--mlflow-uri <url>` | `tuning.mlflow_tracking_uri` | Tracking server; `MLFLOW_TRACKING_URI` also works |
| `07_vix_ablation.py` | `--n-seeds <n>` | `40` | Seeds in the paired sweep |
| | `--skip-retune` | off | Skip experiment 4, which re-runs the full M4 search |
| `09_validation_length_sweep.py` | `--block-months <n…>` | `6 12 24` | Validation block lengths to compare |
| | `--reference-block <n>` | `12` | Block length used as the common yardstick for selection |
| | `--num-samples <n>` | `tuning.num_samples` (1,000) | Trials per block length |
| | `--mlflow-uri <url>` | `tuning.mlflow_tracking_uri` | Tracking server |

Precedence on the tracking URI is flag, then environment, then config — which is
what lets the Docker setup supply it through the environment.

### Makefile variables

| Variable | Default | Forwarded to |
|---|---|---|
| `TRAIN_START` | unset | `--train-start` on every stage |
| `TUNE_ARGS` | empty | `05_ray_tune.py`, from `all` and `tune-mlflow` |
| `SWEEP_ARGS` | empty | `09_validation_length_sweep.py`, from `sweep` |
| `ARGS` | empty | `tune`, `tune-docker` and `ablation` |
| `MLFLOW_PORT` | `5001` | Host port for the MLflow UI; keep in step with `.env` |
| `PYTHON` | `python3` | Interpreter the `setup*` targets build `.venv` from |

```bash
make all TRAIN_START=2008-01-01 TUNE_ARGS="--models M4_xgboost --num-samples 2000"
make sweep TRAIN_START=2008-01-01 SWEEP_ARGS="--block-months 6 12"
make tune ARGS="--models M3_arx --promote"
make ablation ARGS="--n-seeds 100 --skip-retune"
```

### Targets

| Group | Targets |
|---|---|
| Pipelines | `all` (Ray Tune reference path), `all-grid` (quick grid path) |
| Stages | `explore`, `features`, `cv`, `test`, `plots`, `residuals` |
| Environment | `setup`, `setup-lock`, `setup-tune`, `setup-dev`, `download-vix` |
| Tuning | `tune`, `tune-mlflow`, `sweep`, `ablation` |
| Checks | `unit`, `unit-all`, `lint` |
| Docker | `docker-build`, `mlflow-up`, `mlflow-down`, `tune-docker`, `pipeline-docker`, `docker-down` |
| Housekeeping | `transcripts`, `clean`, `distclean` |

`unit` skips the test that starts a Ray cluster; `unit-all` includes it. `clean`
removes generated tables, figures and artifacts; `distclean` also removes the
virtualenv and the caches.

## What you should see

`results/tables/test_metrics.csv`, out-of-sample on 2017–2018:

| Model | R² | RMSE | MAE | MAPE | Skill vs persistence |
|---|---|---|---|---|---|
| M4 XGBoost | **0.6531** | 3.628e8 | 2.516e8 | 6.89% | +64.4% |
| M3 AR(3)-X | 0.5718 | 4.031e8 | 2.827e8 | 7.82% | +56.0% |
| M2 OLS lags | 0.2525 | 5.326e8 | 3.444e8 | 9.90% | +23.2% |
| M1 smoother | 0.2441 | 5.356e8 | 3.408e8 | 9.72% | +22.4% |
| M0 persistence | 0.0262 | 6.079e8 | 3.755e8 | 10.76% | — |

M4 beats every other forecast in pairwise Diebold–Mariano tests; against M3 the
p-value is 0.00048. Install from `requirements.lock` when comparing a rerun:
M0–M3 are stable across reasonable stacks, while M4 depends on the XGBoost build
and the adaptive search schedule — see [Reproducibility](#reproducibility).

`results/tables/tune_selected.csv` and
`artifacts/selected_params.json`, the configurations Ray Tune chose and stage 4
fitted:

| Model | Selected |
|---|---|
| M1 | `halflife=20`, `lam=0.65` |
| M2 | `max_lag=4` |
| M3 | `p=3`, `use_exog=True` |
| M4 | `objective=tweedie`, `anchor=log_v`, `recency_halflife=0`, `max_depth=2`, `min_child_weight=5`, `subsample=0.86`, `colsample_bytree=0.56`, `reg_lambda=0.162427`, `reg_alpha=0`, `gamma=0.1`, `learning_rate=0.1`, `n_estimators=495` |

And the shape of the problem, from `results/tables/feature_matrix.csv`:

```
raw sessions            4779   2000-01-03 .. 2018-12-31
complete feature rows   4713   2000-04-06 .. 2018-12-31
predictors                78
training rows           4211   2000-04-06 .. 2016-12-30
test rows                502   2017-01-03 .. 2018-12-31
```

The dates in that table are the sessions being *forecast*, so the first row is a
decision made on 2000-04-05 about 2000-04-06. Sixty-six of the 4,779 sessions
drop out: 65 to the warm-up of the longest rolling window, and the last one
because it has no next-day target.

---

### Residual diagnostics

`make residuals` asks the question the accuracy table cannot: does what the
models leave behind look like noise? On the log scale, over 2017–2018:

| Model | sd | skew | excess kurt. | lag-1 ACF | unbiased | Ljung-Box rejects | ARCH rejects |
|---|---|---|---|---|---|---|---|
| M0 persistence | 0.164 | −0.40 | 7.6 | −0.372 | p 0.90 | 6/6 | 4/4 |
| M1 smoother | 0.145 | −0.69 | 7.1 | −0.228 | p 0.99 | 6/6 | 4/4 |
| M2 OLS lags | 0.146 | −0.58 | 7.0 | −0.041 | p 0.29 | 3/6 | 4/4 |
| M3 AR(3)-X | 0.107 | +0.53 | 2.7 | +0.037 | p 0.69 | 4/6 | 4/4 |
| M4 XGBoost | 0.093 | +0.62 | 2.9 | +0.049 | p 0.58 | 3/6 | 3/4 |

Four findings worth the space:

**Every model is unbiased and none is clean.** No model's mean error is
distinguishable from zero. Every model rejects Ljung-Box at least three of six
lags and ARCH-LM at least three of four orders. The errors are not white noise;
they are centred on zero but retain serial and volatility structure.

**The baselines overshoot and correct.** M0's lag-1 autocorrelation is −0.37: a
day it under-forecasts is followed by a day it over-forecasts. That mean
reversion is most of what M1–M4 are extracting, and it is gone by M3.

**The sign of the skew flips up the ladder.** M0–M2 are left-skewed, M3–M4
right-skewed: the better models are more likely to under-shoot an exceptional
surge. M4's three largest log-scale misses are a 61.8% under-forecast on
2018-06-22, a 34.7% over-forecast on 2017-06-30, and a 49.7% under-forecast on
2017-06-23. The two largest under-forecasts are Russell reconstitution days.

**Volatility clusters, so a prediction interval cannot be constant.** Squared
residuals stay autocorrelated for weeks. Nothing here invalidates a point
forecast — it is what would have to be modelled to put an honest interval around
one.

Figures 18–23 carry the plots: distribution, Q-Q, ACF/PACF, the clustering, the
residual-versus-forecast fan, and a p-value scoreboard of every test.

### Training window

`--train-start` trades sample size for recency. Measured on the same 2017-2018
test period, a separate grid-search sensitivity experiment found that training
from 2008 instead of 2000 costs accuracy without the loss reaching significance
(`train_window_ladder.csv`). These are experiment results, not the current
Ray-tuned fit above:

| model | R2 (train 2000) | R2 (train 2008) | delta | DM p-value |
|---|---|---|---|---|
| M4_xgboost | **0.6312** | 0.6091 | -0.0221 | 0.237 |
| M3_arx | 0.5718 | **0.5765** | +0.0047 | 0.754 |
| M2_ols_lags | **0.2525** | 0.2378 | -0.0147 | 0.438 |
| M1_smoother | 0.2441 | 0.2441 | 0.0000 | - |

M4 loses the most and M3 gains marginally, but no gap is distinguishable from
noise on 502 test days. M1 barely moves because a 20-day EWMA hardly sees data
that old, and M0 uses no training data at all. The shorter window does change
what gets *selected* — M2 drops from `max_lag=3` to `max_lag=2`.

Crossing the window against the parameters separates the two effects
(`train_window_comparison.csv`):

| train window | grid params (2000) | Ray Tune params (2008) |
|---|---|---|
| 2000 (4211 rows) | **0.6312** | 0.6297 |
| 2008 (2267 rows) | 0.6015 | 0.5983 |

The window is worth about -0.030 R2 and the retuned hyperparameters about
-0.002. Retuning on the shorter sample does not recover what truncating it gives
up.

---

## Reproducibility

The run seed is `config.yaml: seed: 42`. It fixes the Optuna sampler, the M4
early-stopping probes, and the five-seed final ensemble. `requirements.lock`
pins the complete modelling, tuning, plotting, and test stack used by the
reference run (Python 3.13.15, XGBoost 3.4.1, NumPy 2.5.3, and pandas 2.3.3).

The current reference artifacts are identifiable from
`results/tables/tune_selected.csv`: their `stage` is `ray`, M4 has a 0.5387
mean validation R², and the promoted JSON selects Tweedie loss with a `log_v`
anchor and 495 trees. `test_metrics.csv` is then the one-time 2017–2018 score of
that selection. Keep those files together when comparing runs; mixing a grid
selection table with tuned test predictions creates a plausible but false
report.

M0–M3 are deterministic in the pinned environment. M4 is more sensitive:
XGBoost releases can build different trees from the same inputs and seeds, and
ASHA decisions can change when the available Ray concurrency changes the order
in which an adaptive sampler receives results. For the closest reproduction,
use `requirements.lock`, the committed input CSVs, and the same tuning settings
and CPU allocation. A low-to-mid 0.6 test R² that preserves the M4 > M3 ranking
is the expected tolerance check when the environment or scheduler differs.

`make all-grid` remains the deterministic, fast comparison path. It uses the
same data, folds, scoring, and one-standard-error rule, but it does not recreate
the current Ray-selected parameters or the 0.6531 headline score.

### Not seeded at all

`make download-vix` re-pulls the VIX series from Yahoo Finance. Vendor revisions
to old quotes would change the features and hence every result downstream —
which is why the CSV and its provenance hash are committed, and why you should
not run it as part of a replication.

---

## Verifying the code itself

```bash
make setup-dev      # requirements.txt + pytest + ruff
make unit           # 1,139 non-slow tests, ~1m
make lint
```

The suite runs on synthetic data, so it does not depend on the pipeline having
been run — except `tests/test_plots.py`, which reads `results/tables/` and skips
itself when those are absent. `make unit-all` adds the 7 tests that drive a real
Ray Tune search against a live cluster (1,146 collected in total). See
[`tests/README.md`](tests/README.md).

---

## Optional paths

### Docker

Runs selection and scoring with no local Python. `data/`, `artifacts/`,
`results/` and `config.yaml` are bind-mounted, so output lands in your working
copy.

```bash
make docker-build
make pipeline-docker    # features -> Ray Tune -> promote -> test
```

The helper stops after test scoring. Run `make plots` and `make residuals`
locally afterward, or invoke scripts 06 and 08 in the `tune` container, to
rebuild the complete documented artifact set.

### Ray Tune + MLflow

`scripts/05_ray_tune.py` replaces stage 3's hand-written grid with an adaptive
Optuna search, logging every trial to MLflow. It keeps the same folds and the
same one-standard-error selection rule, so a run stays comparable with `make cv`.

```bash
make all                                         # the whole pipeline, tuned here
make mlflow-up                                   # UI on http://localhost:5001
make tune-docker ARGS="--models M4_xgboost --promote"
```

`make all` is the local route: it brings the tracking server up, runs the search
with `--promote` so stage 4 fits the tuned parameters, then carries on through
stages 4-6. Budget for it — up to 1,000 trials per model (the finite M2/M3
spaces are capped at their unique configurations) is far longer than stage 3's
roughly six minutes. Narrow it with
`make all TUNE_ARGS="--models M4_xgboost"`.

Full documentation is in [`TUNING.md`](TUNING.md). This is the path that
produced the current reference results.

### Validation-fold length

`scripts/09_validation_length_sweep.py` asks whether the *shape* of the
validation split changes which M4 gets picked. It re-cuts the same 2011-2016
span into 6-month, 1-year and 2-year blocks, runs a full Ray Tune search against
each, and reports all three.

```bash
make sweep TRAIN_START=2008-01-01
make sweep SWEEP_ARGS="--block-months 6 12 --num-samples 20"
```

Two columns matter and they are deliberately kept apart:

* `cv_r2_ref` re-scores each block length's winner on one fixed set of reference
  folds (the 1-year cut). A mean R-squared over half-year blocks and one over
  two-year blocks are not the same quantity — different windows, different
  denominators — so ranking the raw `cv_r2_own` figures would be measuring the
  fold structure rather than the model. Selection reads `cv_r2_ref` only.
* `test_r2` is reported for every block length and used for none of them.
  Choosing the split that maximises it would turn 2017-2018 into a tuning set
  and the headline number would stop being out-of-sample. The table flags
  `picked_by_cv` and `picked_by_test` separately so the gap stays visible.

Output lands in `validation_length_sweep.csv`, `validation_length_fold_scores.csv`
and `artifacts/selected_params_validation_sweep.json` — promoting a winner into
`selected_params.json` stays a separate, deliberate step.

### Feature-block ablation

`scripts/07_vix_ablation.py` measures what the nine VIX predictors actually buy.
Only M4 reads them, so M0–M3 double as a control that must not move.

```bash
make ablation                              # ~5 minutes
make ablation ARGS="--n-seeds 100 --skip-retune"
```

It needs a promoted `artifacts/selected_params.json`, and writes seven
`vix_*` tables plus figures 16 and 17. The headline verdict lands in
`results/tables/vix_significance.csv`. In the current run VIX raises held-fixed
test R² from 0.6435 to 0.6531, but the difference is not significant by the
test-period Diebold–Mariano test (p = 0.260) and is not consistent across the
six validation years (p = 0.44).

### Starting clean

```bash
make clean          # removes generated tables, plots and artifacts
make distclean      # also removes .venv and caches
```

`make clean` deletes every generated table and figure. Everything under
`results/` is tracked, so `git checkout results` restores the whole tree without
re-running anything; `make plots` (eight seconds) rebuilds just the figures from
the tables.

---

## Repository layout

```
config.yaml              every path, split date, feature window and search space
requirements.lock        the exact stack the committed results were produced on
data/                    committed inputs (OHLCV + VIX + provenance)
scripts/                 01, 02, 05, 04, 06, 08 are the reference pipeline;
                         03 is the grid alternative, 00 downloads VIX, 07 runs
                         the ablation, and 09 sweeps validation length
src/volume_forecast/     the library the scripts orchestrate
  data.py                loading and validation
  features.py            the 78 predictors
  calendar_events.py     expiries, half days, FOMC dates, holiday gaps
  split.py               chronological split and expanding-window folds
  models/                M0-M4
  tuning.py              fold scoring and the one-standard-error rule
  tune_ray.py            the Ray Tune search
  evaluate.py            R², RMSE, MAE, MAPE, skill, Diebold-Mariano
  explain.py             SHAP summaries: ranking, group roll-up, one session
  residuals.py           residual diagnostics: ACF, Ljung-Box, ARCH-LM, and more
  plots.py               the figures
  results.py             CSV writing and the caption index
tests/                   1,146 collected tests; see tests/README.md
results/tables/          35 core + 7 ablation CSVs + index.csv
results/plots/           21 core + 2 ablation figures + index.csv
artifacts/               cached feature matrix, predictions, selected params
docker/                  images for the pipeline and the MLflow server
```

---

## Troubleshooting

**`make cv` is slow.** It is the expensive stage: an early-stopping probe for
each of nine objective/anchor pairs, then 27 + 100 candidate configurations, each
scored on six expanding folds. Lower `models.m4.n_iter` in `config.yaml` to trade
search quality for time — the other stages are seconds.

**`FileNotFoundError` on `features.parquet`.** Run `make features` first, or just
run a full pipeline. The grid stage rebuilds it automatically if `artifacts/`
is empty; the Ray stage expects stage 2 to have run.

**`make test` without a promoted selection silently uses defaults.** Stage 4
reads `artifacts/selected_params.json`. If it is absent it logs
`no selected_params.json found; using defaults` and fits hard-coded fallbacks —
the run succeeds but the numbers are not the ones in this README. Run
`make all`, or use `--promote` when invoking the Ray tuner directly.

**`results/tables/*.csv` is missing when running `make plots`.** Stage 5 reads
the tables that stages 1–4 write; run those first.

**The VIX file fails validation.** `align_vix` raises if there is no quote on or
before the first session. If you re-downloaded the series, check that its start
date is at or before 2000-01-03.

**A stale `artifacts/features.parquet`.** Stage 2 always rewrites it, but stage 3
reuses whatever is there. After changing anything under `features:` in
`config.yaml`, re-run `make features` (or `make clean`).
