# Next-session S&P 500 volume forecasting

Forecast the number of shares that will trade on the **next** S&P 500 session,
from data available at the close of the current one. Nineteen years of daily
OHLCV (2000–2018), a chronological split — fit on 2000–2016, score once on
2017–2018 — and a ladder of five models from "repeat yesterday" to a
seed-averaged XGBoost ensemble.

The headline: **the boosted model explains 63% of next-day variance where
repeating yesterday explains 3%**.

---

## Quickstart

Everything needed is in the repository. No API keys, no downloads, no network.

```bash
git clone <this repo> && cd Qminers_technical_assessment
make setup-lock     # creates .venv from requirements.lock (pinned)
make all-grid       # explore -> features -> cross-validate -> test -> plots
```

Then compare `results/tables/test_metrics.csv` against
[What you should see](#what-you-should-see) below.

`make all-grid` is the reference run and the one the committed numbers come
from. `make all` runs the same stages but swaps the grid search for the Ray Tune
+ MLflow search of [stage 5](#ray-tune--mlflow); it needs Docker and
`make setup-tune`, and it takes considerably longer.

`make setup-lock` installs the exact stack the committed results were produced
on, which is what makes them reproduce to the last digit. `make setup` uses
`requirements.txt` and its lower bounds instead; everything still runs, but M4's
score moves — see [Reproducibility](#reproducibility).

If your default `python3` is not 3.12 or 3.13:

```bash
make setup PYTHON=python3.13
```

---

## Requirements

| | |
|---|---|
| **Python** | 3.12 or 3.13. `requirements.lock` was built on 3.13.15; the Docker image pins 3.12. |
| **Disk** | ~1 GB for the virtualenv, ~5 MB for the outputs. |
| **CPU** | Any. Cross-validation is the only slow stage; it uses up to 4 threads (`models.m4.n_jobs` in `config.yaml`). |
| **Network** | Not needed. Both input CSVs are committed. |
| **Docker** | Optional — only for the Ray Tune / MLflow path. |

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
`results/tables/`. `make all-grid` runs them in order; you can also run them one
at a time. `make all` substitutes stage 5 for stage 3.

| Stage | Command | Time | What it does | Writes |
|---|---|---|---|---|
| 1 | `make explore` | 3s | Validates the raw data and tabulates descriptive statistics | `data_summary`, `event_profile`, `weekday_profile`, `log_volume_acf` |
| 2 | `make features` | 1s | Builds the 78-predictor feature matrix and the CV folds | `feature_matrix`, `feature_groups`, `feature_group_counts`, `cv_folds`, `artifacts/features.parquet` |
| 3 | `make cv` | **~6m** | Expanding-window cross-validation of M0–M4 on 2011–2016 | `cv_fold_scores`, `cv_config_scores`, `cv_selected`, `selected_params`, `m4_early_stopping` |
| 4 | `make test` | 9s | Refits the selected models on 2000–2016 and scores 2017–2018 once | `test_metrics`, `test_metrics_by_year`, `predictions`, `dm_tests`, `m3_coefficients`, `m4_feature_importance`, `m4_shap_*` |
| 5 | `make plots` | 8s | Renders the 15 explanatory figures | `results/plots/*.png` + `results/plots/index.csv` |
| 6 | `make residuals` | 4s | Tests whether what the models leave behind looks like noise | `residuals`, `residual_summary`, `residual_acf`, `residual_ljung_box`, `residual_arch_lm`, `residual_heteroscedasticity`, `residual_*` + figures 18-23 |

Times are a measured end-to-end run on a 4-core Intel i5-7500 at 3.4 GHz —
about seven minutes in total, effectively all of it stage 3.

Stage 3 needs stage 2, stage 4 needs stage 3, and stages 5 and 6 read the tables
written by stages 1–4. Stage 1 is independent of the rest. Every script accepts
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
| Pipelines | `all` (Ray Tune path), `all-grid` (grid path, the reference run) |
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
| M4 XGBoost | **0.6324** | 3.735e8 | 2.604e8 | 7.14% | +62.3% |
| M3 AR(3)-X | 0.5718 | 4.031e8 | 2.827e8 | 7.82% | +56.0% |
| M1 smoother | 0.2441 | 5.356e8 | 3.408e8 | 9.72% | +22.4% |
| M2 OLS lags | 0.2405 | 5.368e8 | 3.483e8 | 10.01% | +22.0% |
| M0 persistence | 0.0262 | 6.079e8 | 3.755e8 | 10.76% | — |

Install from `requirements.lock` and these reproduce exactly. M0–M3 reproduce on
any reasonable stack; **M4 does not**, because it is the only model that depends
on the XGBoost build — see [Reproducibility](#reproducibility). Any M4 figure in
the low-to-mid 0.6s that beats M3 is a successful replication.

`results/tables/selected_params.csv`, the configurations cross-validation chose:

| Model | Selected |
|---|---|
| M1 | `halflife=20`, `lam=0.65` |
| M2 | `max_lag=3` |
| M3 | `p=3`, `use_exog=True` |
| M4 | `max_depth=2`, `min_child_weight=10`, `subsample=0.79`, `colsample_bytree=0.63`, `reg_lambda=0.46`, `reg_alpha=0.1`, `gamma=0.1`, `learning_rate=0.1`, `n_estimators=386`, `objective=squarederror`, `anchor=none`, `recency_halflife=0` |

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
| M2 OLS lags | 0.148 | −0.52 | 6.9 | −0.071 | p 0.29 | 4/6 | 4/4 |
| M3 AR(3)-X | 0.107 | +0.53 | 2.7 | +0.037 | p 0.69 | 4/6 | 4/4 |
| M4 XGBoost | 0.097 | +0.99 | 2.9 | +0.111 | p 0.82 | 6/6 | 4/4 |

Four findings worth the space:

**Every model is unbiased and none is clean.** No model's mean error is
distinguishable from zero, and every model rejects Ljung-Box and ARCH-LM at
essentially every lag. The errors are not white noise; they are uncorrelated on
average and structured in their magnitude.

**The baselines overshoot and correct.** M0's lag-1 autocorrelation is −0.37: a
day it under-forecasts is followed by a day it over-forecasts. That mean
reversion is most of what M1–M4 are extracting, and it is gone by M3.

**The sign of the skew flips up the ladder.** M0–M2 are left-skewed, M3–M4
right-skewed — the better models have stopped chasing spikes and now under-shoot
them instead. M4's worst misses are +65% (2018-06-22), +54% (2018-12-26) and
+51% (2017-06-23): the Russell reconstitution twice, and the session after
Christmas in a crash. The model knows those days are heavy and still not by
enough.

**Volatility clusters, so a prediction interval cannot be constant.** Squared
residuals stay autocorrelated for weeks. Nothing here invalidates a point
forecast — it is what would have to be modelled to put an honest interval around
one.

Figures 18–23 carry the plots: distribution, Q-Q, ACF/PACF, the clustering, the
residual-versus-forecast fan, and a p-value scoreboard of every test.

### Training window

`--train-start` trades sample size for recency. Measured on the same 2017-2018
test period, training from 2008 instead of 2000 costs accuracy without the loss
reaching significance (`train_window_ladder.csv`):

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

The run seed is `config.yaml: seed: 42`, read by `cli.seed_of`. It fixes the M4
random search, the XGBoost seed ensemble, and the subsample/colsample draws.

### Same environment: bit-for-bit

Two independent runs of stages 3 and 4 on this machine produced byte-identical
`m4_early_stopping.csv`, `cv_selected.csv`, `selected_params.csv`,
`test_metrics.csv` and `predictions.csv`. Nothing in the pipeline depends on
wall-clock time, filesystem order or unseeded randomness.

### Different environment: M0–M3 yes, M4 no

`requirements.txt` gives lower bounds only (`xgboost>=2.1`, …), so a fresh
`make setup` may install a different library stack from the one that produced the
committed CSVs. **`requirements.lock` pins that stack exactly** — Python 3.13.15,
xgboost 3.4.1, numpy 2.5.3, pandas 2.3.3 — and installing from it reproduces
every number in this README. Installing from `requirements.txt` instead:

| | Reproduces? |
|---|---|
| M0–M3 forecasts | **identical to the last bit** (max delta 0.0 shares) |
| M3 coefficients | identical; t-statistics differ at 1e-14 |
| M4 test R² | **no** — moves by up to ~0.02 |

Only M4 is affected, because only M4 is an XGBoost model. The mechanism, measured
against the stack that produced an earlier committed run (which scored 0.6509):

| | test R² |
|---|---|
| Earlier config, earlier stack | 0.6509 |
| Earlier config, xgboost 3.4.1 | 0.6480 |
| Selected config, xgboost 3.4.1 | 0.6324 |

The library itself accounts for 0.0029 of the 0.0185 gap. **The other 84% is that
cross-validation selected a different configuration.** XGBoost builds different
trees from identical inputs and seeds across releases — holding the data, the
seed and the hyperparameters fixed and varying only the library, the
early-stopping probe returns different per-fold budgets and a different median.
That feeds `n_estimators` into the hyperparameter pass and perturbs every fold
score with it.

The perturbation is small and unbiased — across the sixteen `max_depth=2`
candidates common to both runs the mean shift is −0.0009, with ±0.019 of scatter.
But `select_one_se` keeps every configuration within one standard error of the
best and then takes the simplest, breaking ties on score, and the two leading
`max_depth=2` candidates were separated by less than a hundredth of R²:

| `max_depth=2` candidate | earlier run | this run |
|---|---|---|
| `subsample=0.68`, `colsample_bytree=0.65`, `reg_lambda=1.44`, `gamma=0.0`, `lr=0.05` | **0.5317** ✓ | 0.5219 |
| `subsample=0.79`, `colsample_bytree=0.63`, `reg_lambda=0.46`, `gamma=0.1`, `lr=0.1` | 0.5272 | **0.5312** ✓ |

With six folds the standard error is about 0.04, so both margins sit an order of
magnitude inside fold noise. The seeded random search is not implicated: all
sixty draws are identical across the two runs, and the earlier winner is still a
candidate here — it simply scores lower.

So this is not numerical noise amplified into nonsense. It is a genuine tie
between two configurations the data cannot separate, resolved differently by two
library versions. Both are sensible; the model ranking, the selected `max_depth`,
the objective, the anchor and the recency setting are all unchanged, and M4 still
beats M3 by a wide margin either way.

**Install from `requirements.lock` to reproduce exactly.** Without it, treat the
M4 row as reproducible to about ±0.02 R² and everything else as exact.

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

Runs everything with no local Python at all. `data/`, `artifacts/`, `results/`
and `config.yaml` are bind-mounted, so output lands in your working copy.

```bash
make docker-build

# To reproduce the numbers in this README — the same stages as `make all-grid`:
docker compose run --rm tune python3 scripts/01_explore_data.py
docker compose run --rm tune python3 scripts/02_build_features.py
docker compose run --rm tune python3 scripts/03_cross_validate.py
docker compose run --rm tune python3 scripts/04_fit_and_test.py
docker compose run --rm tune python3 scripts/06_plots.py
```

Note that `make pipeline-docker` is **not** the same thing: that service runs
stage 2, then the *Ray Tune* search (stage 5 of the script numbering), then
stage 4 — so it replaces the grid search these results came from.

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
stages 4-6. Budget for it — the default 1,000 trials per model across four models is
far longer than stage 3's roughly six minutes. Narrow it with
`make all TUNE_ARGS="--models M4_xgboost"`.

Full documentation in [`TUNING.md`](TUNING.md). This path is **not** needed to
reproduce the committed results — those come from `make all-grid`.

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

It needs `artifacts/selected_params.json` from stage 3, and writes seven
`vix_*` tables plus figures 16 and 17. The headline verdict lands in
`results/tables/vix_significance.csv`.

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
scripts/                 01, 02, 03, 04, 06, 08 are the pipeline, in that order;
                         00 (VIX download), 05 (Ray Tune) and 07 (ablation)
                         are optional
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
results/tables/          36 result CSVs + index.csv (+7 vix_* from the ablation)
results/plots/           21 figures + index.csv (+2 from the ablation)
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
`make all-grid`. Stage 3 will rebuild it automatically if `artifacts/` is empty.

**`make test` without `make cv` silently uses defaults.** Stage 4 reads the
chosen hyperparameters from `artifacts/selected_params.json`. If that file is
absent it logs `no selected_params.json found; using defaults` and fits
hard-coded fallbacks instead — the run succeeds but the numbers are not the ones
in this README. Watch for that warning, or just run `make all-grid`.

**`results/tables/*.csv` is missing when running `make plots`.** Stage 5 reads
the tables that stages 1–4 write; run those first.

**The VIX file fails validation.** `align_vix` raises if there is no quote on or
before the first session. If you re-downloaded the series, check that its start
date is at or before 2000-01-03.

**A stale `artifacts/features.parquet`.** Stage 2 always rewrites it, but stage 3
reuses whatever is there. After changing anything under `features:` in
`config.yaml`, re-run `make features` (or `make clean`).
