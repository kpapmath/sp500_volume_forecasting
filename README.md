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

Everything needed is in the repository. No API keys, no downloads, no network.

```bash
git clone <this repo> && cd Qminers_technical_assessment
make setup          # creates .venv and installs requirements.txt
make all            # explore -> features -> cross-validate -> test -> plots
```

Then compare `results/tables/test_metrics.csv` against
[What you should see](#what-you-should-see) below.

If your default `python3` is not 3.12 or 3.13:

```bash
make setup PYTHON=python3.13
```

---

## Requirements

| | |
|---|---|
| **Python** | 3.12 or 3.13. The local venv is built on 3.13; the Docker image pins 3.12. |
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
`results/tables/`. `make all` runs them in order; you can also run them one at a
time.

| Stage | Command | Time | What it does | Writes |
|---|---|---|---|---|
| 1 | `make explore` | 3s | Validates the raw data and tabulates descriptive statistics | `data_summary`, `event_profile`, `weekday_profile`, `log_volume_acf` |
| 2 | `make features` | 1s | Builds the 78-predictor feature matrix and the CV folds | `feature_matrix`, `feature_groups`, `feature_group_counts`, `cv_folds`, `artifacts/features.parquet` |
| 3 | `make cv` | **4m36s** | Expanding-window cross-validation of M0–M4 on 2011–2016 | `cv_fold_scores`, `cv_config_scores`, `cv_selected`, `selected_params`, `m4_early_stopping` |
| 4 | `make test` | 9s | Refits the selected models on 2000–2016 and scores 2017–2018 once | `test_metrics`, `test_metrics_by_year`, `predictions`, `dm_tests`, `m3_coefficients`, `m4_feature_importance` |
| 5 | `make plots` | 6s | Renders the 11 explanatory figures | `results/plots/*.png` + `results/plots/index.csv` |

Times are a measured end-to-end run on a 4-core Intel i5-7500 at 3.4 GHz —
about five minutes in total, effectively all of it stage 3.

Stage 3 needs stage 2, stage 4 needs stage 3, and stage 5 reads the tables
written by stages 1–4. Stage 1 is independent of the rest. Every script accepts
`--config <path>` and `--quiet`.

`results/tables/index.csv` and `results/plots/index.csv` list every output with a
caption and a LaTeX label, so the tables and figures can be pulled straight into
a write-up. For what the 78 predictors are and why, see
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

## What you should see

`results/tables/test_metrics.csv`, out-of-sample on 2017–2018:

| Model | R² | RMSE | MAE | MAPE | Skill vs persistence |
|---|---|---|---|---|---|
| M4 XGBoost | **0.6509** | 3.640e8 | 2.558e8 | 7.03% | +64.1% |
| M3 AR(3)-X | 0.5718 | 4.031e8 | 2.827e8 | 7.82% | +56.0% |
| M1 smoother | 0.2441 | 5.356e8 | 3.408e8 | 9.72% | +22.4% |
| M2 OLS lags | 0.2405 | 5.368e8 | 3.483e8 | 10.01% | +22.0% |
| M0 persistence | 0.0262 | 6.079e8 | 3.755e8 | 10.76% | — |

M0–M3 reproduce exactly. **M4 depends on the XGBoost build** — on a current
stack it lands at 0.632 rather than 0.651, for the reason set out under
[Reproducibility](#reproducibility). Any M4 figure in the low-to-mid 0.6s that
beats M3 is a successful replication.

`results/tables/selected_params.csv`, the configurations cross-validation chose:

| Model | Selected |
|---|---|
| M1 | `halflife=20`, `lam=0.65` |
| M2 | `max_lag=3` |
| M3 | `p=3`, `use_exog=True` |
| M4 | `max_depth=2`, `min_child_weight=10`, `subsample=0.68`, `colsample_bytree=0.65`, `reg_lambda=1.44`, `reg_alpha=0.1`, `gamma=0.0`, `learning_rate=0.05`, `n_estimators=382`, `objective=squarederror`, `anchor=none`, `recency_halflife=0` |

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

## Reproducibility

The run seed is `config.yaml: noseed: 42` (spelled that way for historical
reasons; `cli.seed_of` accepts either `seed` or `noseed`). It fixes the M4
random search, the XGBoost seed ensemble, and the subsample/colsample draws.

### Same environment: bit-for-bit

Two independent runs of stages 3 and 4 on this machine produced byte-identical
`m4_early_stopping.csv`, `cv_selected.csv`, `selected_params.csv`,
`test_metrics.csv` and `predictions.csv`. Nothing in the pipeline depends on
wall-clock time, filesystem order or unseeded randomness.

### Different environment: M0–M3 yes, M4 no

`requirements.txt` gives lower bounds only (`xgboost>=2.1`, …), so a fresh
`make setup` may install a different library stack from the one that produced
the committed CSVs. Re-running the whole pipeline here, on **xgboost 3.4.1 /
numpy 2.x / Python 3.13**:

| | Committed | This environment |
|---|---|---|
| M0–M3 forecasts | — | **identical to the last bit** (max delta 0.0 shares) |
| M3 coefficients | — | identical; t-statistics differ at 1e-14 |
| M4 test R² | 0.6509 | **0.6324** |
| M4 daily forecasts | — | up to 8% apart |

The cause is the early-stopping probe. It is sensitive to the XGBoost build, and
its tree budgets moved — `squarederror/none` from 382 trees to 386, and
`raw_squarederror/log_v_ewm20` from 386 all the way to 245. A different tree
budget shifts every cross-validation score slightly, and the one-standard-error
rule was deciding a near-tie: two candidates both at `max_depth=2`, with fold
means of **0.5317 and 0.5312**. Half a thousandth of R² flipped the winner, and
with it the selected `subsample`, `colsample_bytree`, `reg_lambda`, `gamma` and
`learning_rate`.

So this is not numerical noise being amplified into nonsense — it is a genuine
tie between two configurations the data cannot separate. Both are sensible; the
model ranking, the selected `max_depth`, the objective, the anchor and the
recency setting are all unchanged, and M4 still beats M3 by a wide margin.

**To reproduce the committed numbers exactly, pin the stack.** `pip freeze`
from an environment that reproduces them, commit it as `requirements.lock`, and
install from that. Without a lock file, treat the M4 row as reproducible to
about ±0.02 R² and everything else as exact.

### Not seeded at all

`make download-vix` re-pulls the VIX series from Yahoo Finance. Vendor revisions
to old quotes would change the features and hence every result downstream —
which is why the CSV and its provenance hash are committed, and why you should
not run it as part of a replication.

---

## Verifying the code itself

```bash
make setup-dev      # requirements.txt + pytest + ruff
make unit           # 905 tests, ~40s
make lint
```

The suite runs on synthetic data, so it does not depend on the pipeline having
been run — except `tests/test_plots.py`, which reads `results/tables/` and skips
itself when those are absent. `make unit-all` adds the 7 tests that drive a real
Ray Tune search against a live cluster (912 in total, ~60s). See
[`tests/README.md`](tests/README.md).

---

## Optional paths

### Docker

Runs everything with no local Python at all. `data/`, `artifacts/`, `results/`
and `config.yaml` are bind-mounted, so output lands in your working copy.

```bash
make docker-build

# To reproduce the numbers in this README — the same stages as `make all`:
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
make mlflow-up                                   # UI on http://localhost:5001
make tune-docker ARGS="--models M4_xgboost --promote"
```

Full documentation in [`TUNING.md`](TUNING.md). This path is **not** needed to
reproduce the committed results — those come from `make cv`.

### Feature-block ablation

`scripts/07_vix_ablation.py` measures what the nine VIX predictors actually buy.
Only M4 reads them, so M0–M3 double as a control that must not move.

```bash
make ablation                              # ~5 minutes
make ablation ARGS="--n-seeds 100 --skip-retune"
```

It needs `artifacts/selected_params.json` from stage 3, and writes seven
`vix_*` tables plus figures 12 and 13. The headline verdict lands in
`results/tables/vix_significance.csv`.

### Starting clean

```bash
make clean          # removes generated tables, plots and artifacts
make distclean      # also removes .venv and caches
```

`make clean` deletes every generated table and figure. The CSVs under
`results/tables/` are tracked, so `git checkout results/tables` restores them;
the figures are git-ignored, so re-run `make plots` (six seconds) to rebuild
those.

---

## Repository layout

```
config.yaml              every path, split date, feature window and search space
data/                    committed inputs (OHLCV + VIX + provenance)
scripts/                 01, 02, 03, 04, 06 are the pipeline, in that order;
                         00 (VIX download) and 05 (Ray Tune) are optional
src/volume_forecast/     the library the scripts orchestrate
  data.py                loading and validation
  features.py            the 78 predictors
  calendar_events.py     expiries, half days, FOMC dates, holiday gaps
  split.py               chronological split and expanding-window folds
  models/                M0-M4
  tuning.py              fold scoring and the one-standard-error rule
  tune_ray.py            the Ray Tune search
  evaluate.py            R², RMSE, MAE, MAPE, skill, Diebold-Mariano
  plots.py               the figures
  results.py             CSV writing and the caption index
tests/                   912 tests; see tests/README.md
results/tables/          19 result CSVs + index.csv
results/plots/           11 figures + index.csv
artifacts/               cached feature matrix, predictions, selected params
docker/                  images for the pipeline and the MLflow server
```

---

## Troubleshooting

**`make cv` is slow.** It is the expensive stage: an early-stopping probe for
each of six objective/anchor pairs, then 18 + 60 candidate configurations, each
scored on six expanding folds. Lower `models.m4.n_iter` in `config.yaml` to trade
search quality for time — the other stages are seconds.

**`FileNotFoundError` on `features.parquet`.** Run `make features` first, or just
`make all`. Stage 3 will rebuild it automatically if `artifacts/` is empty.

**`make test` without `make cv` silently uses defaults.** Stage 4 reads the
chosen hyperparameters from `artifacts/selected_params.json`. If that file is
absent it logs `no selected_params.json found; using defaults` and fits
hard-coded fallbacks instead — the run succeeds but the numbers are not the ones
in this README. Watch for that warning, or just run `make all`.

**`results/tables/*.csv` is missing when running `make plots`.** Stage 5 reads
the tables that stages 1–4 write; run those first.

**The VIX file fails validation.** `align_vix` raises if there is no quote on or
before the first session. If you re-downloaded the series, check that its start
date is at or before 2000-01-03.

**A stale `artifacts/features.parquet`.** Stage 2 always rewrites it, but stage 3
reuses whatever is there. After changing anything under `features:` in
`config.yaml`, re-run `make features` (or `make clean`).
