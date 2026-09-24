# Fine-tuning with Ray Tune and MLflow

`scripts/05_ray_tune.py` replaces the hand-written grid of
`scripts/03_cross_validate.py` with an adaptive Ray Tune search, and records
every trial in MLflow. It can run from the local virtualenv or in Docker; the
container route needs no local Python environment.

What is deliberately *not* changed:

* the folds — the same expanding-window splits from `split.expanding_folds`,
  one validation year at a time, fitted only on earlier data;
* the scoring — raw-scale R-squared and skill against persistence, from
  `evaluate.py`;
* the selection rule — `tuning.select_one_se`, the one-standard-error rule.
  The configuration handed downstream is the *simplest* one within one
  standard error of the best mean R-squared, not the highest-scoring one.

So the search is smarter, but a run is still comparable with script 03.

## Current reference selection

The current `results/tables/tune_selected.csv` comes from the default
1,000-trial search. Its selected configurations and mean validation scores are:

| Model | Selected configuration | Mean CV R² |
| --- | --- | ---: |
| M4 | Tweedie, `anchor=log_v`, depth 2, 495 trees | 0.5387 |
| M3 | `p=3`, exogenous calendar effects on | 0.4633 |
| M1 | 20-session half-life, `lam=0.65` | 0.2576 |
| M2 | 4 lags | 0.2445 |

After promotion and refitting, M4 scores 0.6531 R² on the untouched 2017–2018
test period. The complete parameter vector is in
`artifacts/selected_params_ray.json`; the rounded table here is a reading aid,
not a second source of truth.

## Quick start

```bash
docker compose up -d mlflow          # tracking UI, http://localhost:5001
make tune-docker                     # tune the whole ladder
make tune-docker ARGS="--models M4_xgboost --num-samples 200 --promote"
```

`--promote` merges the result into `artifacts/selected_params.json`, which is
what `scripts/04_fit_and_test.py` reads; without it the run only writes
`artifacts/selected_params_ray.json` and leaves the existing selection alone.

The full local pipeline and the containerized selection/scoring path are:

```bash
make all                             # explore -> features -> tune -> test -> plots
make pipeline-docker                 # features -> tune -> promote -> test (in Docker)
```

`make all` is the local route through this path: it starts the tracking server,
runs the search with `--promote`, then carries on into stages 4-6. It needs
`make setup-tune` for the Ray extras, and Docker only for MLflow itself. The
grid-search pipeline this replaced is still one command away, as `make all-grid`.
`pipeline-docker` stops after test scoring; plots and residual diagnostics are
separate stages.

Running the search on its own without Docker works too:

```bash
make tune ARGS="--models M4_xgboost --mlflow-uri http://localhost:5001"
```

Both local targets export `PYTHONPATH=<repo>/src`. Ray gives each trial a fresh
worker process, and a worker only inherits the environment — not the `sys.path`
entry the scripts add for themselves — so without it every trial dies on
`ModuleNotFoundError: No module named 'volume_forecast'`. The Docker image sets
the same variable.

## Sweeping the validation split

`scripts/09_validation_length_sweep.py` (`make sweep`) runs the search once per
validation-block length — 6-month, 1-year, 2-year by default — over the same
span, and compares the winners.

The comparison needs care. A mean R-squared computed over half-year blocks and
one computed over two-year blocks have different windows and different
denominators, so `cv_r2_own` cannot be ranked across schemes: longer blocks
systematically flatter themselves. Each scheme's winner is therefore re-scored
on one fixed reference cut (`--reference-block`, 1-year by default), and only
that `cv_r2_ref` column drives selection.

`test_r2` is computed for every scheme and used by none of them. Picking the
block length that maximises it would make 2017-2018 a tuning set and cost the
project its one clean out-of-sample number; the table flags `picked_by_cv` and
`picked_by_test` separately so the difference stays visible.

## How a trial is scored

`tune_ray.run_folds` walks the folds in chronological order and reports the
running mean R-squared after each one. That is what lets the ASHA scheduler
stop a hopeless configuration after two folds instead of six — in practice
about half the trials are stopped early, so a given wall-clock budget buys
roughly twice the samples.

The catch is that a stopped trial has no comparable mean, so only trials that
finished every fold are eligible for selection. They are kept in
`results/tune_config_scores.csv` with `pruned = True` for inspection. If a run
ever ends with no complete trial, raise `grace_period` or set `asha: false`.

## The M4 tree budget

`n_estimators` is not sampled. As in script 03, an early-stopping probe first
fits each (objective, anchor) pair on every fold and takes 1.1x the median
best iteration; the search then samples the remaining hyperparameters against
that fixed budget. The probe result is written to
`results/tune_early_stopping.csv`, and the budget for the winning pair is
written into the selected parameters so that script 04 can refit from the JSON
alone.

## Configuration

The `tuning:` block in `config.yaml`:

| key | meaning |
| --- | --- |
| `num_samples` | maximum trials per model (M2/M3 are capped by their finite spaces) |
| `search_alg` | `optuna` for TPE, or `random` |
| `asha` / `grace_period` / `reduction_factor` | early-stopping schedule |
| `cpus_per_trial` | CPUs per trial; also XGBoost's `n_jobs` |
| `max_concurrent_trials` | `0` lets Ray decide from the cluster size |
| `ray_address` | set to fan out to a cluster; `RAY_ADDRESS` wins over it |
| `mlflow_tracking_uri` | `MLFLOW_TRACKING_URI` and `--mlflow-uri` win over it |
| `storage_path` | where Ray writes trial state |

`OMP_NUM_THREADS=1` is set in the image on purpose: parallelism comes from
running many trials at once, and letting each XGBoost fit grab every core as
well would oversubscribe the machine.

## What MLflow records

* one run per trial, via Ray's `MLflowLoggerCallback` — sampled parameters,
  the per-fold metric history, and the trial's artifacts;
* one `ray-tune-selection` run per invocation, holding the chosen parameters
  of every model, their fold-averaged scores, and the result tables.

The tracking server keeps its SQLite database and artifact store on the
`mlflow-store` volume, so history survives `docker compose down`. Use
`docker compose down -v` to discard it.

## Scaling out

The `cluster` profile starts a Ray head and a worker, both from the tuning
image:

```bash
docker compose --profile cluster up -d ray-head ray-worker
RAY_ADDRESS=ray://ray-head:10001 make tune-docker
```

Add workers with `docker compose --profile cluster up -d --scale ray-worker=4`,
and size them through `RAY_HEAD_CPUS` / `RAY_WORKER_CPUS` in `.env`.

## Outputs

| file | contents |
| --- | --- |
| `results/tune_fold_scores.csv` | every trial's score on every fold |
| `results/tune_config_scores.csv` | fold-averaged score per trial, pruned flagged |
| `results/tune_selected.csv` | the configuration chosen for each model |
| `results/tune_early_stopping.csv` | M4 tree budget per objective-anchor pair |
| `artifacts/selected_params_ray.json` | selected parameters |
| `artifacts/selected_params.json` | parameters stage 4 reads, updated only with `--promote` |
| `artifacts/ray_results/` | Ray trial state, resumable |

## Notes

* The MLflow UI is published on `${MLFLOW_PORT}` (5001 in `.env`, because
  macOS binds 5000 to AirPlay Receiver). Containers always reach the server at
  `http://mlflow:5000` regardless.
* The image is built on Python 3.12 rather than the 3.13 that `pyproject.toml`
  targets for ruff: 3.12 is the newest interpreter with wheels for the whole
  Ray + XGBoost + statsmodels stack.
* Ray sizes its object store at roughly 30% of RAM, so the services set
  `shm_size: 4gb`; Docker's 64MB default would push the store onto disk.
