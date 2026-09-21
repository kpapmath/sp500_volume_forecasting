PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

# Host port the MLflow UI is published on. macOS keeps AirPlay on 5000, so the
# compose file maps the server's 5000 to this one; keep it in step with .env.
MLFLOW_PORT ?= 5001
MLFLOW_URI := http://localhost:$(MLFLOW_PORT)

# Ray runs each trial in a fresh worker process, and those workers do not
# inherit the `sys.path` fix-up the scripts do for themselves — they only see
# the environment. Without this every trial dies on `No module named
# volume_forecast`. The Docker image sets the same thing (PYTHONPATH=/app/src).
RAY_ENV := PYTHONPATH=$(CURDIR)/src

# Left edge of the training period, forwarded to every stage. Empty means the
# config default (unset, i.e. everything from 2000-04-06).
#
#   make all-grid TRAIN_START=2008-01-01
TRAIN_START ?=
SPLIT_ARGS := $(if $(TRAIN_START),--train-start $(TRAIN_START),)

.PHONY: all all-grid setup setup-lock setup-tune setup-dev download-vix explore features cv \
        tune tune-mlflow test plots residuals sweep ablation unit unit-all lint transcripts \
        docker-build mlflow-up mlflow-down tune-docker pipeline-docker docker-down \
        clean distclean

# The default pipeline: stage 3's grid is replaced by the Ray Tune search, with
# every trial recorded in MLflow. Needs Docker for the tracking server and the
# tuning extras in the venv (`make setup-tune`).
#
#   make all TUNE_ARGS="--num-samples 2000"  # deeper search
#   make all TUNE_ARGS="--models M4_xgboost" # tune one model, keep the rest
all: explore features tune-mlflow test plots residuals

# The hand-written grid search of stage 3 — no Ray, no Docker, no MLflow.
# This is what `make all` used to do, and it stays the reference run: the
# committed results and the README's timings were produced with it.
all-grid: explore features cv test plots residuals

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

# The pinned stack the committed results were produced on. Prefer this over
# `setup` when the point is to reproduce the numbers rather than just run the
# code: M4's selected configuration depends on the XGBoost build.
setup-lock:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.lock

setup-tune:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-tune.txt

setup-dev:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-dev.txt

download-vix:
	$(PY) scripts/00_download_vix.py

explore:
	$(PY) scripts/01_explore_data.py $(SPLIT_ARGS)

features:
	$(PY) scripts/02_build_features.py $(SPLIT_ARGS)

cv:
	$(PY) scripts/03_cross_validate.py $(SPLIT_ARGS)

tune:
	$(RAY_ENV) $(PY) scripts/05_ray_tune.py $(SPLIT_ARGS) $(ARGS)

# Stage 3's replacement inside `make all`: brings the tracking server up first,
# then promotes the result so stage 4 fits the tuned parameters. Without
# --promote the search would write selected_params_ray.json and stage 4 would
# quietly keep using the grid's selection.
tune-mlflow: mlflow-up
	$(RAY_ENV) $(PY) scripts/05_ray_tune.py --promote --mlflow-uri $(MLFLOW_URI) $(SPLIT_ARGS) $(TUNE_ARGS)

test:
	$(PY) scripts/04_fit_and_test.py $(SPLIT_ARGS)

plots:
	$(PY) scripts/06_plots.py $(SPLIT_ARGS)

# Residual diagnostics for every model. Needs stage 4's predictions.csv.
residuals:
	$(PY) scripts/08_residual_analysis.py $(SPLIT_ARGS)

# Validation-fold-length sweep for M4: tune once per block length, pick on a
# common set of reference folds, report the test period for every one.
#
#   make sweep TRAIN_START=2008-01-01 SWEEP_ARGS="--num-samples 20"
sweep: mlflow-up
	$(RAY_ENV) $(PY) scripts/09_validation_length_sweep.py \
		--mlflow-uri $(MLFLOW_URI) $(SPLIT_ARGS) $(SWEEP_ARGS)

# VIX feature-block ablation. Needs stage 3's selected_params.json.
# make ablation ARGS="--n-seeds 100 --skip-retune"
ablation:
	$(PY) scripts/07_vix_ablation.py $(SPLIT_ARGS) $(ARGS)

# --- unit tests -----------------------------------------------------------
# `unit` skips the one test that starts a Ray cluster; `unit-all` includes it.
# Ray-dependent tests are skipped automatically when Ray is not installed.
unit:
	$(PY) -m pytest -m "not slow"

unit-all:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src scripts tests

# --- containerised tuning -------------------------------------------------
# Everything below needs only Docker; no local Python environment.

docker-build:
	docker compose build

mlflow-up:
	docker compose up -d mlflow
	@echo "MLflow UI: $(MLFLOW_URI)"

mlflow-down:
	docker compose stop mlflow

# make tune-docker ARGS="--models M4_xgboost --promote --num-samples 2000"
tune-docker:
	docker compose run --rm tune python3 scripts/05_ray_tune.py $(ARGS)

pipeline-docker:
	docker compose run --rm pipeline

docker-down:
	docker compose down

transcripts:
	$(PYTHON) scripts/export_ai_transcripts.py

clean:
	rm -rf artifacts/*.parquet artifacts/*.json artifacts/ray_results \
		results/tables/*.csv results/plots/*.png

distclean: clean
	rm -rf $(VENV) .ruff_cache .pytest_cache **/__pycache__
