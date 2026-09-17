PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: all setup setup-lock setup-tune setup-dev download-vix explore features cv tune test \
        plots residuals ablation unit unit-all lint transcripts \
        docker-build mlflow-up mlflow-down tune-docker pipeline-docker docker-down \
        clean distclean

all: explore features cv test plots residuals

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
	$(PY) scripts/01_explore_data.py

features:
	$(PY) scripts/02_build_features.py

cv:
	$(PY) scripts/03_cross_validate.py

tune:
	$(PY) scripts/05_ray_tune.py $(ARGS)

test:
	$(PY) scripts/04_fit_and_test.py

plots:
	$(PY) scripts/06_plots.py

# Residual diagnostics for every model. Needs stage 4's predictions.csv.
residuals:
	$(PY) scripts/08_residual_analysis.py

# VIX feature-block ablation. Needs stage 3's selected_params.json.
# make ablation ARGS="--n-seeds 100 --skip-retune"
ablation:
	$(PY) scripts/07_vix_ablation.py $(ARGS)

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
	@echo "MLflow UI: http://localhost:$${MLFLOW_PORT:-5001}"

mlflow-down:
	docker compose stop mlflow

# make tune-docker ARGS="--models M4_xgboost --promote --num-samples 120"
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
