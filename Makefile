PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: all setup setup-tune download-vix explore features cv tune test transcripts \
        docker-build mlflow-up mlflow-down tune-docker pipeline-docker docker-down \
        clean distclean

all: explore features cv test

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

setup-tune:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-tune.txt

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
	rm -rf artifacts/*.parquet artifacts/*.json artifacts/ray_results results/*.csv

distclean: clean
	rm -rf $(VENV) .ruff_cache **/__pycache__
