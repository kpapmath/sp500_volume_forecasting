PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: all setup download-vix explore features cv test transcripts clean distclean

all: explore features cv test

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

download-vix:
	$(PY) scripts/00_download_vix.py

explore:
	$(PY) scripts/01_explore_data.py

features:
	$(PY) scripts/02_build_features.py

cv:
	$(PY) scripts/03_cross_validate.py

test:
	$(PY) scripts/04_fit_and_test.py

transcripts:
	$(PYTHON) scripts/export_ai_transcripts.py

clean:
	rm -rf artifacts/*.parquet artifacts/*.json results/*.csv

distclean: clean
	rm -rf $(VENV) .ruff_cache **/__pycache__
