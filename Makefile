PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: all setup features cv test clean distclean

all: features cv test

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

features:
	$(PY) scripts/01_build_features.py

cv:
	$(PY) scripts/02_cross_validate.py

test:
	$(PY) scripts/03_fit_and_test.py

clean:
	rm -rf artifacts/*.parquet artifacts/*.json results/*.csv

distclean: clean
	rm -rf $(VENV) .ruff_cache **/__pycache__
