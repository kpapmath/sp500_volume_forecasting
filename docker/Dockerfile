# Runtime image for the forecasting pipeline and the Ray Tune workers.
# Python 3.12 rather than the 3.13 of pyproject's ruff target: it is the newest
# interpreter with wheels for the whole Ray + XGBoost + statsmodels stack.
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    RAY_DISABLE_IMPORT_WARNING=1 \
    GIT_PYTHON_REFRESH=quiet \
    OMP_NUM_THREADS=1

# libgomp is XGBoost's OpenMP runtime; curl is used by the compose healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-tune.txt ./
RUN pip install --upgrade pip && pip install -r requirements-tune.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY config.yaml Makefile ./

# data/, artifacts/ and results/ are bind-mounted by compose so that a tuning
# run leaves its outputs on the host.
RUN mkdir -p /app/artifacts /app/results /app/data

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python3", "scripts/05_ray_tune.py"]
