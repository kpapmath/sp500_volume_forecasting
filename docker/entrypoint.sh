#!/usr/bin/env bash
# Block until the MLflow tracking server answers, so a `compose up` that starts
# both services at once does not lose the first few trials.
set -euo pipefail

if [[ -n "${MLFLOW_TRACKING_URI:-}" && "${MLFLOW_WAIT:-1}" == "1" ]]; then
  deadline=$(( SECONDS + ${MLFLOW_WAIT_TIMEOUT:-90} ))
  until curl -fsS "${MLFLOW_TRACKING_URI}/health" >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then
      echo "entrypoint: MLflow at ${MLFLOW_TRACKING_URI} did not come up; continuing" >&2
      break
    fi
    sleep 2
  done
fi

exec "$@"
