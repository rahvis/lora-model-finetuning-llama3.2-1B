#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ENV_FILE:-$ROOT_DIR/.env}"
HOST="${MLFLOW_HOST:-127.0.0.1}"
PORT="${MLFLOW_PORT:-5000}"
RUN_DB_UPGRADE="${MLFLOW_RUN_DB_UPGRADE:-1}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

if [[ -z "${MLFLOW_BACKEND_STORE_URI:-}" ]]; then
  echo "Missing MLFLOW_BACKEND_STORE_URI in $ENV_FILE"
  echo "Example: postgresql+psycopg://USER:PASSWORD@HOST:5432/mlflow"
  exit 1
fi

if [[ "${MLFLOW_BACKEND_STORE_URI}" == file:* ]]; then
  echo "MLFLOW_BACKEND_STORE_URI points to a FileStore. Dataset logging requires PostgreSQL/SQLite/MySQL."
  exit 1
fi

if [[ -z "${MLFLOW_TRACKING_URI:-}" ]]; then
  export MLFLOW_TRACKING_URI="http://${HOST}:${PORT}"
fi

if [[ -z "${MLFLOW_ARTIFACT_ROOT:-}" ]]; then
  mkdir -p "$ROOT_DIR/mlartifacts"
  export MLFLOW_ARTIFACT_ROOT="file://$ROOT_DIR/mlartifacts"
fi

mkdir -p "$ROOT_DIR/mlartifacts"

if [[ "$RUN_DB_UPGRADE" == "1" ]]; then
  echo "Initializing MLflow database schema..."
  python "$ROOT_DIR/scripts/init_mlflow_db.py" --backend-store-uri "$MLFLOW_BACKEND_STORE_URI"
fi

echo "Starting MLflow server"
echo "Tracking URI: ${MLFLOW_TRACKING_URI}"
echo "Backend store: ${MLFLOW_BACKEND_STORE_URI}"
echo "Artifact root: ${MLFLOW_ARTIFACT_ROOT}"

exec mlflow server \
  --host "$HOST" \
  --port "$PORT" \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --default-artifact-root "$MLFLOW_ARTIFACT_ROOT"
