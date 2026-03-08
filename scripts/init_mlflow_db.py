#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    env_path = Path(__file__).resolve().parents[1] / ".env"
    if env_path.exists():
        load_dotenv(env_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize or upgrade the MLflow SQL backend schema.")
    parser.add_argument(
        "--backend-store-uri",
        default=os.getenv("MLFLOW_BACKEND_STORE_URI"),
        help="SQLAlchemy backend store URI. Defaults to MLFLOW_BACKEND_STORE_URI.",
    )
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()
    if not args.backend_store_uri:
        raise SystemExit("Missing backend store URI. Set MLFLOW_BACKEND_STORE_URI or pass --backend-store-uri.")

    from mlflow.store.db.utils import _safe_initialize_tables, create_sqlalchemy_engine_with_retry

    engine = create_sqlalchemy_engine_with_retry(args.backend_store_uri)
    _safe_initialize_tables(engine)
    print(f"MLflow database is initialized: {args.backend_store_uri}")


if __name__ == "__main__":
    main()
