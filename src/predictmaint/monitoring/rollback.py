"""Retour arrière : réattribue l'alias champion à une version antérieure et recharge l'API."""

import argparse
import logging
import os

import httpx
import mlflow
from mlflow.tracking import MlflowClient

from predictmaint.logging_config import setup_logging

logger = logging.getLogger("predictmaint.rollback")


def rollback(name: str, version: str) -> str:
    """Pointe l'alias champion vers `version` ; renvoie la version qui était champion avant."""
    client = MlflowClient()
    client.get_model_version(name, version)  # lève une erreur si la version n'existe pas
    previous = str(client.get_model_version_by_alias(name, "champion").version)
    client.set_registered_model_alias(name, "champion", version)
    logger.warning("Rollback du champion", extra={
        "event": "model_rollback", "model_name": name,
        "from_version": previous, "to_version": str(version),
    })
    return previous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="version à remettre en champion")
    parser.add_argument("--model-name", default="predictmaint")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    setup_logging()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    rollback(args.model_name, args.version)

    served = httpx.post(f"{args.api_url}/admin/reload", timeout=60).raise_for_status().json()
    logger.info("API rechargée", extra={
        "event": "rollback_done", "served_version": served["version"],
        "model_type": served["model_type"],
    })


if __name__ == "__main__":
    main()
