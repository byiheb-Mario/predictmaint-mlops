"""Extraction du jeu AI4I 2020 depuis l'UCI Machine Learning Repository."""

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from ucimlrepo import fetch_ucirepo

logger = logging.getLogger("predictmaint.ingestion")


def load_params(path: str = "configs/params.yaml") -> dict:
    """Lit la section 'ingestion' du fichier de configuration."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["ingestion"]


def fetch_dataset(dataset_id: int, max_retries: int, retry_delay: float) -> pd.DataFrame:
    """Télécharge le jeu UCI, avec plusieurs tentatives en cas d'échec."""
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Extraction UCI id=%s, tentative %d/%d", dataset_id, attempt, max_retries)
            dataset = fetch_ucirepo(id=dataset_id)
            return dataset.data.original
        except Exception as exc:
            logger.warning("Échec de la tentative %d : %s", attempt, exc)
            if attempt == max_retries:
                logger.error("Extraction abandonnée après %d tentatives", max_retries)
                raise
            time.sleep(retry_delay)


def save_raw(df: pd.DataFrame, output_path: str) -> dict:
    """Enregistre la donnée brute et un fichier de métadonnées pour la traçabilité."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    metadata = {
        "source": "UCI ML Repository - AI4I 2020 (id 601)",
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Données brutes enregistrées : %s (%d lignes, %d colonnes)",
                path, metadata["rows"], metadata["columns"])
    return metadata


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    params = load_params()
    df = fetch_dataset(
        params["uci_dataset_id"],
        params["max_retries"],
        params["retry_delay_seconds"],
    )
    save_raw(df, params["raw_output_path"])


if __name__ == "__main__":
    main()
