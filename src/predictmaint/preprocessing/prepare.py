"""Préparation : validation, feature engineering et séparation train/val/test."""

import logging
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from predictmaint.preprocessing.features import build_features
from predictmaint.preprocessing.schema import validate_raw

logger = logging.getLogger("predictmaint.preparation")

TARGET_COL = "machine_failure"


def load_params(path: str = "configs/params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["preparation"]


def split_dataset(X: pd.DataFrame, y: pd.Series, val_size: float, test_size: float,
                  random_state: int) -> dict:
    """Sépare en train/val/test en conservant le taux de panne dans chaque jeu."""
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    # val_size est exprimé sur le jeu total : on le ramène au reste après le test
    val_relative = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_relative, stratify=y_temp, random_state=random_state
    )
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def prepare(params: dict) -> dict:
    raw = pd.read_csv(params["raw_input_path"])
    logger.info("Données brutes chargées : %d lignes", len(raw))

    raw = validate_raw(raw)
    logger.info("Validation du schéma réussie")

    X = build_features(raw)
    y = raw[params["target"]].rename(TARGET_COL)

    splits = split_dataset(X, y, params["val_size"], params["test_size"], params["random_state"])

    out_dir = Path(params["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (X_part, y_part) in splits.items():
        path = out_dir / f"{name}.csv"
        X_part.assign(**{TARGET_COL: y_part}).to_csv(path, index=False)
        logger.info("%s : %d lignes, taux de panne %.2f %% -> %s",
                    name, len(X_part), 100 * y_part.mean(), path)
    return splits


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    prepare(load_params())


if __name__ == "__main__":
    main()
