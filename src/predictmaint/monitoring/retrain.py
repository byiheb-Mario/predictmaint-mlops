"""Réentraînement après une dérive de concept : nouvelles étiquettes, même pipeline."""

import argparse
import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml

from predictmaint.logging_config import setup_logging
from predictmaint.monitoring.performance import concept_drift_labels
from predictmaint.preprocessing.prepare import prepare
from predictmaint.training.train import run_training

logger = logging.getLogger("predictmaint.retrain")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/ai4i2020.csv")
    parser.add_argument("--out-dir", default="data/retrain/usure")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    setup_logging()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    params = yaml.safe_load(open("configs/params.yaml", encoding="utf-8"))

    # 1. Étiquettes à jour : les pannes d'usure remontées par la maintenance
    raw = pd.read_csv(args.raw)
    raw["Machine failure"] = concept_drift_labels(raw, np.random.default_rng(args.seed))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.csv"
    raw.to_csv(raw_path, index=False)
    logger.info("Données ré-étiquetées", extra={
        "event": "retrain_data", "failure_rate": round(float(raw["Machine failure"].mean()), 4),
    })

    # 2. Même préparation, dans un dossier séparé
    prepare({**params["preparation"], "raw_input_path": str(raw_path), "processed_dir": str(out)})

    # 3 et 4. Même entraînement, même règle de promotion
    training = {**params["training"],
                **{f"{s}_path": str(out / f"{s}.csv") for s in ("train", "val", "test")}}
    run_training(training, tags={"retrain.reason": "concept_drift_usure"})


if __name__ == "__main__":
    main()
