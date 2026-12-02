"""Effet de chaque scénario sur la performance réelle du champion (étiquettes connues)."""

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from predictmaint.evaluation.metrics import compute_metrics
from predictmaint.logging_config import setup_logging
from predictmaint.monitoring.drift import run_drift
from predictmaint.monitoring.scenarios import SCENARIOS, apply_scenario
from predictmaint.preprocessing.features import build_features
from predictmaint.preprocessing.prepare import split_dataset
from predictmaint.serving.model_loader import LoadedModel

logger = logging.getLogger("predictmaint.performance")

CONCEPT_SCENARIO = "usure"


def load_test_raw(params_path: str = "configs/params.yaml") -> pd.DataFrame:
    """Lignes brutes du jeu de test, retrouvées grâce à la séparation reproductible."""
    p = yaml.safe_load(open(params_path, encoding="utf-8"))["preparation"]
    raw = pd.read_csv(p["raw_input_path"])
    X = build_features(raw)
    X_test, _ = split_dataset(X, raw[p["target"]], p["val_size"], p["test_size"],
                              p["random_state"])["test"]
    return raw.loc[X_test.index]


def concept_drift_labels(raw: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Outillage moins durable : pannes d'usure dès 160 min. Les mesures, elles, ne changent pas."""
    worn = raw["Tool wear"].between(160, 200)
    new_failures = worn & (rng.random(len(raw)) < 0.25)
    return (raw["Machine failure"].astype(bool) | new_failures).astype(int)


def evaluate_scenario(model: LoadedModel, reference: pd.DataFrame, test_raw: pd.DataFrame,
                      scenario: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    if scenario == CONCEPT_SCENARIO:
        batch, y = test_raw, concept_drift_labels(test_raw, rng)
    else:
        batch, y = apply_scenario(test_raw, scenario, rng), test_raw["Machine failure"]
    X = build_features(batch)
    _, drift = run_drift(reference, X)
    proba = model.model.predict_proba(X)[:, 1]
    m = compute_metrics(y, proba, model.threshold)
    return {
        "scenario": scenario,
        "data_drift_alert": drift["alert"],
        "drifted_columns": drift["drifted_columns"],
        "failure_rate": round(float(y.mean()), 4),
        "alert_rate": round(float((proba >= model.threshold).mean()), 4),
        "recall": round(m["recall"], 3),
        "precision": round(m["precision"], 3),
        "pr_auc": round(m["pr_auc"], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="reports/drift/performance.json")
    args = parser.parse_args()

    setup_logging()
    model = LoadedModel.from_registry(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
                                      "predictmaint", "champion")
    reference = pd.read_csv("data/processed/train.csv")
    test_raw = load_test_raw()

    results = [evaluate_scenario(model, reference, test_raw, s, args.seed)
               for s in SCENARIOS + [CONCEPT_SCENARIO]]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame(results).drop(columns="drifted_columns").to_string(index=False))
    logger.info("Évaluation des scénarios terminée", extra={
        "event": "performance_check", "model_version": model.version, "results": results,
    })


if __name__ == "__main__":
    main()
