"""Détection de dérive des entrées : référence (entraînement) contre lot récent."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from predictmaint.logging_config import setup_logging
from predictmaint.monitoring.scenarios import SCENARIOS, apply_scenario
from predictmaint.preprocessing.features import build_features

logger = logging.getLogger("predictmaint.drift")

# Les entrées réellement reçues par l'API (les variables dérivées en découlent)
NUMERICAL = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
CATEGORICAL = ["type"]
KEY_FEATURES = ["torque_nm", "tool_wear_min"]  # variables clés du dossier de conception

DRIFT_SHARE_ALERT = 0.30  # alerte si plus de 30 % des variables dérivent
P_VALUE_THRESHOLD = 0.05


def run_drift(reference: pd.DataFrame, current: pd.DataFrame):
    """Compare chaque variable d'entrée ; renvoie le rapport Evidently et un résumé."""
    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    columns = NUMERICAL + CATEGORICAL
    report = Report([DataDriftPreset(
        columns=columns, drift_share=DRIFT_SHARE_ALERT,
        num_method="ks", cat_method="chisquare", threshold=P_VALUE_THRESHOLD,
    )])
    snapshot = report.run(
        current_data=Dataset.from_pandas(current[columns], data_definition=definition),
        reference_data=Dataset.from_pandas(reference[columns], data_definition=definition),
    )

    per_column = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if config["type"].endswith("ValueDrift"):
            p_value = float(metric["value"])
            per_column[config["column"]] = {
                "test": config["method"],
                "p_value": p_value,
                "drift": p_value < config["threshold"],
            }

    drifted = sorted(c for c, r in per_column.items() if r["drift"])
    share = len(drifted) / len(per_column)
    summary = {
        "n_reference": len(reference),
        "n_current": len(current),
        "drifted_columns": drifted,
        "drift_share": round(share, 3),
        "alert": share > DRIFT_SHARE_ALERT or any(c in drifted for c in KEY_FEATURES),
        "columns": per_column,
    }
    return snapshot, summary


def build_current_batch(raw: pd.DataFrame, scenario: str, n: int, seed: int) -> pd.DataFrame:
    """Prépare un lot « récent » : n mesures réelles, modifiées selon le scénario."""
    rng = np.random.default_rng(seed)
    sample = raw.sample(n=n, random_state=seed)
    return build_features(apply_scenario(sample, scenario, rng))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="normal")
    parser.add_argument("--n", type=int, default=1000, help="taille du lot récent")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference", default="data/processed/train.csv")
    parser.add_argument("--raw", default="data/raw/ai4i2020.csv")
    parser.add_argument("--out-dir", default="reports/drift")
    args = parser.parse_args()

    setup_logging()
    reference = pd.read_csv(args.reference)
    current = build_current_batch(pd.read_csv(args.raw), args.scenario, args.n, args.seed)

    snapshot, summary = run_drift(reference, current)
    summary["scenario"] = args.scenario

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_dir / f"drift_{args.scenario}.html"))
    (out_dir / f"drift_{args.scenario}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    log = logger.warning if summary["alert"] else logger.info
    log("Contrôle de dérive terminé", extra={
        "event": "drift_check", "scenario": args.scenario, "alert": summary["alert"],
        "drift_share": summary["drift_share"], "drifted_columns": summary["drifted_columns"],
    })


if __name__ == "__main__":
    main()
