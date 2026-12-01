"""Simule une machine-outil qui envoie ses mesures à l'API."""

import argparse
import logging
import time

import httpx
import numpy as np
import pandas as pd

from predictmaint.logging_config import setup_logging
from predictmaint.monitoring.scenarios import SCENARIOS, apply_scenario

logger = logging.getLogger("predictmaint.simulation")


def to_payload(row: pd.Series) -> dict:
    """Convertit une ligne brute AI4I au format attendu par POST /predict."""
    return {
        "type": row["Type"],
        "air_temp_k": float(row["Air temperature"]),
        "process_temp_k": float(row["Process temperature"]),
        "rotational_speed_rpm": int(row["Rotational speed"]),
        "torque_nm": float(row["Torque"]),
        "tool_wear_min": int(row["Tool wear"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=300, help="nombre de mesures à envoyer")
    parser.add_argument("--delay", type=float, default=0.2, help="pause entre deux envois (s)")
    parser.add_argument("--scenario", choices=SCENARIOS, default="normal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", default="data/raw/ai4i2020.csv")
    args = parser.parse_args()

    setup_logging()
    logging.getLogger("httpx").setLevel(logging.WARNING)  # coupe un log par requête
    rng = np.random.default_rng(args.seed)
    sample = pd.read_csv(args.raw).sample(n=args.n, random_state=args.seed)
    sample = apply_scenario(sample, args.scenario, rng)

    counts = {"ok": 0, "alerte": 0, "rejet": 0, "erreur": 0}
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for _, row in sample.iterrows():
            try:
                r = client.post("/predict", json=to_payload(row))
                if r.status_code == 200:
                    counts["alerte" if r.json()["failure_predicted"] else "ok"] += 1
                elif r.status_code == 422:
                    counts["rejet"] += 1
                else:
                    counts["erreur"] += 1
            except httpx.HTTPError:
                counts["erreur"] += 1
            time.sleep(args.delay)

    logger.info("Simulation terminée", extra={
        "event": "simulation_done", "scenario": args.scenario, "n": args.n, **counts,
    })


if __name__ == "__main__":
    main()
