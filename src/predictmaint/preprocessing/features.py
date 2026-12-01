"""Feature engineering partagé entre l'entraînement et l'API."""

import numpy as np
import pandas as pd

# Noms bruts -> noms courts avec unité (plus pratiques dans le code et l'API)
RENOMMAGE = {
    "Type": "type",
    "Air temperature": "air_temp_k",
    "Process temperature": "process_temp_k",
    "Rotational speed": "rotational_speed_rpm",
    "Torque": "torque_nm",
    "Tool wear": "tool_wear_min",
}

# Encodage ordinal : L, M, H = qualité basse, moyenne, haute
TYPE_ORDINAL = {"L": 0, "M": 1, "H": 2}

FEATURES = [
    "type",
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",
    "power_w",
    "strain_min_nm",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construit les variables du modèle à partir des colonnes brutes."""
    out = df[list(RENOMMAGE)].rename(columns=RENOMMAGE)
    out["type"] = out["type"].map(TYPE_ORDINAL)
    out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]
    out["power_w"] = out["torque_nm"] * out["rotational_speed_rpm"] * 2 * np.pi / 60
    out["strain_min_nm"] = out["tool_wear_min"] * out["torque_nm"]
    return out[FEATURES]
