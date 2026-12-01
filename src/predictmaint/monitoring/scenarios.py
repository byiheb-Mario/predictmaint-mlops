"""Scénarios de dérive appliqués aux mesures brutes (colonnes AI4I)."""

import numpy as np
import pandas as pd

SCENARIOS = ["normal", "ete", "gamme", "capteur"]


def apply_scenario(raw: pd.DataFrame, scenario: str, rng: np.random.Generator) -> pd.DataFrame:
    """Retourne une copie des mesures modifiée selon le scénario de dérive."""
    df = raw.copy()
    if scenario == "normal":
        return df
    if scenario == "ete":
        # Atelier plus chaud : l'air et le procédé gagnent 5 K
        df["Air temperature"] += 5.0
        df["Process temperature"] += 5.0
        return df
    if scenario == "gamme":
        # Changement de gamme : L/M/H 60/30/10 -> 20/30/50
        df["Type"] = rng.choice(["L", "M", "H"], size=len(df), p=[0.2, 0.3, 0.5])
        return df
    if scenario == "capteur":
        # Capteur de couple défectueux : biais de +8 Nm et 3 % de valeurs aberrantes
        df["Torque"] = df["Torque"] + 8.0
        outliers = rng.random(len(df)) < 0.03
        df.loc[outliers, "Torque"] += rng.uniform(20, 40, outliers.sum())
        return df.round({"Torque": 1})
    raise ValueError(f"Scénario inconnu : {scenario}")
