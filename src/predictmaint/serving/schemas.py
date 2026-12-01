"""Contrat d'entrée et de sortie de l'API de prédiction."""

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class MachineReading(BaseModel):
    """Une mesure envoyée par la machine-outil."""

    model_config = ConfigDict(
        extra="forbid",  # refuse tout champ inconnu
        json_schema_extra={
            "example": {
                "type": "L",
                "air_temp_k": 298.1,
                "process_temp_k": 308.6,
                "rotational_speed_rpm": 1551,
                "torque_nm": 42.8,
                "tool_wear_min": 108,
            }
        },
    )

    type: Literal["L", "M", "H"] = Field(description="Gamme de produit : L, M ou H")
    air_temp_k: float = Field(ge=290, le=310, description="Température de l'air (K)")
    process_temp_k: float = Field(ge=300, le=320, description="Température du procédé (K)")
    rotational_speed_rpm: int = Field(ge=1000, le=3000, description="Vitesse de rotation (tr/min)")
    torque_nm: float = Field(ge=0, le=100, description="Couple (Nm)")
    tool_wear_min: int = Field(ge=0, le=300, description="Usure de l'outil (min)")

    @model_validator(mode="after")
    def process_plus_chaud_que_air(self):
        if self.process_temp_k <= self.air_temp_k:
            raise ValueError("process_temp_k doit être supérieure à air_temp_k")
        return self

    def to_raw_frame(self) -> pd.DataFrame:
        """Convertit la mesure au format brut attendu par build_features."""
        return pd.DataFrame([{
            "Type": self.type,
            "Air temperature": self.air_temp_k,
            "Process temperature": self.process_temp_k,
            "Rotational speed": self.rotational_speed_rpm,
            "Torque": self.torque_nm,
            "Tool wear": self.tool_wear_min,
        }])


class Prediction(BaseModel):
    """Réponse de l'API pour une mesure."""

    failure_probability: float = Field(description="Probabilité de panne estimée")
    failure_predicted: bool = Field(description="Alerte : probabilité >= seuil")
    threshold: float = Field(description="Seuil de décision du modèle")
    model_version: str = Field(description="Version du modèle dans le Registry MLflow")
    model_type: str = Field(description="Famille du modèle (ex. random_forest)")


class ModelInfo(BaseModel):
    """Identification du modèle actuellement servi."""

    name: str
    version: str
    model_type: str
    threshold: float
