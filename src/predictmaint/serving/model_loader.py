"""Chargement du modèle depuis le Registry MLflow et prédiction."""

import logging
from dataclasses import dataclass

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from predictmaint.preprocessing.features import build_features
from predictmaint.serving.schemas import MachineReading, ModelInfo, Prediction

logger = logging.getLogger("predictmaint.serving")


@dataclass
class LoadedModel:
    """Un modèle chargé en mémoire, avec son identité et son seuil de décision."""

    model: object
    name: str
    version: str
    model_type: str
    threshold: float

    @classmethod
    def from_registry(cls, tracking_uri: str, name: str, alias: str = "champion") -> "LoadedModel":
        mlflow.set_tracking_uri(tracking_uri)
        version = MlflowClient().get_model_version_by_alias(name, alias)
        # On charge le numéro de version résolu, pas l'alias : identité garantie
        model = mlflow.sklearn.load_model(f"models:/{name}/{version.version}")
        loaded = cls(
            model=model,
            name=name,
            version=str(version.version),
            model_type=version.tags.get("model_type", "inconnu"),
            threshold=float(version.tags["threshold"]),
        )
        logger.info("Modèle chargé", extra={
            "event": "model_loaded",
            "model_name": name,
            "model_version": loaded.version,
            "model_type": loaded.model_type,
            "threshold": loaded.threshold,
        })
        return loaded

    def predict(self, reading: MachineReading) -> Prediction:
        X = build_features(reading.to_raw_frame())
        proba = float(self.model.predict_proba(X)[:, 1][0])
        return Prediction(
            failure_probability=proba,
            failure_predicted=proba >= self.threshold,
            threshold=self.threshold,
            model_version=self.version,
            model_type=self.model_type,
        )

    def info(self) -> ModelInfo:
        return ModelInfo(name=self.name, version=self.version,
                         model_type=self.model_type, threshold=self.threshold)
