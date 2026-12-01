"""API REST de prédiction des pannes de la machine-outil."""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, Request

from predictmaint.logging_config import request_id_var, setup_logging
from predictmaint.serving.model_loader import LoadedModel
from predictmaint.serving.schemas import MachineReading, ModelInfo, Prediction

logger = logging.getLogger("predictmaint.serving")


def load_model_from_env() -> LoadedModel:
    """Charge le modèle désigné par les variables d'environnement."""
    return LoadedModel.from_registry(
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        name=os.getenv("MODEL_NAME", "predictmaint"),
        alias=os.getenv("MODEL_ALIAS", "champion"),
    )


def create_app(loader: Callable[[], LoadedModel] = load_model_from_env) -> FastAPI:
    """Construit l'application ; `loader` est remplaçable dans les tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(os.getenv("LOG_LEVEL", "INFO"))
        logger.info("Démarrage de l'API", extra={"event": "service_start"})
        try:
            app.state.model = loader()
        except Exception:
            logger.exception("Chargement du modèle impossible au démarrage",
                             extra={"event": "model_load_error"})
            app.state.model = None
        yield
        logger.info("Arrêt de l'API", extra={"event": "service_stop"})

    app = FastAPI(
        title="PredictMaint API",
        description="Prédiction des pannes d'une machine-outil (jeu AI4I 2020).",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            logger.info("Requête traitée", extra={
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            })
            return response
        except Exception:
            logger.exception("Erreur non gérée", extra={
                "event": "http_error", "method": request.method, "path": request.url.path,
            })
            raise
        finally:
            request_id_var.reset(token)

    def current_model(request: Request) -> LoadedModel:
        model = request.app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="Aucun modèle chargé")
        return model

    @app.get("/health")
    def health(request: Request) -> dict:
        current_model(request)
        return {"status": "ok"}

    @app.get("/model", response_model=ModelInfo)
    def model_info(request: Request) -> ModelInfo:
        return current_model(request).info()

    @app.post("/predict", response_model=Prediction)
    def predict(reading: MachineReading, request: Request) -> Prediction:
        prediction = current_model(request).predict(reading)
        logger.info("Prédiction effectuée", extra={
            "event": "prediction",
            **reading.model_dump(),
            "failure_probability": round(prediction.failure_probability, 4),
            "failure_predicted": prediction.failure_predicted,
            "model_version": prediction.model_version,
        })
        return prediction

    @app.post("/admin/reload", response_model=ModelInfo)
    def reload_model(request: Request) -> ModelInfo:
        try:
            new_model = loader()
        except Exception as exc:
            logger.exception("Rechargement impossible : le modèle actuel est conservé",
                             extra={"event": "model_reload_error"})
            raise HTTPException(status_code=502, detail=f"Rechargement impossible : {exc}") from exc
        request.app.state.model = new_model
        logger.info("Modèle rechargé", extra={
            "event": "model_reloaded", "model_version": new_model.version,
        })
        return new_model.info()

    return app


app = create_app()
