"""API REST de prédiction des pannes de la machine-outil."""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from predictmaint.logging_config import request_id_var, setup_logging
from predictmaint.serving import metrics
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

    def install_model(app: FastAPI, model: LoadedModel) -> None:
        app.state.model = model
        metrics.set_model_info(model.name, model.version, model.model_type)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(os.getenv("LOG_LEVEL", "INFO"))
        logger.info("Démarrage de l'API", extra={"event": "service_start"})
        app.state.model = None
        try:
            install_model(app, loader())
        except Exception:
            logger.exception("Chargement du modèle impossible au démarrage",
                             extra={"event": "model_load_error"})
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
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception:
            logger.exception("Erreur non gérée", extra={
                "event": "http_error", "method": request.method, "path": request.url.path,
            })
            raise
        finally:
            duration = time.perf_counter() - start
            route = request.scope.get("route")
            path = route.path if route else "non_routee"
            if path != "/metrics":
                metrics.HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
                metrics.HTTP_LATENCY.labels(request.method, path).observe(duration)
                logger.info("Requête traitée", extra={
                    "event": "http_request", "method": request.method, "path": path,
                    "status_code": status, "latency_ms": round(duration * 1000, 2),
                })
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

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/model", response_model=ModelInfo)
    def model_info(request: Request) -> ModelInfo:
        return current_model(request).info()

    @app.post("/predict", response_model=Prediction)
    def predict(reading: MachineReading, request: Request) -> Prediction:
        prediction = current_model(request).predict(reading)
        metrics.record_prediction(reading, prediction)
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
            raise HTTPException(
                status_code=502, detail=f"Rechargement impossible : {exc}"
            ) from exc
        install_model(request.app, new_model)
        logger.info("Modèle rechargé", extra={
            "event": "model_reloaded", "model_version": new_model.version,
        })
        return new_model.info()

    return app


app = create_app()
