"""Métriques Prometheus de l'API : techniques et ML."""

from prometheus_client import Counter, Gauge, Histogram

# --- Techniques ---
HTTP_REQUESTS = Counter(
    "predictmaint_http_requests_total", "Requêtes HTTP traitées",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "predictmaint_http_request_duration_seconds", "Durée de traitement des requêtes",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0),
)

# --- ML ---
MODEL_INFO = Gauge(
    "predictmaint_model_info", "Modèle actuellement servi (valeur 1)",
    ["model_name", "model_version", "model_type"],
)
PREDICTIONS = Counter(
    "predictmaint_predictions_total", "Prédictions effectuées",
    ["model_version", "failure_predicted"],
)
FAILURE_PROBABILITY = Histogram(
    "predictmaint_failure_probability", "Distribution des probabilités de panne prédites",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

# Une distribution par variable d'entrée, avec des intervalles adaptés à son échelle
_BUCKETS = {
    "air_temp_k": (296, 298, 300, 302, 304, 306),
    "process_temp_k": (306, 308, 310, 312, 314),
    "rotational_speed_rpm": (1200, 1400, 1600, 1800, 2000, 2500),
    "torque_nm": (10, 20, 30, 40, 50, 60, 70),
    "tool_wear_min": (25, 50, 100, 150, 200, 250),
}
INPUT_VALUES = {
    feature: Histogram(f"predictmaint_input_{feature}", f"Distribution de {feature} reçu",
                       buckets=buckets)
    for feature, buckets in _BUCKETS.items()
}
INPUT_TYPE = Counter("predictmaint_input_type_total", "Mesures reçues par type de produit",
                     ["type"])


def set_model_info(name: str, version: str, model_type: str) -> None:
    """Déclare le modèle servi ; efface l'ancien après un rechargement."""
    MODEL_INFO.clear()
    MODEL_INFO.labels(model_name=name, model_version=version, model_type=model_type).set(1)


def record_prediction(reading, prediction) -> None:
    """Enregistre les entrées et la sortie d'une prédiction."""
    PREDICTIONS.labels(
        model_version=prediction.model_version,
        failure_predicted=str(prediction.failure_predicted).lower(),
    ).inc()
    FAILURE_PROBABILITY.observe(prediction.failure_probability)
    for feature, histogram in INPUT_VALUES.items():
        histogram.observe(getattr(reading, feature))
    INPUT_TYPE.labels(type=reading.type).inc()
