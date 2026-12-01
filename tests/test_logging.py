import json
import logging

from predictmaint.logging_config import JsonFormatter, request_id_var


def _formater(**extra) -> dict:
    record = logging.makeLogRecord({
        "name": "predictmaint.test", "levelname": "INFO", "msg": "bonjour", **extra,
    })
    return json.loads(JsonFormatter().format(record))


def test_champs_obligatoires():
    log = _formater(event="prediction")
    assert log["level"] == "INFO"
    assert log["component"] == "predictmaint.test"
    assert log["event"] == "prediction"
    assert log["message"] == "bonjour"
    assert "timestamp" in log


def test_le_contexte_est_recopie():
    log = _formater(event="prediction", model_version="3", latency_ms=12.5)
    assert log["model_version"] == "3"
    assert log["latency_ms"] == 12.5


def test_identifiant_de_requete_ajoute():
    jeton = request_id_var.set("abc-123")
    try:
        assert _formater()["request_id"] == "abc-123"
    finally:
        request_id_var.reset(jeton)
