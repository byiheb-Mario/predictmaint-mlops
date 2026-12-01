"""Journalisation structurée en JSON, partagée par tous les composants."""

import json
import logging
from contextvars import ContextVar
from datetime import datetime, timezone

# Identifiant de la requête HTTP en cours (vide hors requête)
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

# Attributs internes de LogRecord, à ne pas recopier comme contexte
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    """Formate chaque log en une ligne JSON : date, niveau, composant, événement, contexte."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "component": record.name,
            "event": getattr(record, "event", None),
            "message": record.getMessage(),
        }
        request_id = request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        # Tout champ passé via extra={...} devient du contexte
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS and key != "event":
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Remplace la configuration de journalisation par une sortie JSON sur la console."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
