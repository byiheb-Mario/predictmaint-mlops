FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 : bibliothèque système requise par LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant qu'elles ne changent pas
COPY requirements-serving.txt .
RUN pip install -r requirements-serving.txt

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-deps .

# Ne pas tourner en administrateur dans le conteneur
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "predictmaint.serving.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
