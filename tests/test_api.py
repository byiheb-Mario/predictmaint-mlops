import numpy as np
import pytest
from fastapi.testclient import TestClient

from predictmaint.serving.main import create_app
from predictmaint.serving.model_loader import LoadedModel

MESURE = {
    "type": "L",
    "air_temp_k": 298.1,
    "process_temp_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 108,
}


class _FauxModele:
    """Renvoie toujours la même probabilité de panne."""

    def __init__(self, proba: float):
        self.proba = proba

    def predict_proba(self, X):
        return np.array([[1 - self.proba, self.proba]] * len(X))


def _chargeur(proba: float = 0.9, version: str = "7"):
    return lambda: LoadedModel(model=_FauxModele(proba), name="predictmaint",
                               version=version, model_type="faux", threshold=0.5)


def _chargeur_en_panne():
    raise ConnectionError("MLflow injoignable")


@pytest.fixture
def client():
    with TestClient(create_app(_chargeur())) as c:
        yield c


# --- Fonctionnement normal ---

def test_sante_ok(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info_du_modele(client):
    info = client.get("/model").json()
    assert info["version"] == "7"
    assert info["threshold"] == 0.5


def test_prediction_avec_alerte(client):
    r = client.post("/predict", json=MESURE)
    assert r.status_code == 200
    assert r.json()["failure_predicted"] is True
    assert r.json()["model_version"] == "7"


def test_prediction_sans_alerte_sous_le_seuil():
    with TestClient(create_app(_chargeur(proba=0.1))) as c:
        assert c.post("/predict", json=MESURE).json()["failure_predicted"] is False


# --- Entrées invalides : rejet 422 ---

@pytest.mark.parametrize("modification", [
    {"torque_nm": 150.0},           # hors plage
    {"type": "X"},                  # gamme inconnue
    {"process_temp_k": 295.0},      # procédé plus froid que l'air
    {"capteur_inconnu": 1},         # champ non prévu
])
def test_entree_invalide_rejetee(client, modification):
    assert client.post("/predict", json={**MESURE, **modification}).status_code == 422


def test_champ_manquant_rejete(client):
    mesure = {k: v for k, v in MESURE.items() if k != "torque_nm"}
    assert client.post("/predict", json=mesure).status_code == 422


# --- Cas d'erreur : modèle indisponible, rechargement ---

def test_sans_modele_l_api_repond_503():
    with TestClient(create_app(_chargeur_en_panne)) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=MESURE).status_code == 503


def test_rechargement_change_de_version():
    versions = iter(["1", "2"])

    def chargeur():
        return _chargeur(version=next(versions))()

    with TestClient(create_app(chargeur)) as c:
        assert c.get("/model").json()["version"] == "1"
        assert c.post("/admin/reload").json()["version"] == "2"
        assert c.post("/predict", json=MESURE).json()["model_version"] == "2"


def test_rechargement_rate_conserve_l_ancien_modele():
    appels = {"n": 0}

    def chargeur():
        appels["n"] += 1
        if appels["n"] > 1:
            raise ConnectionError("MLflow injoignable")
        return _chargeur(version="1")()

    with TestClient(create_app(chargeur)) as c:
        assert c.post("/admin/reload").status_code == 502
        assert c.get("/model").json()["version"] == "1"



def test_metriques_prometheus_exposees(client):
    client.post("/predict", json=MESURE)
    texte = client.get("/metrics").text
    assert 'predictmaint_predictions_total{failure_predicted="true",model_version="7"}' in texte
    assert "predictmaint_failure_probability_bucket" in texte
    assert 'predictmaint_http_requests_total{method="POST",path="/predict",status="200"}' in texte
    info = 'predictmaint_model_info{model_name="predictmaint",model_type="faux",model_version="7"}'
    assert f"{info} 1.0" in texte
