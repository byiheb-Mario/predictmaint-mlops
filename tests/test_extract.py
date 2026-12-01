import json

import pandas as pd
import pytest

from predictmaint.ingestion import extract


class _FauxJeuUCI:
    """Imite l'objet renvoyé par ucimlrepo : dataset.data.original."""

    def __init__(self, df: pd.DataFrame):
        self.data = type("Data", (), {"original": df})()


def test_extraction_reussit_apres_deux_echecs_reseau(monkeypatch):
    df = pd.DataFrame({"a": [1, 2]})
    appels = {"n": 0}

    def faux_fetch(id):
        appels["n"] += 1
        if appels["n"] < 3:
            raise ConnectionError("réseau indisponible")
        return _FauxJeuUCI(df)

    monkeypatch.setattr(extract, "fetch_ucirepo", faux_fetch)
    monkeypatch.setattr(extract.time, "sleep", lambda s: None)  # pas d'attente réelle

    resultat = extract.fetch_dataset(601, max_retries=3, retry_delay=5)

    assert appels["n"] == 3
    assert resultat.equals(df)


def test_extraction_abandonne_apres_le_nombre_max_de_tentatives(monkeypatch):
    def faux_fetch(id):
        raise ConnectionError("réseau indisponible")

    monkeypatch.setattr(extract, "fetch_ucirepo", faux_fetch)
    monkeypatch.setattr(extract.time, "sleep", lambda s: None)

    with pytest.raises(ConnectionError):
        extract.fetch_dataset(601, max_retries=2, retry_delay=5)


def test_sauvegarde_des_donnees_brutes_et_metadonnees(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    sortie = tmp_path / "raw" / "donnees.csv"

    meta = extract.save_raw(df, str(sortie))

    assert sortie.exists()
    meta_fichier = json.loads((tmp_path / "raw" / "donnees.meta.json").read_text(encoding="utf-8"))
    assert meta_fichier == meta
    assert meta["rows"] == 3
    assert meta["columns"] == 2
    assert len(meta["sha256"]) == 64  # une empreinte SHA-256 fait 64 caractères


def test_lecture_des_parametres(tmp_path):
    config = tmp_path / "params.yaml"
    config.write_text("ingestion:\n  uci_dataset_id: 601\n", encoding="utf-8")
    assert extract.load_params(str(config))["uci_dataset_id"] == 601
