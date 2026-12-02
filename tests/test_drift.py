import mlflow
import numpy as np
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from predictmaint.monitoring import drift, performance, rollback
from predictmaint.preprocessing.features import FEATURES, build_features
from predictmaint.preprocessing.prepare import split_dataset
from predictmaint.serving.model_loader import LoadedModel
from predictmaint.training import train


@pytest.fixture
def reference(raw_df):
    return build_features(raw_df)


class _FauxModele:
    def predict_proba(self, X):
        return np.array([[0.1, 0.9]] * len(X))


# --- Dérive des données ---

def test_aucune_derive_sur_les_memes_donnees(reference):
    _, resume = drift.run_drift(reference, reference)
    assert resume["drifted_columns"] == []
    assert resume["alert"] is False


def test_derive_du_couple_detectee_et_alerte(raw_df, reference):
    decale = raw_df.copy()
    decale["Torque"] += 15
    _, resume = drift.run_drift(reference, build_features(decale))
    assert "torque_nm" in resume["drifted_columns"]
    assert resume["alert"] is True  # le couple est une variable clé


def test_lot_recent_construit_selon_le_scenario(raw_df):
    lot = drift.build_current_batch(raw_df, "ete", n=50, seed=0)
    assert len(lot) == 50
    assert list(lot.columns) == FEATURES


# --- Dérive de concept et performance ---

def test_concept_drift_ajoute_des_pannes_sans_toucher_aux_mesures(raw_df):
    raw = raw_df.copy()
    raw["Machine failure"] = 0
    raw["Tool wear"] = 180  # en pleine zone d'usure
    avant = raw.copy()
    y = performance.concept_drift_labels(raw, np.random.default_rng(0))
    assert 0 < y.mean() < 1
    assert raw.equals(avant)


def test_concept_drift_conserve_les_pannes_existantes(raw_df):
    y = performance.concept_drift_labels(raw_df, np.random.default_rng(0))
    assert (y >= raw_df["Machine failure"]).all()


def test_evaluation_d_un_scenario(raw_df, reference):
    modele = LoadedModel(_FauxModele(), "m", "1", "faux", threshold=0.5)
    r = performance.evaluate_scenario(modele, reference, raw_df, "capteur", seed=0)
    assert r["data_drift_alert"] is True
    assert r["alert_rate"] == 1.0
    assert r["recall"] == 1.0


def test_jeu_de_test_brut_retrouve(tmp_path, raw_df):
    raw_path = tmp_path / "raw.csv"
    raw_df.to_csv(raw_path, index=False)
    config = tmp_path / "params.yaml"
    config.write_text(
        "preparation:\n"
        f"  raw_input_path: {raw_path.as_posix()}\n"
        "  target: Machine failure\n"
        "  val_size: 0.15\n"
        "  test_size: 0.15\n"
        "  random_state: 42\n",
        encoding="utf-8",
    )
    test_raw = performance.load_test_raw(str(config))
    assert len(test_raw) == 30
    assert "Machine failure" in test_raw.columns


# --- Rollback ---

def test_rollback_remet_l_ancienne_version_en_champion(tmp_path, raw_df):
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    mlflow.set_experiment("tests")
    p = {"cv_folds": 2, "n_trials": 1, "f_beta": 2, "random_state": 0,
         "registered_model_name": "modele-test"}
    data = split_dataset(build_features(raw_df), raw_df["Machine failure"], 0.15, 0.15, 0)
    X_test, y_test = data["test"]
    for _ in range(2):
        run_id, _, seuil, _ = train.train_candidate("dummy", data, p, 5.0, {})
        train.register_and_promote(p, run_id, "dummy", seuil, X_test, y_test)

    client = MlflowClient()
    client.set_registered_model_alias("modele-test", "champion", "2")

    precedente = rollback.rollback("modele-test", "1")

    assert precedente == "2"
    assert int(client.get_model_version_by_alias("modele-test", "champion").version) == 1
    with pytest.raises(MlflowException):
        rollback.rollback("modele-test", "99")  # version inexistante
    assert int(client.get_model_version_by_alias("modele-test", "champion").version) == 1
    mlflow.set_tracking_uri("")
