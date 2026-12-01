import mlflow
import pytest
from mlflow.tracking import MlflowClient

from predictmaint.preprocessing.features import build_features
from predictmaint.preprocessing.prepare import split_dataset
from predictmaint.training import train

PARAMS = {
    "cv_folds": 2,
    "n_trials": 2,
    "f_beta": 2,
    "random_state": 0,
    "registered_model_name": "modele-test",
}


@pytest.fixture
def mlflow_temporaire(tmp_path):
    """MLflow sans serveur, dans un dossier temporaire propre à chaque test."""
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    mlflow.set_experiment("tests")
    yield
    mlflow.set_tracking_uri("")


@pytest.fixture
def data(raw_df) -> dict:
    X = build_features(raw_df)
    y = raw_df["Machine failure"]
    return split_dataset(X, y, 0.15, 0.15, 0)


@pytest.mark.parametrize("name", ["logreg", "lightgbm", "random_forest"])
def test_optuna_renvoie_des_hyperparametres(name, data):
    X, y = data["train"]
    params = train.optimize(name, X, y, PARAMS, pos_weight=5.0)
    assert isinstance(params, dict) and len(params) > 0


def test_le_modele_naif_n_a_rien_a_optimiser(data):
    X, y = data["train"]
    assert train.optimize("dummy", X, y, PARAMS, pos_weight=5.0) == {}


def test_un_run_mlflow_complet_est_enregistre(data, mlflow_temporaire):
    run_id, model, threshold, metrics = train.train_candidate(
        "logreg", data, PARAMS, pos_weight=5.0, tags={"data.test_md5": "abc"}
    )
    run = MlflowClient().get_run(run_id)
    assert "val_pr_auc" in run.data.metrics
    assert run.data.params["model"] == "logreg"
    assert run.data.tags["data.test_md5"] == "abc"
    assert 0.0 <= threshold <= 1.0


def test_regle_de_promotion_champion_challenger(data, mlflow_temporaire):
    X_test, y_test = data["test"]
    client = MlflowClient()
    name = PARAMS["registered_model_name"]

    run_1, _, seuil_1, _ = train.train_candidate("dummy", data, PARAMS, 5.0, {})
    train.register_and_promote(PARAMS, run_1, "dummy", seuil_1, X_test, y_test)
    assert int(client.get_model_version_by_alias(name, "champion").version) == 1

    # Même modèle, même score : ne bat pas le champion, reste challenger
    run_2, _, seuil_2, _ = train.train_candidate("dummy", data, PARAMS, 5.0, {})
    train.register_and_promote(PARAMS, run_2, "dummy", seuil_2, X_test, y_test)
    assert int(client.get_model_version_by_alias(name, "champion").version) == 1
    assert int(client.get_model_version_by_alias(name, "challenger").version) == 2


def test_empreintes_dvc_lues_depuis_le_lock(tmp_path):
    lock = tmp_path / "dvc.lock"
    lock.write_text(
        "stages:\n"
        "  prepare:\n"
        "    outs:\n"
        "    - path: data/processed/train.csv\n"
        "      md5: aaa111\n",
        encoding="utf-8",
    )
    assert train.data_version_tags(str(lock)) == {"data.train_md5": "aaa111"}
