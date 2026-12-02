"""Entraînement, optimisation et suivi MLflow des modèles candidats."""

import logging
from pathlib import Path

import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import yaml
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from predictmaint.evaluation.metrics import choose_threshold, compute_metrics
from predictmaint.logging_config import setup_logging
from predictmaint.training.models import MODEL_NAMES, build_model, suggest_params

logger = logging.getLogger("predictmaint.training")


def load_params(path: str = "configs/params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["training"]


def load_split(path: str, target: str):
    df = pd.read_csv(path)
    return df.drop(columns=[target]), df[target]


def data_version_tags(lock_path: str = "dvc.lock") -> dict:
    """Empreintes DVC des jeux préparés : relie chaque run à une version des données."""
    with open(lock_path, encoding="utf-8") as f:
        outs = yaml.safe_load(f)["stages"]["prepare"]["outs"]
    return {f"data.{Path(o['path']).stem}_md5": o["md5"] for o in outs}


def optimize(name: str, X, y, p: dict, pos_weight: float) -> dict:
    """Recherche Optuna des hyperparamètres, en validation croisée stratifiée."""
    if name == "dummy":
        return {}
    cv = StratifiedKFold(n_splits=p["cv_folds"], shuffle=True, random_state=p["random_state"])

    def objective(trial):
        model = build_model(name, suggest_params(name, trial), p["random_state"], pos_weight)
        return cross_val_score(model, X, y, cv=cv, scoring="average_precision").mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=p["random_state"]),
    )
    study.optimize(objective, n_trials=p["n_trials"])
    logger.info("%s : meilleure PR-AUC en validation croisée = %.4f", name, study.best_value)
    # FixedTrial rejoue suggest_params avec les meilleures valeurs (constantes incluses)
    return suggest_params(name, optuna.trial.FixedTrial(study.best_params))


def train_candidate(name: str, data: dict, p: dict, pos_weight: float, tags: dict):
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    beta = p["f_beta"]

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(tags)
        params = optimize(name, X_train, y_train, p, pos_weight)

        model = build_model(name, params, p["random_state"], pos_weight)
        model.fit(X_train, y_train)

        proba_val = model.predict_proba(X_val)[:, 1]
        threshold = choose_threshold(y_val, proba_val, beta)
        metrics = compute_metrics(y_val, proba_val, threshold, beta)

        mlflow.log_params({"model": name, "threshold": threshold, **params})
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=infer_signature(X_val, proba_val),
            input_example=X_val.head(3),
        )
        logger.info("%s : PR-AUC val = %.4f, rappel = %.3f, précision = %.3f, seuil = %.3f",
                    name, metrics["pr_auc"], metrics["recall"], metrics["precision"], threshold)
        return run.info.run_id, model, threshold, metrics


def register_and_promote(p: dict, run_id: str, model_type: str, threshold: float,
                         X_test, y_test) -> None:
    """Enregistre le modèle ; il devient champion seulement s'il bat l'actuel sur le test."""
    name = p["registered_model_name"]
    client = MlflowClient()
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    client.set_model_version_tag(name, mv.version, "model_type", model_type)
    client.set_model_version_tag(name, mv.version, "threshold", str(threshold))

    new_model = mlflow.sklearn.load_model(f"models:/{name}/{mv.version}")
    new_score = average_precision_score(y_test, new_model.predict_proba(X_test)[:, 1])
    try:
        champion = client.get_model_version_by_alias(name, "champion")
        champ_model = mlflow.sklearn.load_model(f"models:/{name}@champion")
        champ_score = average_precision_score(y_test, champ_model.predict_proba(X_test)[:, 1])
    except MlflowException:
        champion, champ_score = None, float("-inf")

    if new_score > champ_score:
        client.set_registered_model_alias(name, "champion", mv.version)
        logger.info("Version %s promue champion (PR-AUC test %.4f > %s)", mv.version, new_score,
                    "aucun champion" if champion is None else f"{champ_score:.4f}")
    else:
        client.set_registered_model_alias(name, "challenger", mv.version)
        logger.info("Version %s gardée en challenger (PR-AUC test %.4f <= champion %.4f)",
                    mv.version, new_score, champ_score)


def run_training(p: dict, tags: dict) -> None:
    """Entraîne et compare les candidats, puis enregistre et promeut le meilleur."""
    mlflow.set_tracking_uri(p["tracking_uri"])
    mlflow.set_experiment(p["experiment_name"])

    data = {s: load_split(p[f"{s}_path"], p["target"]) for s in ("train", "val", "test")}
    y_train = data["train"][1]
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    results = {name: train_candidate(name, data, p, pos_weight, tags) for name in MODEL_NAMES}

    best = max(results, key=lambda n: results[n][3]["pr_auc"])
    run_id, model, threshold, _ = results[best]

    X_test, y_test = data["test"]
    proba_test = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, proba_test, threshold, p["f_beta"])
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tag("selected", "true")

    logger.info("Modèle retenu : %s | test : PR-AUC = %.4f, rappel = %.3f, précision = %.3f",
                best, test_metrics["pr_auc"], test_metrics["recall"], test_metrics["precision"])

    register_and_promote(p, run_id, best, threshold, X_test, y_test)


def main() -> None:
    setup_logging()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_training(load_params(), data_version_tags())


if __name__ == "__main__":
    main()
    setup_logging()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    p = load_params()
    mlflow.set_tracking_uri(p["tracking_uri"])
    mlflow.set_experiment(p["experiment_name"])

    data = {s: load_split(p[f"{s}_path"], p["target"]) for s in ("train", "val", "test")}
    y_train = data["train"][1]
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    tags = data_version_tags()

    results = {name: train_candidate(name, data, p, pos_weight, tags) for name in MODEL_NAMES}

    best = max(results, key=lambda n: results[n][3]["pr_auc"])
    run_id, model, threshold, _ = results[best]

    X_test, y_test = data["test"]
    proba_test = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, proba_test, threshold, p["f_beta"])
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tag("selected", "true")

    logger.info("Modèle retenu : %s | test : PR-AUC = %.4f, rappel = %.3f, précision = %.3f",
                best, test_metrics["pr_auc"], test_metrics["recall"], test_metrics["precision"])

    register_and_promote(p, run_id, best, threshold, X_test, y_test)


