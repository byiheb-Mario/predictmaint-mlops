"""Modèles candidats et espaces de recherche Optuna."""

import optuna
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ["dummy", "logreg", "lightgbm", "random_forest"]


def build_model(name: str, params: dict, random_state: int, pos_weight: float):
    """Construit un modèle non entraîné à partir de son nom et de ses hyperparamètres."""
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000,
                                       random_state=random_state, **params)),
        ])
    if name == "lightgbm":
        return LGBMClassifier(scale_pos_weight=pos_weight, random_state=random_state,
                              verbose=-1, **params)
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced", random_state=random_state,
                                      n_jobs=-1, **params)
    raise ValueError(f"Modèle inconnu : {name}")


def suggest_params(name: str, trial: optuna.Trial) -> dict:
    """Plages d'hyperparamètres explorées par Optuna pour chaque modèle."""
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 100, log=True)}
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }
    return {}  # dummy : rien à optimiser
