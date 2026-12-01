"""Métriques d'évaluation et choix du seuil de décision."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true, y_proba, beta: float = 2.0) -> float:
    """Retourne le seuil de probabilité qui maximise le F-beta."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision et recall ont un élément de plus que thresholds : on l'ignore
    p, r = precision[:-1], recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f_beta = (1 + beta**2) * p * r / (beta**2 * p + r)
    f_beta = np.nan_to_num(f_beta)
    return float(thresholds[int(np.argmax(f_beta))])


def compute_metrics(y_true, y_proba, threshold: float, beta: float = 2.0) -> dict:
    """Calcule les métriques de classement (AUC) et de décision (au seuil donné)."""
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"f{beta:g}": float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }
