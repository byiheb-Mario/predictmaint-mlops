import numpy as np

from predictmaint.evaluation.metrics import choose_threshold, compute_metrics

Y_TRUE = np.array([0, 0, 0, 0, 1, 1])
PROBA_PARFAITES = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])


def test_seuil_separe_parfaitement_les_classes():
    seuil = choose_threshold(Y_TRUE, PROBA_PARFAITES)
    assert 0.4 < seuil <= 0.8


def test_metriques_parfaites():
    m = compute_metrics(Y_TRUE, PROBA_PARFAITES, threshold=0.5)
    assert m["recall"] == 1.0
    assert m["precision"] == 1.0
    assert m["pr_auc"] == 1.0
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 0, 0, 4)


def test_seuil_trop_haut_manque_des_pannes():
    m = compute_metrics(Y_TRUE, PROBA_PARFAITES, threshold=0.85)
    assert m["fn"] == 1
    assert m["recall"] == 0.5


def test_matrice_de_confusion_complete():
    m = compute_metrics(Y_TRUE, PROBA_PARFAITES, threshold=0.35)
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == len(Y_TRUE)
