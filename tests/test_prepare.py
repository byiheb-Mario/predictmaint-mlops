import pandas as pd

from predictmaint.preprocessing.prepare import split_dataset


def _donnees(n: int = 1000, taux_panne: float = 0.05):
    nb_pannes = int(n * taux_panne)
    X = pd.DataFrame({"x": range(n)})
    y = pd.Series([1] * nb_pannes + [0] * (n - nb_pannes), name="machine_failure")
    return X, y


def test_aucune_ligne_commune_ni_perdue():
    X, y = _donnees()
    s = split_dataset(X, y, 0.15, 0.15, 42)
    idx = [set(s[nom][0].index) for nom in ("train", "val", "test")]
    assert idx[0].isdisjoint(idx[1])
    assert idx[0].isdisjoint(idx[2])
    assert idx[1].isdisjoint(idx[2])
    assert len(idx[0] | idx[1] | idx[2]) == len(X)


def test_proportions_70_15_15():
    X, y = _donnees()
    s = split_dataset(X, y, 0.15, 0.15, 42)
    assert abs(len(s["train"][0]) - 700) <= 1
    assert abs(len(s["val"][0]) - 150) <= 1
    assert abs(len(s["test"][0]) - 150) <= 1


def test_taux_de_panne_conserve():
    X, y = _donnees()
    s = split_dataset(X, y, 0.15, 0.15, 42)
    for nom in ("train", "val", "test"):
        assert abs(s[nom][1].mean() - y.mean()) < 0.01


def test_separation_reproductible():
    X, y = _donnees()
    a = split_dataset(X, y, 0.15, 0.15, 42)
    b = split_dataset(X, y, 0.15, 0.15, 42)
    assert a["test"][0].index.equals(b["test"][0].index)