import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from predictmaint.preprocessing.features import FEATURES
from predictmaint.preprocessing.prepare import TARGET_COL, load_params, prepare, split_dataset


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



def _params(tmp_path, raw_path) -> dict:
    return {
        "raw_input_path": str(raw_path),
        "processed_dir": str(tmp_path / "processed"),
        "target": "Machine failure",
        "val_size": 0.15,
        "test_size": 0.15,
        "random_state": 42,
    }


def test_preparation_de_bout_en_bout(tmp_path, raw_df):
    raw_path = tmp_path / "raw.csv"
    raw_df.to_csv(raw_path, index=False)

    prepare(_params(tmp_path, raw_path))

    total = 0
    for nom in ("train", "val", "test"):
        df = pd.read_csv(tmp_path / "processed" / f"{nom}.csv")
        assert list(df.columns) == FEATURES + [TARGET_COL]
        total += len(df)
    assert total == len(raw_df)


def test_preparation_refuse_des_donnees_invalides(tmp_path, raw_df):
    raw_df.loc[0, "Torque"] = 150.0  # hors plage physique
    raw_path = tmp_path / "raw.csv"
    raw_df.to_csv(raw_path, index=False)

    with pytest.raises(SchemaErrors):
        prepare(_params(tmp_path, raw_path))


def test_lecture_des_parametres_de_preparation(tmp_path):
    config = tmp_path / "params.yaml"
    config.write_text("preparation:\n  random_state: 7\n", encoding="utf-8")
    assert load_params(str(config))["random_state"] == 7
