import math

import pandas as pd

from predictmaint.preprocessing.features import FEATURES, build_features


def _ligne_brute() -> pd.DataFrame:
    return pd.DataFrame({
        "UID": [1],
        "Product ID": ["M14860"],
        "Type": ["M"],
        "Air temperature": [298.1],
        "Process temperature": [308.6],
        "Rotational speed": [1551],
        "Torque": [42.8],
        "Tool wear": [10],
        "Machine failure": [0],
        "TWF": [0], "HDF": [0], "PWF": [0], "OSF": [0], "RNF": [0],
    })


def test_colonnes_attendues_dans_le_bon_ordre():
    assert list(build_features(_ligne_brute()).columns) == FEATURES


def test_aucune_fuite_de_donnees():
    colonnes = build_features(_ligne_brute()).columns
    for interdite in ["UID", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]:
        assert interdite not in colonnes


def test_encodage_du_type():
    df = pd.concat([_ligne_brute()] * 3, ignore_index=True)
    df["Type"] = ["L", "M", "H"]
    assert build_features(df)["type"].tolist() == [0, 1, 2]


def test_calcul_des_variables_derivees():
    ligne = build_features(_ligne_brute()).iloc[0]
    assert math.isclose(ligne["temp_diff_k"], 10.5)
    assert math.isclose(ligne["power_w"], 42.8 * 1551 * 2 * math.pi / 60)
    assert math.isclose(ligne["strain_min_nm"], 428.0)
