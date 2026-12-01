import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from predictmaint.preprocessing.schema import validate_raw


@pytest.fixture
def valid_df() -> pd.DataFrame:
    """Petit jeu de données valide, construit à la main."""
    return pd.DataFrame({
        "UID": [1, 2, 3],
        "Product ID": ["M14860", "L47181", "H29424"],
        "Type": ["M", "L", "H"],
        "Air temperature": [298.1, 298.2, 300.5],
        "Process temperature": [308.6, 308.7, 310.2],
        "Rotational speed": [1551, 1408, 1600],
        "Torque": [42.8, 46.3, 35.0],
        "Tool wear": [0, 3, 120],
        "Machine failure": [0, 0, 1],
        "TWF": [0, 0, 0],
        "HDF": [0, 0, 1],
        "PWF": [0, 0, 0],
        "OSF": [0, 0, 0],
        "RNF": [0, 0, 0],
    })


def test_donnees_valides_acceptees(valid_df):
    validate_raw(valid_df)


def test_colonne_manquante_rejetee(valid_df):
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df.drop(columns=["Torque"]))


def test_colonne_inattendue_rejetee(valid_df):
    valid_df["Capteur inconnu"] = 1.0
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)


def test_couple_hors_plage_rejete(valid_df):
    valid_df.loc[0, "Torque"] = 150.0
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)


def test_type_inconnu_rejete(valid_df):
    valid_df.loc[0, "Type"] = "X"
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)


def test_product_id_incoherent_avec_type_rejete(valid_df):
    valid_df.loc[0, "Product ID"] = "L14860"  # Type reste "M"
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)


def test_temperature_procede_inferieure_a_air_rejetee(valid_df):
    valid_df.loc[0, "Process temperature"] = 290.0
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)
