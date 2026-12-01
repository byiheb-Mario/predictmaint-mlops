import numpy as np
import pytest

from predictmaint.monitoring.scenarios import apply_scenario
from predictmaint.monitoring.simulate_traffic import to_payload
from predictmaint.serving.schemas import MachineReading


def test_normal_ne_change_rien(raw_df):
    assert apply_scenario(raw_df, "normal", np.random.default_rng(0)).equals(raw_df)


def test_ete_rechauffe_air_et_procede_de_5_kelvins(raw_df):
    out = apply_scenario(raw_df, "ete", np.random.default_rng(0))
    assert np.allclose(out["Air temperature"] - raw_df["Air temperature"], 5.0)
    assert np.allclose(out["Process temperature"] - raw_df["Process temperature"], 5.0)
    assert out["Torque"].equals(raw_df["Torque"])


def test_gamme_inverse_le_melange_des_types(raw_df):
    out = apply_scenario(raw_df, "gamme", np.random.default_rng(0))
    parts = out["Type"].value_counts(normalize=True)
    assert parts["H"] > parts["L"]


def test_capteur_biaise_le_couple(raw_df):
    out = apply_scenario(raw_df, "capteur", np.random.default_rng(0))
    assert (out["Torque"] - raw_df["Torque"]).min() >= 7.9
    assert out["Air temperature"].equals(raw_df["Air temperature"])


def test_l_original_n_est_jamais_modifie(raw_df):
    copie = raw_df.copy()
    apply_scenario(raw_df, "capteur", np.random.default_rng(0))
    assert raw_df.equals(copie)


def test_scenario_inconnu_rejete(raw_df):
    with pytest.raises(ValueError):
        apply_scenario(raw_df, "inconnu", np.random.default_rng(0))


def test_une_ligne_brute_devient_une_requete_valide(raw_df):
    payload = to_payload(raw_df.iloc[0])
    MachineReading(**payload)  # lève une erreur si le format ne convient pas à l'API
