import pytest
from sklearn.datasets import make_classification

from predictmaint.training.models import MODEL_NAMES, build_model


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_chaque_modele_s_entraine_et_donne_des_probabilites(name):
    X, y = make_classification(n_samples=200, n_features=5, weights=[0.9], random_state=0)
    model = build_model(name, {}, random_state=0, pos_weight=9.0)
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (200,)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_modele_inconnu_rejete():
    with pytest.raises(ValueError):
        build_model("inconnu", {}, random_state=0, pos_weight=1.0)
