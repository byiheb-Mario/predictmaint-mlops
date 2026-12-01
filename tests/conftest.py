import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Faux jeu brut AI4I valide : 200 lignes dont 30 pannes."""
    n, n_pannes = 200, 30
    rng = np.random.default_rng(0)
    types = rng.choice(["L", "M", "H"], n)
    air = rng.uniform(296, 304, n).round(1)
    return pd.DataFrame({
        "UID": np.arange(1, n + 1),
        "Product ID": [f"{t}{10000 + i}" for i, t in enumerate(types)],
        "Type": types,
        "Air temperature": air,
        "Process temperature": (air + rng.uniform(8, 12, n)).round(1),
        "Rotational speed": rng.integers(1200, 2800, n),
        "Torque": rng.uniform(5, 75, n).round(1),
        "Tool wear": rng.integers(0, 250, n),
        "Machine failure": [1] * n_pannes + [0] * (n - n_pannes),
        "TWF": [0] * n,
        "HDF": [0] * n,
        "PWF": [0] * n,
        "OSF": [0] * n,
        "RNF": [0] * n,
    })
