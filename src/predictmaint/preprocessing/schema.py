"""Schéma de validation des données brutes AI4I 2020."""

import pandas as pd
import pandera as pa
from pandera import Check, Column

MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

raw_schema = pa.DataFrameSchema(
    columns={
        "UID": Column(int, unique=True),
        "Product ID": Column(str, Check.str_matches(r"^[LMH]\d{5}$"), unique=True),
        "Type": Column(str, Check.isin(["L", "M", "H"])),
        "Air temperature": Column(float, Check.in_range(290, 310)),
        "Process temperature": Column(float, Check.in_range(300, 320)),
        "Rotational speed": Column(int, Check.in_range(1000, 3000)),
        "Torque": Column(float, Check.in_range(0, 100)),
        "Tool wear": Column(int, Check.in_range(0, 300)),
        "Machine failure": Column(int, Check.isin([0, 1])),
        **{mode: Column(int, Check.isin([0, 1])) for mode in MODES},
    },
    checks=[
        Check(
            lambda df: df["Product ID"].str[0] == df["Type"],
            error="La première lettre de Product ID doit correspondre au Type",
        ),
        Check(
            lambda df: df["Process temperature"] > df["Air temperature"],
            error="La température du procédé doit dépasser celle de l'air",
        ),
    ],
    strict=True,
)


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Valide les données brutes ; lève SchemaErrors avec la liste de toutes les erreurs."""
    return raw_schema.validate(df, lazy=True)
