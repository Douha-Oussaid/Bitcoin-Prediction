import numpy as np
import pandas as pd

from .config import DATA_DIR

PRICE_COLS = ["open", "high", "low", "close", "volume", "trades", "tb_base_av"]


def load(name):
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Fichier manquant : {path}")
    header = pd.read_csv(path, nrows=0).columns
    cols = ["sample_id", "time", "coin_index"] + PRICE_COLS
    usecols = [c for c in cols if c in header]
    dtypes = {c: np.float32 for c in PRICE_COLS}
    df = pd.read_csv(path, usecols=usecols, dtype=dtypes)
    return df.sort_values(["sample_id", "time"], ignore_index=True)
