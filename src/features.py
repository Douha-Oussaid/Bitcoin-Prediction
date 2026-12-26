import numpy as np
import pandas as pd

from .config import HORIZONS, WINDOWS


def sample_features(g):
    close = g["close"].to_numpy(np.float64)
    high = g["high"].to_numpy(np.float64)
    low = g["low"].to_numpy(np.float64)
    volume = g["volume"].to_numpy(np.float64)
    trades = g["trades"].to_numpy(np.float64)
    buy = g["tb_base_av"].to_numpy(np.float64)
    last = close[-1]
    returns = np.diff(close) / close[:-1]
    row = {"coin_index": g["coin_index"].iat[0]}
    for w in WINDOWS:
        c = close[-w:]
        v = volume[-w:]
        r = returns[-w:]
        row[f"ret_{w}"] = last / c[0] - 1
        row[f"ma_{w}"] = last / c.mean() - 1
        row[f"std_{w}"] = r.std() if len(r) else 0.0
        row[f"high_{w}"] = high[-w:].max() / last - 1
        row[f"low_{w}"] = low[-w:].min() / last - 1
        row[f"vol_{w}"] = v.mean() / (volume.mean() + 1e-9)
        row[f"trades_{w}"] = trades[-w:].mean() / (trades.mean() + 1e-9)
        row[f"buy_{w}"] = buy[-w:].sum() / (v.sum() + 1e-9)
    delta = np.diff(close[-15:])
    gain = delta[delta > 0].sum()
    loss = -delta[delta < 0].sum()
    row["rsi_14"] = gain / (gain + loss + 1e-12)
    return row


def build_features(x):
    ids, rows = [], []
    for sample_id, g in x.groupby("sample_id", sort=True):
        ids.append(sample_id)
        rows.append(sample_features(g))
    return pd.DataFrame(rows, index=pd.Index(ids, name="sample_id"))


def build_targets(x, y):
    last = x.groupby("sample_id")["close"].last()
    future = y.pivot(index="sample_id", columns="time", values="close")
    targets = future[HORIZONS].div(last, axis=0) - 1
    targets.columns = [f"h{h + 1}" for h in HORIZONS]
    return targets
