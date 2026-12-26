import joblib
import numpy as np
import pandas as pd

from .config import DATA_DIR, FEE, HORIZONS, MODEL_DIR, OUTPUT_DIR
from .data import load
from .features import build_features


def predict():
    OUTPUT_DIR.mkdir(exist_ok=True)
    models = joblib.load(MODEL_DIR / "models.joblib")
    features = build_features(load("test_x_df.csv"))
    preds = pd.DataFrame(
        {col: model.predict(features) for col, model in models.items()},
        index=features.index,
    )
    preds.to_csv(OUTPUT_DIR / "predictions.csv")

    values = preds.to_numpy()
    best = values.argmax(axis=1)
    decisions = pd.DataFrame({
        "buy_quantity": (values.max(axis=1) > FEE).astype(int),
        "sell_time": np.array(HORIZONS)[best],
    }, index=preds.index)

    template = pd.read_csv(DATA_DIR / "sample_submission.csv")
    submission = template[["sample_id"]].join(decisions, on="sample_id")
    submission[template.columns].to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"{len(submission)} prédictions enregistrées dans {OUTPUT_DIR}")
