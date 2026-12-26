import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.model_selection import train_test_split

from .config import MODEL_DIR, OUTPUT_DIR, SEED
from .data import load
from .features import build_features, build_targets


def train():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    x = load("train_x_df.csv")
    features = build_features(x)
    targets = build_targets(x, load("train_y_df.csv")).loc[features.index]
    del x

    x_train, x_val, y_train, y_val = train_test_split(
        features, targets, test_size=0.2, random_state=SEED
    )

    models, results = {}, []
    for col in targets.columns:
        model = LGBMRegressor(
            objective="huber",
            alpha=0.01,
            n_estimators=1000,
            learning_rate=0.01,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=SEED,
            verbose=-1,
        )
        model.fit(
            x_train,
            y_train[col],
            eval_set=[(x_val, y_val[col])],
            eval_metric="l1",
            callbacks=[early_stopping(50, verbose=False)],
        )
        pred = model.predict(x_val)
        true = y_val[col].to_numpy()
        results.append({
            "horizon": int(col[1:]),
            "mae_model": np.abs(true - pred).mean(),
            "mae_baseline": np.abs(true).mean(),
            "direction_accuracy": (np.sign(pred) == np.sign(true)).mean(),
            "part_hausses": (true > 0).mean(),
        })
        models[col] = model

    joblib.dump(models, MODEL_DIR / "models.joblib")
    results = pd.DataFrame(results)
    results.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    print(results.to_string(index=False))

    plt.figure(figsize=(9, 5))
    plt.plot(results["horizon"], results["mae_model"], marker="o", label="LightGBM")
    plt.plot(results["horizon"], results["mae_baseline"], marker="x", label="Baseline")
    plt.xlabel("Horizon (minutes)")
    plt.ylabel("MAE du rendement")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mae_par_horizon.png", dpi=150)
    plt.close()
