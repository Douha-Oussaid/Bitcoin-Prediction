# Bitcoin Prediction

Prédiction du prix du Bitcoin sur les 120 prochaines minutes à partir des données à la minute, avec LightGBM.

## Données

Placer les CSV du dataset Kaggle « Bitcoin Prediction » dans `data/`.

## Utilisation

```bash
pip install -r requirements.txt
python main.py
```

## Résultats

À 120 minutes : MAE de 0.01019 contre 0.01028 pour un modèle naïf, et 55.8 % de précision de direction. Le signal prédictif est très faible.

![MAE par horizon](outputs/mae_par_horizon.png)