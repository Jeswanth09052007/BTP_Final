import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from .metrics import evaluate_predictions
from .config import MODELS_DIR


def simple_average(prediction_frame: pd.DataFrame, model_cols):
    return prediction_frame[model_cols].mean(axis=1).values


def inverse_rmse_weights(y_val, val_predictions: pd.DataFrame, model_cols):
    rmses = []
    for col in model_cols:
        rmse = evaluate_predictions(y_val, val_predictions[col].values, col)["RMSE"]
        rmses.append(rmse)
    inv = 1 / (np.array(rmses) + 1e-9)
    weights = inv / inv.sum()
    return dict(zip(model_cols, weights))


def weighted_average(test_predictions: pd.DataFrame, weights: dict):
    out = np.zeros(len(test_predictions))
    for col, w in weights.items():
        out += test_predictions[col].values * w
    return out


def stacked_ensemble(y_val, val_predictions: pd.DataFrame, test_predictions: pd.DataFrame, model_cols):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0]))
    ])
    model.fit(val_predictions[model_cols].values, y_val)
    pred = model.predict(test_predictions[model_cols].values)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "stacked_ensemble_ridge.pkl")
    return pred, model
