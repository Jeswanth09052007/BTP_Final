import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def mape(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    denom = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
    return np.mean(np.abs((y_true - y_pred) / denom)) * 100


def smape(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom = np.where(denom < 1e-9, 1e-9, denom)
    return np.mean(np.abs(y_true - y_pred) / denom) * 100


def directional_accuracies(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if len(y_true) < 2:
        return 0.0, 0.0, 0.0
    true_diff = np.diff(y_true)
    pred_diff = np.diff(y_pred)
    true_dir = np.sign(true_diff)
    pred_dir = np.sign(pred_diff)
    direction = np.mean(true_dir == pred_dir) * 100
    up_mask = true_diff > 0
    down_mask = true_diff < 0
    up_acc = np.mean(pred_diff[up_mask] > 0) * 100 if np.any(up_mask) else 0.0
    down_acc = np.mean(pred_diff[down_mask] < 0) * 100 if np.any(down_mask) else 0.0
    return direction, up_acc, down_acc


def evaluate_predictions(y_true, y_pred, model_name):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    da, up_da, down_da = directional_accuracies(y_true, y_pred)
    return {
        "Model": model_name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape(y_true, y_pred),
        "SMAPE": smape(y_true, y_pred),
        "R2_Score": r2,
        "Directional_Accuracy": da,
        "Upward_Direction_Accuracy": up_da,
        "Downward_Direction_Accuracy": down_da,
    }
