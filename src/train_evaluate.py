import argparse
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from .config import (
    DATA_PATH, PREDICTIONS_DIR, METRICS_DIR, PLOTS_DIR, MODELS_DIR,
    TEST_SIZE, VAL_SIZE, SEQUENCE_LENGTH, EPOCHS, BATCH_SIZE, ARIMA_ORDER
)
from .data_preprocessing import load_stock_data, chronological_split_indices
from .feature_engineering import add_technical_indicators, get_feature_columns
from .metrics import evaluate_predictions
from .arima_model import adf_report, train_arima_and_forecast
from .dl_models import prepare_deep_learning_data, train_single_dl_model, TF_IMPORT_ERROR
from .ensemble import simple_average, inverse_rmse_weights, weighted_average, stacked_ensemble
from . import visualization as viz


def align_series_by_dates(series, dates):
    return pd.Series(series, index=pd.DatetimeIndex(dates)).sort_index()


def json_safe(obj):
    """Convert NumPy/Pandas scalar objects into JSON-serializable Python types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def main(epochs=EPOCHS, sequence_length=SEQUENCE_LENGTH, batch_size=BATCH_SIZE, quick=False):
    if quick:
        epochs = min(epochs, 3)
        sequence_length = min(sequence_length, 30)

    for path in [PREDICTIONS_DIR, METRICS_DIR, PLOTS_DIR, MODELS_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("NIFTY50 STOCK PRICE PREDICTION: STATISTICAL + HIERARCHICAL DEEP LEARNING")
    print("=" * 90)

    raw_df = load_stock_data(DATA_PATH)
    feature_df = add_technical_indicators(raw_df)
    feature_cols = get_feature_columns(feature_df)

    print(f"Loaded data: {raw_df.shape[0]} clean rows")
    print(f"After feature engineering: {feature_df.shape[0]} rows, {len(feature_cols)} modelling features")
    print(f"Data range: {feature_df.index.min().date()} to {feature_df.index.max().date()}")

    val_start_idx, test_start_idx = chronological_split_indices(len(feature_df), TEST_SIZE, VAL_SIZE)
    train_end_date = feature_df.index[val_start_idx - 1]
    val_end_date = feature_df.index[test_start_idx - 1]
    print(f"Train end date: {train_end_date.date()}")
    print(f"Validation end date: {val_end_date.date()}")
    print(f"Test starts after: {val_end_date.date()}")

    viz.plot_original_close(raw_df)
    viz.plot_train_test_split(feature_df, train_end_date, val_end_date)
    viz.plot_technical_indicators(feature_df)

    close = feature_df["Close"]
    adf = adf_report(close)
    pd.DataFrame([adf]).to_csv(METRICS_DIR / "adf_stationarity_report.csv", index=False)
    with open(METRICS_DIR / "adf_stationarity_report.json", "w") as f:
        json.dump(adf, f, indent=2, default=json_safe)

    # ARIMA: train only on training block, forecast validation + test period.
    arima_horizon = len(feature_df) - val_start_idx
    _, arima_forecast_all = train_arima_and_forecast(close, val_start_idx, arima_horizon, order=ARIMA_ORDER)
    arima_val = arima_forecast_all[(arima_forecast_all.index > train_end_date) & (arima_forecast_all.index <= val_end_date)]
    arima_test = arima_forecast_all[arima_forecast_all.index > val_end_date]

    transformed = np.log(close).diff().dropna()
    viz.plot_arima_diagnostics(close, transformed, arima_test, close.loc[arima_test.index])

    dl_data = prepare_deep_learning_data(feature_df, feature_cols, sequence_length, train_end_date, val_end_date)
    y_val_actual = align_series_by_dates(dl_data["y_scaler"].inverse_transform(dl_data["y_val"].reshape(-1, 1)).reshape(-1), dl_data["dates_val"])
    y_test_actual = align_series_by_dates(dl_data["y_scaler"].inverse_transform(dl_data["y_test"].reshape(-1, 1)).reshape(-1), dl_data["dates_test"])

    base_model_names = ["RNN", "CNN", "LSTM", "GRU", "BiLSTM", "Hierarchical_DL"]
    val_predictions = pd.DataFrame({"Actual": y_val_actual})
    test_predictions = pd.DataFrame({"Actual": y_test_actual})
    histories = {}

    # Align ARIMA with the DL sequence target dates so every model is compared over the exact same test period.
    val_predictions["ARIMA"] = arima_val.reindex(val_predictions.index).ffill().bfill().values
    test_predictions["ARIMA"] = arima_test.reindex(test_predictions.index).ffill().bfill().values

    if TF_IMPORT_ERROR is not None:
        raise ImportError(f"TensorFlow is required for deep learning models but could not be loaded: {TF_IMPORT_ERROR}")

    for model_name in base_model_names:
        print("\n" + "-" * 80)
        print(f"Training {model_name}")
        print("-" * 80)
        _, history, pred_val, pred_test = train_single_dl_model(model_name, dl_data, epochs=epochs, batch_size=batch_size)
        histories[model_name] = history
        val_predictions[model_name] = pred_val
        test_predictions[model_name] = pred_test

    model_cols_for_ensemble = ["ARIMA"] + base_model_names
    test_predictions["Simple_Average_Ensemble"] = simple_average(test_predictions, model_cols_for_ensemble)
    weights = inverse_rmse_weights(y_val_actual.values, val_predictions, model_cols_for_ensemble)
    test_predictions["Weighted_Ensemble"] = weighted_average(test_predictions, weights)
    stacked_pred, _ = stacked_ensemble(y_val_actual.values, val_predictions, test_predictions, model_cols_for_ensemble)
    test_predictions["Stacked_Ensemble"] = stacked_pred

    with open(METRICS_DIR / "ensemble_weights.json", "w") as f:
        json.dump(weights, f, indent=2, default=json_safe)

    all_model_cols = model_cols_for_ensemble + ["Simple_Average_Ensemble", "Weighted_Ensemble", "Stacked_Ensemble"]
    metrics = [evaluate_predictions(test_predictions["Actual"], test_predictions[col], col) for col in all_model_cols]
    metrics_df = pd.DataFrame(metrics).sort_values("RMSE")

    pred_out = test_predictions.reset_index().rename(columns={"index": "Date"})
    pred_out.to_csv(PREDICTIONS_DIR / "all_model_predictions.csv", index=False)
    val_predictions.reset_index().rename(columns={"index": "Date"}).to_csv(PREDICTIONS_DIR / "validation_model_predictions.csv", index=False)
    metrics_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    viz.plot_loss_curves(histories)
    viz.plot_actual_vs_predicted(pred_out, all_model_cols)
    viz.plot_residuals(pred_out, all_model_cols)
    viz.plot_metric_bars(metrics_df)
    ranking_df = viz.plot_model_ranking(metrics_df)
    ranking_df.to_csv(METRICS_DIR / "model_ranking.csv", index=False)
    best_rmse_model = metrics_df.sort_values("RMSE").iloc[0]["Model"]
    viz.plot_best_model(pred_out, best_rmse_model)
    viz.plot_ensemble_comparison(pred_out, model_cols_for_ensemble, ["Simple_Average_Ensemble", "Weighted_Ensemble", "Stacked_Ensemble"])
    viz.plot_metric_heatmap(metrics_df)

    summary = {
        "Best model by RMSE": metrics_df.sort_values("RMSE").iloc[0]["Model"],
        "Best model by MAE": metrics_df.sort_values("MAE").iloc[0]["Model"],
        "Best model by MAPE": metrics_df.sort_values("MAPE").iloc[0]["Model"],
        "Best model by R2": metrics_df.sort_values("R2_Score", ascending=False).iloc[0]["Model"],
        "Best model by directional accuracy": metrics_df.sort_values("Directional_Accuracy", ascending=False).iloc[0]["Model"],
        "Final recommended model": ranking_df.iloc[0]["Model"],
    }
    with open(METRICS_DIR / "final_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=json_safe)

    print("\n" + "=" * 90)
    print("FINAL SUMMARY")
    print("=" * 90)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nPredictions saved to: {PREDICTIONS_DIR / 'all_model_predictions.csv'}")
    print(f"Metrics saved to: {METRICS_DIR / 'model_comparison.csv'}")
    print(f"Plots saved to: {PLOTS_DIR}")
    print(f"Models saved to: {MODELS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run complete NIFTY50 stock prediction project.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Training epochs for deep learning models")
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH, help="Past days used to predict next Close")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--quick", action="store_true", help="Small smoke-test mode with fewer epochs and shorter windows")
    args = parser.parse_args()
    main(args.epochs, args.sequence_length, args.batch_size, args.quick)
