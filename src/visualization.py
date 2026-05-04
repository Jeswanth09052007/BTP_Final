import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from .config import PLOTS_DIR


def _savefig(name):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / name, dpi=180, bbox_inches="tight")
    plt.close()


def plot_original_close(df):
    plt.figure(figsize=(12, 5))
    plt.plot(df.index, df["Close"])
    plt.title("Original NIFTY50 Close Price")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    _savefig("01_original_close_price.png")


def plot_train_test_split(df, train_end_date, val_end_date):
    plt.figure(figsize=(12, 5))
    train = df[df.index <= train_end_date]
    val = df[(df.index > train_end_date) & (df.index <= val_end_date)]
    test = df[df.index > val_end_date]
    plt.plot(train.index, train["Close"], label="Train")
    plt.plot(val.index, val["Close"], label="Validation")
    plt.plot(test.index, test["Close"], label="Test")
    plt.title("Chronological Train-Validation-Test Split")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.legend()
    _savefig("02_train_validation_test_split.png")


def plot_technical_indicators(df):
    plt.figure(figsize=(12, 5))
    for col in ["Close", "SMA_5", "SMA_10", "SMA_20"]:
        if col in df.columns:
            plt.plot(df.index, df[col], label=col)
    plt.title("Close Price with SMA Indicators")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    _savefig("03a_close_sma_indicators.png")

    if "MACD" in df.columns:
        plt.figure(figsize=(12, 4))
        plt.plot(df.index, df["MACD"], label="MACD")
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.title("MACD Indicator")
        plt.xlabel("Date")
        plt.ylabel("MACD")
        plt.legend()
        _savefig("03b_macd_indicator.png")

    if "RSI" in df.columns:
        plt.figure(figsize=(12, 4))
        plt.plot(df.index, df["RSI"], label="RSI")
        plt.axhline(70, linestyle="--", linewidth=1)
        plt.axhline(30, linestyle="--", linewidth=1)
        plt.title("RSI Indicator")
        plt.xlabel("Date")
        plt.ylabel("RSI")
        plt.legend()
        _savefig("03c_rsi_indicator.png")


def plot_arima_diagnostics(close, transformed, arima_pred, actual_test):
    plt.figure(figsize=(12, 4))
    plt.plot(transformed.index, transformed.values)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.title("Stationary Transformed Series: Log Differenced Close")
    _savefig("04a_arima_stationary_log_diff.png")

    fig = plt.figure(figsize=(10, 4))
    plot_acf(transformed.dropna(), lags=min(40, len(transformed.dropna()) // 2 - 1), ax=plt.gca())
    _savefig("04b_arima_acf.png")

    fig = plt.figure(figsize=(10, 4))
    plot_pacf(transformed.dropna(), lags=min(40, len(transformed.dropna()) // 2 - 1), ax=plt.gca(), method="ywm")
    _savefig("04c_arima_pacf.png")

    plt.figure(figsize=(12, 5))
    plt.plot(actual_test.index, actual_test.values, label="Actual")
    plt.plot(arima_pred.index, arima_pred.values, label="ARIMA Predicted")
    plt.title("ARIMA Actual vs Predicted")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.legend()
    _savefig("04d_arima_actual_vs_predicted.png")


def plot_loss_curves(histories):
    for name, history in histories.items():
        plt.figure(figsize=(8, 4))
        plt.plot(history.history.get("loss", []), label="Training Loss")
        plt.plot(history.history.get("val_loss", []), label="Validation Loss")
        plt.title(f"{name} Training and Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.legend()
        _savefig(f"05_loss_curve_{name}.png")

    plt.figure(figsize=(10, 5))
    for name, history in histories.items():
        plt.plot(history.history.get("val_loss", []), label=name)
    plt.title("Combined Validation Loss Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE Loss")
    plt.legend()
    _savefig("05_combined_validation_loss_comparison.png")


def plot_actual_vs_predicted(pred_df, model_cols):
    for col in model_cols:
        plt.figure(figsize=(12, 5))
        plt.plot(pred_df["Date"], pred_df["Actual"], label="Actual")
        plt.plot(pred_df["Date"], pred_df[col], label=f"{col} Predicted")
        plt.title(f"Actual vs Predicted - {col}")
        plt.xlabel("Date")
        plt.ylabel("Close Price")
        plt.legend()
        _savefig(f"06_actual_vs_predicted_{col}.png")

    plt.figure(figsize=(14, 7))
    plt.plot(pred_df["Date"], pred_df["Actual"], label="Actual", linewidth=2)
    for col in model_cols:
        plt.plot(pred_df["Date"], pred_df[col], label=col, alpha=0.8)
    plt.title("Combined Actual vs Predicted for All Models")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.legend(ncol=2)
    _savefig("07_combined_actual_vs_all_predictions.png")


def plot_residuals(pred_df, model_cols):
    for col in model_cols:
        residual = pred_df["Actual"] - pred_df[col]
        plt.figure(figsize=(12, 4))
        plt.plot(pred_df["Date"], residual)
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.title(f"Residual Plot - {col}")
        plt.xlabel("Date")
        plt.ylabel("Actual - Predicted")
        _savefig(f"08a_residual_plot_{col}.png")

        plt.figure(figsize=(8, 4))
        plt.hist(residual.dropna(), bins=40)
        plt.title(f"Error Distribution - {col}")
        plt.xlabel("Prediction Error")
        plt.ylabel("Frequency")
        _savefig(f"08b_error_histogram_{col}.png")


def plot_metric_bars(metrics_df):
    metrics = ["RMSE", "MAE", "MAPE", "R2_Score", "Directional_Accuracy"]
    for metric in metrics:
        plot_df = metrics_df.sort_values(metric, ascending=False if metric in ["R2_Score", "Directional_Accuracy"] else True)
        plt.figure(figsize=(11, 5))
        plt.bar(plot_df["Model"], plot_df[metric])
        plt.xticks(rotation=35, ha="right")
        plt.title(f"Model Comparison by {metric}")
        plt.ylabel(metric)
        _savefig(f"09_metric_comparison_{metric}.png")


def plot_model_ranking(metrics_df):
    rank_df = metrics_df.copy()
    lower_better = ["RMSE", "MAE", "MAPE", "SMAPE", "MSE"]
    higher_better = ["R2_Score", "Directional_Accuracy"]
    score = np.zeros(len(rank_df))
    for metric in lower_better:
        score += rank_df[metric].rank(ascending=True)
    for metric in higher_better:
        score += rank_df[metric].rank(ascending=False)
    rank_df["Overall_Rank_Score"] = score
    rank_df = rank_df.sort_values("Overall_Rank_Score")
    plt.figure(figsize=(11, 5))
    plt.bar(rank_df["Model"], rank_df["Overall_Rank_Score"])
    plt.xticks(rotation=35, ha="right")
    plt.title("Overall Model Ranking: Lower Score is Better")
    plt.ylabel("Aggregate Rank Score")
    _savefig("10_model_ranking_plot.png")
    return rank_df


def plot_best_model(pred_df, best_model):
    plt.figure(figsize=(12, 5))
    plt.plot(pred_df["Date"], pred_df["Actual"], label="Actual", linewidth=2)
    plt.plot(pred_df["Date"], pred_df[best_model], label=f"Best Model: {best_model}")
    plt.title(f"Best Model Actual vs Predicted - {best_model}")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.legend()
    _savefig("11_best_model_actual_vs_predicted.png")


def plot_ensemble_comparison(pred_df, base_cols, ensemble_cols):
    plt.figure(figsize=(14, 6))
    plt.plot(pred_df["Date"], pred_df["Actual"], label="Actual", linewidth=2)
    for col in base_cols:
        plt.plot(pred_df["Date"], pred_df[col], alpha=0.35, label=col)
    for col in ensemble_cols:
        plt.plot(pred_df["Date"], pred_df[col], linewidth=2, label=col)
    plt.title("Individual Models vs Ensemble Models")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.legend(ncol=2)
    _savefig("12_ensemble_comparison_plot.png")


def plot_metric_heatmap(metrics_df):
    numeric = metrics_df.set_index("Model")[["RMSE", "MAE", "MAPE", "SMAPE", "R2_Score", "Directional_Accuracy"]]
    normalized = numeric.copy()
    for col in normalized.columns:
        values = normalized[col].astype(float)
        if values.max() == values.min():
            normalized[col] = 0.5
        else:
            normalized[col] = (values - values.min()) / (values.max() - values.min())
    plt.figure(figsize=(10, 6))
    plt.imshow(normalized.values, aspect="auto")
    plt.colorbar(label="Normalized Metric Value")
    plt.xticks(range(len(normalized.columns)), normalized.columns, rotation=30, ha="right")
    plt.yticks(range(len(normalized.index)), normalized.index)
    plt.title("Prediction Error / Metric Heatmap")
    for i in range(normalized.shape[0]):
        for j in range(normalized.shape[1]):
            plt.text(j, i, f"{numeric.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    _savefig("13_prediction_error_metric_heatmap.png")
