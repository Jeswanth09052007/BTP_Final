import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from .config import ARIMA_ORDER, MODELS_DIR


def adf_report(close: pd.Series) -> dict:
    result = adfuller(close.dropna())
    log_close = np.log(close.dropna())
    diff = log_close.diff().dropna()
    diff_result = adfuller(diff)
    # Cast NumPy scalar values to native Python types so CSV/JSON writing
    # works cleanly on Python 3.12 and newer.
    return {
        "ADF_Statistic_Close": float(result[0]),
        "ADF_pvalue_Close": float(result[1]),
        "ADF_Statistic_LogDiff": float(diff_result[0]),
        "ADF_pvalue_LogDiff": float(diff_result[1]),
        "Close_Is_Stationary": bool(result[1] < 0.05),
        "LogDiff_Is_Stationary": bool(diff_result[1] < 0.05),
    }


def train_arima_and_forecast(close: pd.Series, train_end_idx: int, horizon: int, order=ARIMA_ORDER):
    """Fit ARIMA on chronological training close prices and forecast validation+test horizon."""
    train_close = close.iloc[:train_end_idx].astype(float)
    model = ARIMA(train_close, order=order)
    fitted = model.fit()
    forecast = fitted.forecast(steps=horizon)
    forecast.index = close.index[train_end_idx:train_end_idx + horizon]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        joblib.dump(fitted, MODELS_DIR / "arima_model.pkl")
    except Exception:
        pass
    return fitted, forecast
