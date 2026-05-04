import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["Daily_Return"] = data["Close"].pct_change()
    data["SMA_5"] = data["Close"].rolling(5).mean()
    data["SMA_10"] = data["Close"].rolling(10).mean()
    data["SMA_20"] = data["Close"].rolling(20).mean()
    data["EMA_12"] = data["Close"].ewm(span=12, adjust=False).mean()
    data["EMA_26"] = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = data["EMA_12"] - data["EMA_26"]
    data["RSI"] = compute_rsi(data["Close"], 14)
    data["Volatility"] = data["Daily_Return"].rolling(20).std()
    data["High_Low_Pct"] = ((data["High"] - data["Low"]) / data["Close"].replace(0, np.nan)) * 100
    data["Close_Open_Pct"] = ((data["Close"] - data["Open"]) / data["Open"].replace(0, np.nan)) * 100
    data["Volume_Change"] = data["Volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return data


def get_feature_columns(df: pd.DataFrame):
    preferred = [
        "Open", "High", "Low", "Close", "Volume", "Daily_Return", "SMA_5", "SMA_10",
        "SMA_20", "EMA_12", "EMA_26", "MACD", "RSI", "Volatility",
        "High_Low_Pct", "Close_Open_Pct", "Volume_Change"
    ]
    return [c for c in preferred if c in df.columns]
