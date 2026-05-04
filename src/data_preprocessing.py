import numpy as np
import pandas as pd
from pathlib import Path

COMMON_COLUMNS = {
    "date": "Date", "datetime": "Date", "time": "Date", "timestamp": "Date",
    "close": "Close", "adj close": "Close", "adj_close": "Close", "closing price": "Close",
    "open": "Open", "high": "High", "low": "Low", "volume": "Volume", "vol": "Volume"
}


def _normalize_column_name(col: str) -> str:
    key = str(col).strip().lower().replace("_", " ")
    return COMMON_COLUMNS.get(key, str(col).strip())


def load_stock_data(path: str | Path) -> pd.DataFrame:
    """Load NIFTY50 data and make it robust to blank rows and common column variations."""
    df = pd.read_csv(path)
    df.columns = [_normalize_column_name(c) for c in df.columns]

    if "Date" not in df.columns:
        raise ValueError(f"Could not find a Date column. Available columns: {df.columns.tolist()}")
    if "Close" not in df.columns:
        raise ValueError(f"Could not find a Close column. Available columns: {df.columns.tolist()}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["Open", "High", "Low"]:
        if col not in df.columns:
            df[col] = df["Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Date", "Close"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    df = df.set_index("Date")

    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    df[numeric_cols] = df[numeric_cols].ffill().bfill()
    df = df[numeric_cols]
    return df


def chronological_split_indices(n_rows: int, test_size: float = 0.20, val_size: float = 0.10):
    test_start = int(n_rows * (1 - test_size))
    val_start = int(n_rows * (1 - test_size - val_size))
    return val_start, test_start
