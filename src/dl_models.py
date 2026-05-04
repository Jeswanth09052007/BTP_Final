import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import random
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Dense, Dropout, SimpleRNN, LSTM, GRU, Bidirectional,
        Conv1D, MaxPooling1D, Flatten, BatchNormalization
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
except Exception as exc:  # pragma: no cover
    tf = None
    TF_IMPORT_ERROR = exc
else:
    TF_IMPORT_ERROR = None

from .config import RANDOM_SEED, BATCH_SIZE, EPOCHS, PATIENCE, LEARNING_RATE, MODELS_DIR


def set_global_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)


def create_sequences(values: np.ndarray, dates, sequence_length: int, target_col_idx: int):
    X, y, y_dates = [], [], []
    for i in range(sequence_length, len(values)):
        X.append(values[i-sequence_length:i])
        y.append(values[i, target_col_idx])
        y_dates.append(dates[i])
    return np.array(X), np.array(y), pd.DatetimeIndex(y_dates)


def prepare_deep_learning_data(feature_df, feature_columns, sequence_length, train_end_date, val_end_date):
    target_idx = feature_columns.index("Close")
    train_rows = feature_df.index <= train_end_date

    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_scaler.fit(feature_df.loc[train_rows, feature_columns].values)
    y_scaler.fit(feature_df.loc[train_rows, ["Close"]].values)

    scaled = x_scaler.transform(feature_df[feature_columns].values)
    # force scaled close target to use y scaler for exact inverse transform
    scaled[:, target_idx] = y_scaler.transform(feature_df[["Close"]].values).reshape(-1)

    X, y, target_dates = create_sequences(scaled, feature_df.index, sequence_length, target_idx)
    train_mask = target_dates <= train_end_date
    val_mask = (target_dates > train_end_date) & (target_dates <= val_end_date)
    test_mask = target_dates > val_end_date

    data = {
        "X_train": X[train_mask], "y_train": y[train_mask],
        "X_val": X[val_mask], "y_val": y[val_mask],
        "X_test": X[test_mask], "y_test": y[test_mask],
        "dates_train": target_dates[train_mask],
        "dates_val": target_dates[val_mask],
        "dates_test": target_dates[test_mask],
        "x_scaler": x_scaler, "y_scaler": y_scaler,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(x_scaler, MODELS_DIR / "feature_scaler.pkl")
    joblib.dump(y_scaler, MODELS_DIR / "target_scaler.pkl")
    return data


def _require_tf():
    if tf is None:
        raise ImportError(f"TensorFlow could not be imported: {TF_IMPORT_ERROR}")


def build_model(model_name, input_shape):
    _require_tf()
    name = model_name.lower()
    model = Sequential(name=model_name)
    if name == "rnn":
        model.add(SimpleRNN(64, activation="tanh", input_shape=input_shape))
        model.add(Dropout(0.2))
        model.add(Dense(32, activation="relu"))
    elif name == "cnn":
        model.add(Conv1D(64, 3, activation="relu", padding="same", input_shape=input_shape))
        model.add(BatchNormalization())
        model.add(MaxPooling1D(2))
        model.add(Conv1D(32, 3, activation="relu", padding="same"))
        model.add(Flatten())
        model.add(Dense(64, activation="relu"))
        model.add(Dropout(0.2))
    elif name == "lstm":
        model.add(LSTM(64, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(0.2))
        model.add(LSTM(32))
        model.add(Dense(32, activation="relu"))
    elif name == "gru":
        model.add(GRU(64, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(0.2))
        model.add(GRU(32))
        model.add(Dense(32, activation="relu"))
    elif name == "bilstm":
        model.add(Bidirectional(LSTM(64, return_sequences=True), input_shape=input_shape))
        model.add(Dropout(0.2))
        model.add(Bidirectional(LSTM(32)))
        model.add(Dense(32, activation="relu"))
    elif name == "hierarchical_dl":
        # Hierarchical architecture: local pattern extraction via CNN, followed by sequence learning via LSTM + GRU.
        model.add(Conv1D(96, 3, activation="relu", padding="same", input_shape=input_shape))
        model.add(BatchNormalization())
        model.add(Conv1D(64, 3, activation="relu", padding="same"))
        model.add(MaxPooling1D(2))
        model.add(LSTM(64, return_sequences=True))
        model.add(Dropout(0.25))
        model.add(GRU(32))
        model.add(Dense(64, activation="relu"))
        model.add(Dropout(0.2))
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss="mse", metrics=["mae"])
    return model


def train_single_dl_model(model_name, dl_data, epochs=EPOCHS, batch_size=BATCH_SIZE):
    set_global_seed()
    input_shape = dl_data["X_train"].shape[1:]
    model = build_model(model_name, input_shape)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{model_name}.keras"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, PATIENCE // 2), min_lr=1e-6),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(
        dl_data["X_train"], dl_data["y_train"],
        validation_data=(dl_data["X_val"], dl_data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
        shuffle=False,
    )
    pred_val_scaled = model.predict(dl_data["X_val"], verbose=0).reshape(-1, 1)
    pred_test_scaled = model.predict(dl_data["X_test"], verbose=0).reshape(-1, 1)
    pred_val = dl_data["y_scaler"].inverse_transform(pred_val_scaled).reshape(-1)
    pred_test = dl_data["y_scaler"].inverse_transform(pred_test_scaled).reshape(-1)
    return model, history, pred_val, pred_test
