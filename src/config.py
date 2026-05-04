from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "nifty50_historical_data.csv"
PLOTS_DIR = ROOT_DIR / "plots"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
METRICS_DIR = OUTPUTS_DIR / "metrics"
MODELS_DIR = OUTPUTS_DIR / "models"

RANDOM_SEED = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10
SEQUENCE_LENGTH = 60
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 8
LEARNING_RATE = 0.001
ARIMA_ORDER = (5, 1, 0)

MODEL_NAMES = [
    "ARIMA", "RNN", "CNN", "LSTM", "GRU", "BiLSTM", "Hierarchical_DL",
    "Simple_Average_Ensemble", "Weighted_Ensemble", "Stacked_Ensemble"
]
