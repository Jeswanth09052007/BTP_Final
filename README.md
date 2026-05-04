# Stock Price Prediction using Statistical Models and Hierarchical Deep Learning Models

## Objective

This BTP project predicts the NIFTY50 closing price using both statistical time-series modelling and deep learning. It trains individual models, compares them using multiple metrics, and then builds ensemble models to combine their predictions.

## Dataset

The project uses `data/nifty50_historical_data.csv`, which contains historical NIFTY50 market data with columns such as:

- Date
- Open
- High
- Low
- Close
- Volume

The preprocessing code automatically handles common column-name variations, blank rows, missing values, and missing `Volume` values.

## Models Used

### Statistical Model

- ARIMA using `statsmodels`
- ADF stationarity check
- Log transformation and differencing diagnostics
- ACF and PACF plots
- Forecasting on validation + test periods using chronological splitting

### Individual Deep Learning Models

- RNN
- CNN / 1D-CNN
- LSTM
- GRU
- BiLSTM

### Hierarchical Deep Learning Model

The hierarchical model is not only named hierarchically; it uses a meaningful layered architecture:

1. 1D-CNN layers extract local market patterns from technical indicators and price windows.
2. LSTM layers learn longer temporal dependencies.
3. GRU layers further compress sequential behaviour.
4. Dense layers generate the final next-day close-price prediction.

### Ensemble Models

The project includes three ensemble approaches:

1. `Simple_Average_Ensemble` — simple average of ARIMA and deep learning predictions.
2. `Weighted_Ensemble` — inverse-validation-RMSE weighted average.
3. `Stacked_Ensemble` — Ridge regression stacker trained on validation predictions.

## Why ARIMA is Used

ARIMA is a classical statistical forecasting model that captures trend and autocorrelation in a univariate time series. It is useful as a transparent baseline against neural networks. In this project, ARIMA uses the `Close` price and is compared directly with deep learning models on the same test period.

## Why Hierarchical Deep Learning is Used

Stock prices contain short-term local patterns and longer-term temporal dependencies. CNN layers are good at extracting local patterns, while LSTM/GRU layers are good at sequence learning. Combining them creates a stronger architecture than using a single model family alone.

## Why Chronological Split is Used

Stock prediction is a time-series problem. Random splitting would leak future information into the training set. This project uses chronological splitting:

- Training block: first 70%
- Validation block: next 10%
- Test block: final 20%

Scaling is fitted only on the training data, then applied to validation and test data to avoid future data leakage.

## Feature Engineering

The project creates useful market indicators:

- Daily Return
- SMA 5, SMA 10, SMA 20
- EMA 12, EMA 26
- MACD
- RSI
- Rolling volatility
- High-Low percentage
- Close-Open percentage
- Volume change

Missing values from rolling indicators are removed safely.

## Evaluation Metrics

Every model is compared using:

- MSE
- RMSE
- MAE
- MAPE
- SMAPE
- R² Score
- Directional Accuracy
- Upward Direction Accuracy
- Downward Direction Accuracy

## Folder Structure

```text
stock_prediction_project/
│
├── data/
│   └── nifty50_historical_data.csv
│
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── metrics.py
│   ├── arima_model.py
│   ├── dl_models.py
│   ├── ensemble.py
│   ├── visualization.py
│   └── train_evaluate.py
│
├── outputs/
│   ├── predictions/
│   ├── metrics/
│   └── models/
│
├── plots/
├── references/
├── requirements.txt
├── README.md
├── run_project.bat
└── run_project_quick.bat
```

## How to Run

### Windows, easiest method

Double-click:

```text
run_project.bat
```

For a fast smoke test, double-click:

```text
run_project_quick.bat
```

### Manual method

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
pip install -r requirements.txt
python -m src.train_evaluate
```

For a quick test:

```bash
python -m src.train_evaluate --quick
```

For custom training:

```bash
python -m src.train_evaluate --epochs 50 --sequence-length 60 --batch-size 32
```

## Generated Outputs

After successful execution, the project creates:

```text
outputs/metrics/model_comparison.csv
outputs/metrics/model_ranking.csv
outputs/metrics/final_summary.json
outputs/metrics/adf_stationarity_report.csv
outputs/metrics/ensemble_weights.json
outputs/predictions/all_model_predictions.csv
outputs/predictions/validation_model_predictions.csv
outputs/models/*.keras
outputs/models/*.pkl
plots/*.png
```

## Plots Generated

The code saves all major plots inside `plots/`, including:

- Original NIFTY50 close-price plot
- Train-validation-test split plot
- SMA, MACD, and RSI plots
- ARIMA stationary series, ACF, PACF, and actual-vs-predicted plots
- Training and validation loss curves for every deep learning model
- Individual actual-vs-predicted plots
- Combined actual-vs-predicted comparison plot
- Residual plots
- Error histograms
- Metric comparison bar charts
- Model ranking plot
- Best model plot
- Ensemble comparison plot
- Prediction error / metric heatmap

## Viva Explanation

This project follows a professional time-series workflow. First, the raw NIFTY50 data is cleaned and sorted by date. Technical indicators are created to help neural networks understand market behaviour beyond only the close price. The data is split chronologically to prevent future leakage. ARIMA is used as a statistical baseline because it models autocorrelation in close prices. RNN, CNN, LSTM, GRU, and BiLSTM are trained independently to compare different neural architectures. The hierarchical deep learning model combines CNN feature extraction with LSTM/GRU sequence learning. Finally, ensemble models combine the predictions of all individual models using simple averaging, validation-RMSE weighting, and stacked regression. The final recommended model is selected using an aggregate ranking across error, fit, and directional metrics.

## Important Note

Stock prediction is uncertain and affected by many external factors. This project is meant for academic and experimental BTP work, not financial advice.
