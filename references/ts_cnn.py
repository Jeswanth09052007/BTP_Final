import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, 
                           r2_score, mean_absolute_percentage_error,
                           explained_variance_score)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, SimpleRNN, LSTM, Conv1D, MaxPooling1D, Flatten, Bidirectional, GRU
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)

# Function to compute RSI
def compute_rsi(prices, period=14):
    """Calculate Relative Strength Index"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================
print("="*80)
print("STOCK MARKET PRICE PREDICTION - COMPLETE MODEL COMPARISON")
print("="*80)

# Load data
df = pd.read_csv('Sensex Dataset.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

print("\n1. DATA INFORMATION")
print("-"*40)
print(f"Dataset shape: {df.shape}")
print(f"Date range: {df.index.min()} to {df.index.max()}")
print(f"Columns: {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head())
print("\nLast 5 rows:")
print(df.tail())
print("\nMissing values:")
print(df.isnull().sum())

# Use Close price for prediction
data = df['Close'].values.reshape(-1, 1)

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================
print("\n2. FEATURE ENGINEERING")
print("-"*40)

# Create a copy for feature engineering
df_tech = df.copy()

# Technical indicators
df_tech['SMA_5'] = df_tech['Close'].rolling(window=5).mean()
df_tech['SMA_10'] = df_tech['Close'].rolling(window=10).mean()
df_tech['SMA_20'] = df_tech['Close'].rolling(window=20).mean()
df_tech['EMA_12'] = df_tech['Close'].ewm(span=12, adjust=False).mean()
df_tech['EMA_26'] = df_tech['Close'].ewm(span=26, adjust=False).mean()
df_tech['MACD'] = df_tech['EMA_12'] - df_tech['EMA_26']
df_tech['RSI'] = compute_rsi(df_tech['Close'], 14)
df_tech['Volume_Change'] = df_tech['Volume'].pct_change()
df_tech['Daily_Return'] = df_tech['Close'].pct_change()
df_tech['High_Low_Pct'] = (df_tech['High'] - df_tech['Low']) / df_tech['Close'] * 100
df_tech['Close_Open_Pct'] = (df_tech['Close'] - df_tech['Open']) / df_tech['Open'] * 100

# Drop NaN values (first 20 rows will have NaN due to rolling windows)
df_tech = df_tech.dropna()

print(f"Rows after dropping NaN: {len(df_tech)}")
print(f"Features created: {df_tech.shape[1]} columns")
print(f"Available features: {df_tech.columns.tolist()}")

# Select features for modeling
feature_columns = ['Close', 'High', 'Low', 'Open', 'Volume', 
                   'SMA_5', 'SMA_10', 'SMA_20', 'MACD', 'RSI', 
                   'Daily_Return', 'High_Low_Pct', 'Close_Open_Pct']

# Use only available features
available_features = [col for col in feature_columns if col in df_tech.columns]
data_multi = df_tech[available_features].values

print(f"\nUsing {len(available_features)} features: {available_features}")
print(f"Shape of feature matrix: {data_multi.shape}")

# ============================================================================
# 3. DATA SCALING AND SEQUENCE CREATION
# ============================================================================
print("\n3. DATA PREPARATION")
print("-"*40)

def create_sequences(data, seq_length):
    """Create sequences for time series prediction"""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length, 0])  # Predict Close price
    return np.array(X), np.array(y)

# Scale the data
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

# Scale features
data_scaled = scaler_X.fit_transform(data_multi)
# Scale target separately
target_scaled = scaler_y.fit_transform(data_multi[:, 0].reshape(-1, 1))

# Create sequences
sequence_length = 20  # Using 20 days of history
X, y = create_sequences(data_scaled, sequence_length)
y = y.reshape(-1, 1)

# Train-test split (80-20)
split_ratio = 0.8
split_idx = int(len(X) * split_ratio)

X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Sequence length: {sequence_length}")
print(f"Number of features: {X.shape[2]}")
print(f"Total sequences: {X.shape[0]}")
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# ============================================================================
# 4. METRICS DEFINITION
# ============================================================================
def calculate_all_metrics(y_true, y_pred, model_name):
    """Calculate comprehensive evaluation metrics"""
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    # Error metrics
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))) * 100
    
    # Goodness of fit
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (len(y_true) - 1) / (len(y_true) - 2)
    explained_var = explained_variance_score(y_true, y_pred)
    
    # Directional metrics
    actual_direction = np.diff(y_true)
    pred_direction = np.diff(y_pred)
    directional_accuracy = np.sum((actual_direction * pred_direction) > 0) / len(actual_direction) * 100 if len(actual_direction) > 0 else 0
    
    # Upward direction accuracy
    upward_idx = actual_direction > 0
    upward_correct = np.sum((actual_direction[upward_idx] * pred_direction[upward_idx]) > 0) if np.any(upward_idx) else 0
    upward_accuracy = (upward_correct / np.sum(upward_idx) * 100) if np.sum(upward_idx) > 0 else 0
    
    # Downward direction accuracy
    downward_idx = actual_direction < 0
    downward_correct = np.sum((actual_direction[downward_idx] * pred_direction[downward_idx]) > 0) if np.any(downward_idx) else 0
    downward_accuracy = (downward_correct / np.sum(downward_idx) * 100) if np.sum(downward_idx) > 0 else 0
    
    # Additional metrics
    max_error = np.max(np.abs(y_true - y_pred))
    median_absolute_error = np.median(np.abs(y_true - y_pred))
    
    # Theil's U statistic
    mse_true = np.mean(y_true[:-1]**2) if len(y_true) > 1 else 0
    mse_pred = np.mean(y_pred[:-1]**2) if len(y_pred) > 1 else 0
    denominator = np.sqrt(mse_true) + np.sqrt(mse_pred)
    theil_u = np.sqrt(np.mean((y_pred[:-1] - y_true[:-1])**2)) / denominator if denominator > 0 else 0
    
    metrics = {
        'Model': model_name,
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE (%)': mape,
        'SMAPE (%)': smape,
        'R² Score': r2,
        'Adj R²': adj_r2,
        'Explained Variance': explained_var,
        'Directional Accuracy (%)': directional_accuracy,
        'Upward Accuracy (%)': upward_accuracy,
        'Downward Accuracy (%)': downward_accuracy,
        'Max Error': max_error,
        'Median AE': median_absolute_error,
        "Theil's U": theil_u
    }
    
    return metrics

# ============================================================================
# 5. MODEL DEFINITIONS
# ============================================================================
def create_cnn_model(input_shape):
    """Create CNN model for time series"""
    model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        Conv1D(filters=32, kernel_size=3, activation='relu'),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        Flatten(),
        Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(1)
    ])
    return model

def create_rnn_model(input_shape):
    """Create Simple RNN model"""
    model = Sequential([
        SimpleRNN(64, activation='tanh', return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        SimpleRNN(32, activation='tanh', return_sequences=True),
        Dropout(0.2),
        SimpleRNN(16, activation='tanh'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    return model

def create_lstm_model(input_shape):
    """Create LSTM model"""
    model = Sequential([
        LSTM(64, activation='tanh', return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32, activation='tanh', return_sequences=True),
        Dropout(0.2),
        LSTM(16, activation='tanh'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    return model

def create_bilstm_model(input_shape):
    """Create Bidirectional LSTM model"""
    model = Sequential([
        Bidirectional(LSTM(64, activation='tanh', return_sequences=True), input_shape=input_shape),
        Dropout(0.2),
        Bidirectional(LSTM(32, activation='tanh', return_sequences=True)),
        Dropout(0.2),
        LSTM(16, activation='tanh'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    return model

def create_gru_model(input_shape):
    """Create GRU model"""
    model = Sequential([
        GRU(64, activation='tanh', return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        GRU(32, activation='tanh', return_sequences=True),
        Dropout(0.2),
        GRU(16, activation='tanh'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    return model

# ============================================================================
# 6. TRAINING AND EVALUATION FUNCTION
# ============================================================================
def train_and_evaluate(model, model_name, X_train, y_train, X_test, y_test, scaler_y):
    """Train model and evaluate performance"""
    print(f"\n{'='*60}")
    print(f"Training {model_name} Model")
    print(f"{'='*60}")
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.00001,
        verbose=1
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=50,  # Reduced for faster execution
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    # Make predictions
    y_train_pred = model.predict(X_train, verbose=0)
    y_test_pred = model.predict(X_test, verbose=0)
    
    # Inverse transform predictions
    y_train_actual = scaler_y.inverse_transform(y_train)
    y_test_actual = scaler_y.inverse_transform(y_test)
    y_train_pred_actual = scaler_y.inverse_transform(y_train_pred)
    y_test_pred_actual = scaler_y.inverse_transform(y_test_pred)
    
    # Calculate metrics
    train_metrics = calculate_all_metrics(y_train_actual, y_train_pred_actual, f"{model_name} (Train)")
    test_metrics = calculate_all_metrics(y_test_actual, y_test_pred_actual, f"{model_name} (Test)")
    
    return history, y_test_actual, y_test_pred_actual, train_metrics, test_metrics

# ============================================================================
# 7. TRAIN ALL MODELS
# ============================================================================
print("\n4. MODEL TRAINING AND EVALUATION")
print("="*80)

# Model configurations
models = {
    'CNN': create_cnn_model((sequence_length, X.shape[2])),
    'RNN': create_rnn_model((sequence_length, X.shape[2])),
    'LSTM': create_lstm_model((sequence_length, X.shape[2])),
    'BiLSTM': create_bilstm_model((sequence_length, X.shape[2])),
    'GRU': create_gru_model((sequence_length, X.shape[2]))
}

# Store results
histories = {}
predictions = {}
train_results = {}
test_results = {}

for model_name, model in models.items():
    try:
        history, y_actual, y_pred, train_metrics, test_metrics = train_and_evaluate(
            model, model_name, X_train, y_train, X_test, y_test, scaler_y
        )
        histories[model_name] = history
        predictions[model_name] = (y_actual, y_pred)
        train_results[model_name] = train_metrics
        test_results[model_name] = test_metrics
    except Exception as e:
        print(f"Error training {model_name}: {e}")

# ============================================================================
# 8. RESULTS COMPILATION
# ============================================================================
if test_results:
    print("\n" + "="*80)
    print("5. COMPREHENSIVE RESULTS")
    print("="*80)

    # Create results dataframes
    train_results_df = pd.DataFrame([train_results[model] for model in train_results.keys()])
    test_results_df = pd.DataFrame([test_results[model] for model in test_results.keys()])

    print("\n" + "="*60)
    print("TEST SET METRICS")
    print("="*60)
    print(test_results_df.to_string(index=False))

    # Find best model for each metric
    print("\n" + "="*60)
    print("BEST MODEL FOR EACH METRIC (TEST SET)")
    print("="*60)

    best_models = {}
    for metric in ['RMSE', 'MAE', 'MAPE (%)', 'R² Score', 'Directional Accuracy (%)']:
        if metric in test_results_df.columns:
            if metric in ['R² Score', 'Directional Accuracy (%)', 'Explained Variance']:
                best_idx = test_results_df[metric].idxmax()
            else:
                best_idx = test_results_df[metric].idxmin()
            best_models[metric] = test_results_df.iloc[best_idx]['Model']
            best_value = test_results_df.iloc[best_idx][metric]
            print(f"{metric:25s}: {best_models[metric]:15s} ({best_value:.4f})")

    # ============================================================================
    # 9. VISUALIZATIONS
    # ============================================================================
    print("\n6. GENERATING VISUALIZATIONS")
    print("-"*40)

    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(20, 24))

    # Plot 1: Training Loss Curves
    ax1 = fig.add_subplot(4, 2, 1)
    for model_name, history in histories.items():
        if history:
            ax1.plot(history.history['loss'], label=f"{model_name} Train", alpha=0.7)
            if 'val_loss' in history.history:
                ax1.plot(history.history['val_loss'], label=f"{model_name} Val", alpha=0.7, linestyle='--')
    ax1.set_title('Training Loss Curves (MSE)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Actual vs Predicted - Best Model
    best_da_idx = test_results_df['Directional Accuracy (%)'].idxmax()
    best_model_name = test_results_df.iloc[best_da_idx]['Model']
    y_actual, y_pred = predictions[best_model_name]

    ax2 = fig.add_subplot(4, 2, 2)
    ax2.plot(y_actual, label='Actual', color='black', linewidth=1.5, alpha=0.8)
    ax2.plot(y_pred, label=f'{best_model_name} Predicted', color='red', linewidth=1, alpha=0.7)
    ax2.set_title(f'Actual vs Predicted - {best_model_name} (Best DA: {test_results_df.iloc[best_da_idx]["Directional Accuracy (%)"]:.2f}%)', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel('Time Steps')
    ax2.set_ylabel('Sensex Close Price')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Directional Accuracy Comparison
    ax3 = fig.add_subplot(4, 2, 3)
    models_list = test_results_df['Model'].values
    da_scores = test_results_df['Directional Accuracy (%)'].values
    bars = ax3.bar(models_list, da_scores, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    ax3.set_title('Directional Accuracy Comparison', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Model')
    ax3.set_ylabel('Directional Accuracy (%)')
    ax3.set_ylim([0, 100])
    for bar, da in zip(bars, da_scores):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                 f'{da:.2f}%', ha='center', va='bottom', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')

    # Plot 4: R² Score Comparison
    ax5 = fig.add_subplot(4, 2, 4)
    r2_scores = test_results_df['R² Score'].values
    bars = ax5.bar(models_list, r2_scores, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    ax5.set_title('R² Score Comparison', fontsize=12, fontweight='bold')
    ax5.set_xlabel('Model')
    ax5.set_ylabel('R² Score')
    ax5.set_ylim([0, 1])
    ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    for bar, r2 in zip(bars, r2_scores):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                 f'{r2:.4f}', ha='center', va='bottom', fontsize=9)
    ax5.grid(True, alpha=0.3, axis='y')

    # Plot 5: Upward vs Downward Accuracy
    ax6 = fig.add_subplot(4, 2, 5)
    x = np.arange(len(models_list))
    upward_acc = test_results_df['Upward Accuracy (%)'].values
    downward_acc = test_results_df['Downward Accuracy (%)'].values

    ax6.bar(x - 0.2, upward_acc, 0.4, label='Upward Accuracy', color='green', alpha=0.7)
    ax6.bar(x + 0.2, downward_acc, 0.4, label='Downward Accuracy', color='red', alpha=0.7)
    ax6.set_title('Upward vs Downward Directional Accuracy', fontsize=12, fontweight='bold')
    ax6.set_xlabel('Model')
    ax6.set_ylabel('Accuracy (%)')
    ax6.set_xticks(x)
    ax6.set_xticklabels(models_list, rotation=45)
    ax6.set_ylim([0, 100])
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')

    # Plot 6: Error Metrics Heatmap
    ax7 = fig.add_subplot(4, 2, 6)
    error_metrics = test_results_df[['RMSE', 'MAE', 'MAPE (%)', 'SMAPE (%)']].copy()
    error_metrics_normalized = (error_metrics - error_metrics.min()) / (error_metrics.max() - error_metrics.min())
    sns.heatmap(error_metrics_normalized, annot=test_results_df[['RMSE', 'MAE', 'MAPE (%)', 'SMAPE (%)']].round(2), 
                fmt='.2f', cmap='YlOrRd', ax=ax7, xticklabels=['RMSE', 'MAE', 'MAPE', 'SMAPE'], 
                yticklabels=models_list)
    ax7.set_title('Error Metrics Heatmap (Values shown)', fontsize=12, fontweight='bold')

    # Plot 7: Prediction Error Distribution
    ax8 = fig.add_subplot(4, 2, 7)
    for model_name, (y_actual, y_pred) in predictions.items():
        errors = y_pred.flatten() - y_actual.flatten()
        ax8.hist(errors, bins=30, alpha=0.5, label=model_name)
    ax8.set_title('Prediction Error Distribution', fontsize=12, fontweight='bold')
    ax8.set_xlabel('Prediction Error')
    ax8.set_ylabel('Frequency')
    ax8.legend()
    ax8.grid(True, alpha=0.3)

    # Plot 8: Performance Summary Table
    ax9 = fig.add_subplot(4, 2, 8)
    ax9.axis('tight')
    ax9.axis('off')
    summary_table = test_results_df[['Model', 'RMSE', 'MAE', 'MAPE (%)', 'R² Score', 'Directional Accuracy (%)']].round(4)
    table = ax9.table(cellText=summary_table.values, colLabels=summary_table.columns,
                      cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    ax9.set_title('Performance Summary Table', fontsize=12, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig('sensex_all_models_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # ============================================================================
    # 10. DETAILED METRICS TABLE
    # ============================================================================
    print("\n" + "="*80)
    print("7. DETAILED METRICS TABLE")
    print("="*80)

    # Format the results for better display
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.float_format', '{:.4f}'.format)

    print("\nTEST SET METRICS (Detailed):")
    print(test_results_df.round(4).to_string(index=False))

    # Save results to CSV
    test_results_df.to_csv('sensex_model_results.csv', index=False)
    train_results_df.to_csv('sensex_model_results_train.csv', index=False)

    print("\n" + "="*80)
    print("RESULTS SAVED SUCCESSFULLY!")
    print("="*80)
    print("\nFiles created:")
    print("1. sensex_all_models_comparison.png - Visualization of all models")
    print("2. sensex_model_results.csv - Test set metrics")
    print("3. sensex_model_results_train.csv - Training set metrics")
    print("\n" + "="*80)
else:
    print("\nNo models were successfully trained. Please check the data preprocessing steps.")