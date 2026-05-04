# =====================================
# 1️⃣ Import Libraries
# =====================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =====================================
# 2️⃣ Load and Clean Data
# =====================================

df = pd.read_csv("nifty50_historical_data.csv")

# Fix date parsing (since yours is dd-mm-yyyy)
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

df.set_index('Date', inplace=True)
df.sort_index(inplace=True)  # Make sure dates are in order

# Ensure Close column is numeric
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')

# Remove infinite and missing values
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

df = df[['Close']]

print("Missing values after cleaning:\n", df.isna().sum())
print(f"Data from {df.index[0]} to {df.index[-1]}")


# =====================================
# 3️⃣ Visualize Original Data
# =====================================

plt.figure(figsize=(10,5))
plt.plot(df['Close'])
plt.title("Closing Price")
plt.show()


# =====================================
# 4️⃣ ADF Test (Stationarity Check)
# =====================================

result = adfuller(df['Close'])

print("\nADF Statistic:", result[0])
print("p-value:", result[1])

if result[1] < 0.05:
    print("Series is stationary")
else:
    print("Series is NOT stationary")


# =====================================
# 5️⃣ TRY LOG TRANSFORMATION + DIFFERENCING
# =====================================

# First take log (to stabilize variance)
df['Log_Close'] = np.log(df['Close'])

# Then difference
df_diff = df['Log_Close'].diff().dropna()

# Test stationarity
result_diff = adfuller(df_diff)

print("\n--- After Log + Differencing ---")
print("ADF p-value:", result_diff[1])

if result_diff[1] < 0.05:
    print("✅ Series is NOW stationary!")
    use_log = True
else:
    print("❌ Still not stationary. Trying second difference...")
    df_diff2 = df_diff.diff().dropna()
    result_diff2 = adfuller(df_diff2)
    print("ADF p-value (2nd diff):", result_diff2[1])
    use_log = True
    df_diff = df_diff2  # Use second difference

# Plot the now-stationary series
plt.figure(figsize=(10,5))
plt.plot(df_diff)
plt.title("Stationary Series (Log Returns)")
plt.axhline(y=0, color='r', linestyle='--', alpha=0.3)
plt.show()


# =====================================
# 6️⃣ ACF and PACF (on stationary data)
# =====================================

plot_acf(df_diff, lags=40)
plt.show()

plot_pacf(df_diff, lags=40)
plt.show()


# =====================================
# 7️⃣ Train-Test Split
# =====================================

# IMPORTANT: We need to work with the stationary series for modeling
# But we'll transform back to prices for final comparison

# Create a dataframe with both original and transformed data
df_model = pd.DataFrame({
    'Price': df['Close'],
    'Log_Price': df['Log_Close'],
    'Stationary': df_diff  # This is what we'll model
})

# Remove the NaN from differencing
df_model = df_model.dropna()

train_size = int(len(df_model) * 0.8)

# Train on stationary data
train_stat = df_model['Stationary'][:train_size]
test_stat = df_model['Stationary'][train_size:]

# Also keep the actual prices for later comparison
train_price = df_model['Price'][:train_size]
test_price = df_model['Price'][train_size:]
last_train_price = train_price.iloc[-1]


# =====================================
# 8️⃣ Fit ARIMA Model
# Look at ACF/PACF to choose p and q
# =====================================

# Based on ACF/PACF plots, choose appropriate p and q
# For financial data, often small values work (0,1,2)
model = ARIMA(train_stat, order=(1,0,1))  # p=1, d=0 (already stationary), q=1
model_fit = model.fit()

print("\nModel Summary:\n")
print(model_fit.summary())


# =====================================
# 9️⃣ Forecast (on stationary scale)
# =====================================

pred_stat = model_fit.forecast(steps=len(test_stat))

# Transform back to original price scale
# We have: stationary = diff(log(price))
# So to get price: price = exp(log(prev_price) + stationary)

pred_prices = []
current_log = np.log(last_train_price)

for s in pred_stat:
    current_log = current_log + s
    pred_prices.append(np.exp(current_log))

pred_prices = np.array(pred_prices)


# =====================================
# 🔟 Evaluation
# =====================================

mae = mean_absolute_error(test_price, pred_prices)
rmse = np.sqrt(mean_squared_error(test_price, pred_prices))
mape = np.mean(np.abs((test_price - pred_prices) / test_price)) * 100

print("\n--- Model Performance ---")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")


# =====================================
# 1️⃣1️⃣ Plot Predictions
# =====================================

plt.figure(figsize=(12,6))

# Plot 1: Stationary scale
plt.subplot(2,1,1)
plt.plot(train_stat.index, train_stat, label='Train (Stationary)')
plt.plot(test_stat.index, test_stat, label='Actual (Stationary)')
plt.plot(test_stat.index, pred_stat, label='Predicted (Stationary)', color='red')
plt.title('Stationary Series: Actual vs Predicted')
plt.legend()
plt.axhline(y=0, color='gray', linestyle='--', alpha=0.3)

# Plot 2: Original price scale
plt.subplot(2,1,2)
plt.plot(train_price.index, train_price, label='Train Price', alpha=0.7)
plt.plot(test_price.index, test_price, label='Actual Price', alpha=0.7)
plt.plot(test_price.index, pred_prices, label='Predicted Price', color='red', linewidth=2)
plt.title('NIFTY50 Price: Actual vs Predicted')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# =====================================
# 1️⃣2️⃣ If still not stationary, try this:
# =====================================

if result_diff[1] >= 0.05:
    print("\n⚠️ Series still not stationary. Quick fix options:")
    print("1. Try more differencing (d=2 in ARIMA)")
    print("2. Your data might have a strong trend - try ARIMA with trend parameter")
    print("3. Check if data has outliers or missing periods")
    
    # Quick fix: Force stationarity with 2nd difference
    df_diff_fixed = df['Log_Close'].diff().diff().dropna()
    result_fixed = adfuller(df_diff_fixed)
    print(f"\nWith 2nd differencing, p-value: {result_fixed[1]}")