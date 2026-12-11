import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv("crypto_data.csv")

print("Original Dataset Shape:", data.shape)

# Convert Date column
data["Date"] = pd.to_datetime(data["Date"], utc=True)

# Sort data by date
data = data.sort_values("Date")

# 1. Daily Returns
data["Daily_Return"] = data["Close"].pct_change()

# 2. Price Change
data["Price_Change"] = data["Close"] - data["Open"]

# 3. High Low Difference
data["High_Low_Diff"] = data["High"] - data["Low"]

# 4. Moving Average
data["MA_7"] = data["Close"].rolling(window=7).mean()
data["MA_14"] = data["Close"].rolling(window=14).mean()
data["MA_30"] = data["Close"].rolling(window=30).mean()

# 5. Volatility Calculation
data["Volatility_7"] = data["Daily_Return"].rolling(window=7).std()

data["Volatility_14"] = data["Daily_Return"].rolling(window=14).std()

data["Volatility_30"] = data["Daily_Return"].rolling(window=30).std()

# 6. Volume Change
data["Volume_Change"] = data["Volume"].pct_change()

# 7. Target: Next 7 Days Volatility
data["Target_Volatility"] = (
    data["Daily_Return"].rolling(window=7).std().shift(-7)
)

# Handle missing and infinite values
data = data.replace([np.inf, -np.inf], np.nan)

data = data.dropna()

# Save feature dataset
data.to_csv("crypto_features.csv", index=False)

print("\nFeature Engineering Completed!")

print("\nNew Dataset Shape:", data.shape)

print("\nFeature Columns:")
print(data.columns)

print("\nFirst 5 Records:")
print(data.head())

print("\nDataset saved as crypto_features.csv")