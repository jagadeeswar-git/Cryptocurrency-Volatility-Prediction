import yfinance as yf
import pandas as pd

# Cryptocurrency Name
crypto = "BTC-USD"

print("Downloading Cryptocurrency Dataset...")

# Download 5 years data
data = yf.Ticker(crypto).history(
    period="5y",
    interval="1d"
)

if data.empty:
    print("Dataset download failed!")

else:
    # Select required columns
    data = data[["Open", "High", "Low", "Close", "Volume"]]

    # Reset index
    data = data.reset_index()

    # Add cryptocurrency symbol
    data["Symbol"] = "BTC"

    # Save dataset
    data.to_csv("crypto_data.csv", index=False)

    print("Dataset downloaded successfully!")

    print("\nFirst 5 Records:")
    print(data.head())

    print("\nDataset Shape:")
    print(data.shape)

    print("\nDataset Columns:")
    print(data.columns)