import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("crypto_data.csv")

# Display dataset information
print("Dataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

# 1. Bitcoin Closing Price
plt.figure(figsize=(12, 5))
plt.plot(data["Date"], data["Close"])
plt.title("Bitcoin Closing Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 2. Trading Volume
plt.figure(figsize=(12, 5))
plt.plot(data["Date"], data["Volume"])
plt.title("Bitcoin Trading Volume")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 3. Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    data[["Open", "High", "Low", "Close", "Volume"]].corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Cryptocurrency Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nEDA Completed Successfully!")