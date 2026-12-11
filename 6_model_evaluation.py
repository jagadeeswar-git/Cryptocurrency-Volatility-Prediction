import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Feature dataset mariyu trained model ni load cheyadam
data = pd.read_csv("crypto_features.csv")
model = joblib.load("volatility_model.pkl")

# 2. Target (y) mariyu Features (X) prepare cheyadam
y = data["Target_Volatility"]
X = data.drop(columns=["Target_Volatility"]).select_dtypes(include=[np.number])

# 80% Train, 20% Test split (same as training)
split_index = int(len(data) * 0.8)
X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]
test_dates = pd.to_datetime(data["Date"].iloc[split_index:])

# 3. Predictions cheyadam
predictions = model.predict(X_test)

# 4. Evaluation Metrics calculate cheyadam
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("=== Model Evaluation Results ===")
print(f"Mean Absolute Error (MAE) : {mae:.6f}")
print(f"Root Mean Squared Error   : {rmse:.6f}")
print(f"R2 Score (Accuracy)       : {r2:.4f}")

# 5. Graph 1: Actual vs Predicted Volatility
plt.figure(figsize=(12, 6))
plt.plot(
    test_dates,
    y_test.values,
    label="Actual Volatility",
    color="blue",
    alpha=0.7,
)
plt.plot(
    test_dates,
    predictions,
    label="Predicted Volatility",
    color="red",
    linestyle="--",
)
plt.title("Actual vs Predicted Cryptocurrency Volatility")
plt.xlabel("Date")
plt.ylabel("Volatility")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("volatility_prediction_plot.png")
plt.show()
