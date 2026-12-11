import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Feature engineered dataset ni load cheyadam
data = pd.read_csv("crypto_features.csv")

# 2. Target (y) mariyu Features (X) ni separate cheyadam
y = data["Target_Volatility"]

# Numeric columns ni mathrame select cheyadam (Date, Symbol/Coin lanti text columns automatic ga skip avthayi)
X = data.drop(columns=["Target_Volatility"]).select_dtypes(include=[np.number])

print("Features used for training:", list(X.columns))

# 3. 80% Train, 20% Test ga split cheyadam
split_index = int(len(data) * 0.8)

X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

print(f"Training rows: {len(X_train)}, Testing rows: {len(X_test)}")

# 4. Random Forest Model initialize mariyu train cheyadam
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Test data meedha predictions cheyadam
predictions = model.predict(X_test)

# 6. Model performance metrics check cheyadam
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n--- Model Evaluation Results ---")
print(f"Mean Absolute Error (MAE): {mae:.6f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.6f}")
print(f"R2 Score: {r2:.4f}")

# 7. Actual vs Predicted values sample choodadam
comparison = pd.DataFrame({
    "Date": data["Date"].iloc[split_index:],
    "Actual_Volatility": y_test,
    "Predicted_Volatility": predictions,
})
print("\n--- Sample Predictions ---")
print(comparison.head(10))

# 8. Trained model ni save cheyadam
joblib.dump(model, "volatility_model.pkl")
print("\nModel saved successfully as volatility_model.pkl")