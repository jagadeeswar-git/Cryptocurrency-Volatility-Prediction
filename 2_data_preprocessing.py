import pandas as pd

# Load dataset
data = pd.read_csv("crypto_data.csv")

print("Original Dataset Shape:", data.shape)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Handle missing values
data = data.dropna()

# Convert Date column
data["Date"] = pd.to_datetime(data["Date"], utc=True)

# Sort data by date
data = data.sort_values("Date")

# Reset index
data = data.reset_index(drop=True)

# Save cleaned dataset
data.to_csv("crypto_data.csv", index=False)

print("\nData Preprocessing Completed!")

print("\nCleaned Dataset Shape:", data.shape)

print("\nFirst 5 Records:")
print(data.head())

print("\nMissing Values After Cleaning:")
print(data.isnull().sum())