
import pandas as pd
from sklearn.model_selection import train_test_split

# Load extracted RF features
df = pd.read_csv("atherhound_rf_features.csv")
print("\nAvailable CSV columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

# Select input features
X = df[
    ["mean", "maximum", "minimum",
     "standard_deviation", "rms"]
]

# Select target labels
y = df["anomaly_type"]

# Split dataset into training and testing
print("\nOriginal label distribution:")
print("Actual columns:", df.columns.tolist())
print(df.head())
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# Save prepared dataset
prepared = X.copy()
prepared["anomaly_type"] = y

prepared.to_csv("atherhound_ml_dataset.csv", index=False)
print("\nAvailable CSV columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("Dataset Preparation Completed!")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("\nOriginal label distribution:")
print(y_train.value_counts())
print("\nTraining label distribution:")
print(y_train.value_counts())
