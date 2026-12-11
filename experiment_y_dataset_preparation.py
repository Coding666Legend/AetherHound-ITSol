
import pandas as pd
from sklearn.model_selection import train_test_split

# Load extracted features
df = pd.read_csv("atherhound_rf_features.csv")

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Separate features and target
X = df.drop(
    ["sample_id", "anomaly_type"],
    axis=1
)

y = df["anomaly_type"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Save prepared dataset
prepared = X.copy()
prepared["anomaly_type"] = y

prepared.to_csv("atherhound_ml_dataset.csv", index=False)

print("\nDataset Preparation Completed!")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nClass distribution:")
print(y.value_counts())

print("\nTraining class distribution:")
print(y_train.value_counts())
