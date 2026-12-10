
import pandas as pd
import numpy as np

# Load RF dataset
df = pd.read_csv("atherhound_rf_dataset.csv")

# Check required columns
required_columns = ["sample_id", "signal", "anomaly_type"]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required columns are missing from the dataset.")

# Extract features for each signal
features = df.groupby(
    ["sample_id", "anomaly_type"]
)["signal"].agg(
    mean="mean",
    maximum="max",
    minimum="min",
    standard_deviation="std"
).reset_index()

# Calculate RMS for each signal
rms_values = df.groupby(
    ["sample_id", "anomaly_type"]
)["signal"].apply(
    lambda x: np.sqrt(np.mean(x ** 2))
).reset_index(name="rms")

# Combine all features
features = features.merge(
    rms_values,
    on=["sample_id", "anomaly_type"]
)

# Save extracted features
features.to_csv("atherhound_rf_features.csv", index=False)

print("RF Feature Extraction Completed!")
print(features.head())
print("\nTotal feature records:", len(features))
