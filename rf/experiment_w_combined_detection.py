
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load combined RF dataset
df = pd.read_csv("atherhound_rf_dataset.csv")

fs = 5000
window_size = 500

results = []

# Analyze each signal separately
for sample_id, group in df.groupby("sample_id"):

    group = group.sort_values("time")
    signal = group["signal"].to_numpy()

    for start in range(0, len(signal), window_size):

        segment = signal[start:start + window_size]

        if len(segment) < window_size:
            continue

        # Feature 1: Amplitude
        max_amplitude = np.max(np.abs(segment))

        # Feature 2: Noise variation
        signal_std = np.std(segment)

        # Feature 3: Frequency estimation
        crossings = np.where(
            (segment[:-1] <= 0) &
            (segment[1:] > 0)
        )[0]

        duration = len(segment) / fs
        frequency = len(crossings) / duration

        results.append({
            "sample_id": sample_id,
            "time": start / fs,
            "amplitude": max_amplitude,
            "std": signal_std,
            "frequency": frequency
        })

# Create feature dataset
features = pd.DataFrame(results)

# Calculate normal signal reference
normal_id = (
    df[df["anomaly_type"] == "normal"]
    ["sample_id"].iloc[0]
)

normal_std = features[
    features["sample_id"] == normal_id
]["std"].median()

noise_threshold = normal_std * 1.5

# Combined detection
def detect_anomaly(row):

    if row["std"] > noise_threshold:
        return "Noise Anomaly"

    elif row["amplitude"] > 2.0:
        return "Amplitude Anomaly"

    elif row["frequency"] > 150:
        return "Frequency Anomaly"

    else:
        return "Normal"

features["prediction"] = features.apply(
    detect_anomaly, axis=1
)

# Display results
print("\nCOMBINED RF ANOMALY DETECTION")
print("--------------------------------")

print(features.head(15).to_string(index=False))

print("\nPrediction Distribution:")
print(features["prediction"].value_counts())

# Visualize predictions
plt.figure(figsize=(12, 5))

for prediction, group in features.groupby("prediction"):

    plt.scatter(
        group["time"],
        group["amplitude"],
        label=prediction
    )

plt.title("AetherHound - Combined RF Anomaly Detection")
plt.xlabel("Time (seconds)")
plt.ylabel("Maximum Amplitude")
plt.legend()
plt.grid()
plt.show()

# Save detection results
features.to_csv(
    "atherhound_combined_detection_results.csv",
    index=False
)

print("\nCombined Detection Completed Successfully!")
print("Results saved successfully!")
