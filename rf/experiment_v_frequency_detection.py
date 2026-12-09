
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("atherhound_rf_dataset.csv")

# Select frequency anomaly signal
signal_data = df[
    df["anomaly_type"] == "frequency"
]

signal = signal_data["signal"].to_numpy()

# Sampling parameters
fs = 5000
window_size = 500

estimated_frequencies = []
time_values = []

# Analyze signal in windows
for start in range(0, len(signal), window_size):

    segment = signal[start:start + window_size]

    # Detect positive-going zero crossings
    crossings = np.where(
        (segment[:-1] <= 0) &
        (segment[1:] > 0)
    )[0]

    # Estimate frequency
    duration = len(segment) / fs
    estimated_frequency = len(crossings) / duration

    estimated_frequencies.append(estimated_frequency)
    time_values.append(start / fs)

# Display results
print("Estimated Frequencies:")

for t, freq in zip(time_values, estimated_frequencies):
    status = "ANOMALY" if abs(freq - 100) > 50 else "NORMAL"

    print(
        f"Time: {t:.1f}s | "
        f"Frequency: {freq:.1f} Hz | {status}"
    )

# Plot frequency estimates
plt.figure(figsize=(10, 5))

plt.plot(
    time_values,
    estimated_frequencies,
    marker="o",
    label="Estimated Frequency"
)

plt.axhline(
    100,
    linestyle="--",
    label="Normal Frequency"
)

plt.axhline(
    150,
    linestyle=":",
    label="Detection Threshold"
)

plt.title("AetherHound - Frequency Anomaly Detection")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")
plt.grid()
plt.legend()
plt.show()

print("\nFrequency Detection Completed!")
