
import numpy as np
import pandas as pd

# Signal parameters
fs = 5000
duration = 1
N = fs * duration
t = np.arange(N) / fs

data = []
samples_per_class = 30

# Generate 30 samples for each class
for name in ["normal", "amplitude", "frequency", "noise"]:

    for sample_id in range(samples_per_class):

        phase = np.random.uniform(0, 2 * np.pi)
        signal = np.sin(2 * np.pi * 100 * t + phase)

        signal += np.random.normal(0, 0.05, N)

        if name == "amplitude":
            signal[2000:2500] *= 5

        elif name == "frequency":
            signal[2000:2500] = np.sin(
                2 * np.pi * 300 * t[2000:2500] + phase
            ) + np.random.normal(0, 0.05, 500)

        elif name == "noise":
            signal[2000:2500] += np.random.normal(0, 1.5, 500)

        for i in range(N):
            data.append({
                "sample_id": f"{name}_{sample_id}",
                "time": t[i],
                "signal": signal[i],
                "label": 0 if name == "normal" else 1,
                "anomaly_type": name
            })

df = pd.DataFrame(data)

df.to_csv("atherhound_rf_dataset.csv", index=False)

print("Dataset created successfully!")
print("Total rows:", len(df))
print("\nDataset distribution:")
print(df.groupby("anomaly_type")["sample_id"].nunique())
