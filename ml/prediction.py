
import json
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd
import torch

from ml.autoencoder import Autoencoder
from ml.dataset import FEATURES


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


@lru_cache(maxsize=1)
def load_artifacts():
    with open(
        MODEL_DIR / "config.json",
        "r",
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    scaler = joblib.load(
        MODEL_DIR / "scaler.pkl"
    )

    model = Autoencoder(
        input_dim=len(FEATURES)
    )

    state_dict = torch.load(
        MODEL_DIR / "autoencoder.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    threshold = float(config["threshold"])

    return model, scaler, threshold


def predict_signal(features: dict) -> dict:
    model, scaler, threshold = load_artifacts()

    sample = pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES
    )

    scaled = scaler.transform(sample)

    tensor = torch.tensor(
        scaled,
        dtype=torch.float32
    )

    with torch.inference_mode():
        reconstructed = model(tensor)

        error = torch.mean(
            (tensor - reconstructed) ** 2
        ).item()

    return {
        "anomaly_score": float(error),
        "threshold": threshold,
        "is_anomaly": bool(error > threshold)
    }


def clear_model_cache():
    load_artifacts.cache_clear()


if __name__ == "__main__":
    sample = {
        "signal_power": 0.95,
        "spectral_entropy": 0.25,
        "peak_frequency": 1900,
        "bandwidth": 550,
        "noise_level": 0.45
    }

    print(predict_signal(sample))
