"""Acoustic feature dataset preparation and scaling module for AetherHound.

Supports Week 3 baseline Autoencoder training requirements:
- Batch feature extraction from normal server-room acoustic recordings and synthetic signals.
- Separation of normal baseline training sets from anomalous evaluation sets.
- Strict train/test isolation to prevent data leakage.
- Deterministic z-score feature scaling fitted exclusively on normal baseline distributions.
- Comprehensive data validation (non-finite checks, schema stability, empty batch detection).

Owner: Member 03 – DSP & Acoustic Engineer
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from acoustic.features import (
    FeatureFrame,
    create_feature_frame,
    extract_acoustic_features,
)
from acoustic.generator import generate_acoustic_anomaly, generate_fan_noise
from acoustic.pipeline import AcousticPipeline, FilterConfig

# Standard ordered acoustic features extracted by Member 03
ACOUSTIC_FEATURE_NAMES: List[str] = [
    "dominant_frequency",
    "rms_energy",
    "spectral_bandwidth",
    "spectral_centroid",
    "spectral_rolloff",
    "zero_crossing_rate",
]


@dataclass
class AcousticFeatureScaler:
    """Deterministic z-score feature scaler fitted strictly on normal training data.

    Prevents data leakage by encapsulating mean and standard deviation parameters
    computed solely from normal baseline acoustic feature matrices.

    Attributes
    ----------
    feature_names : List[str]
        Ordered list of feature column names.
    means : np.ndarray
        Per-feature empirical means on the training split.
    stds : np.ndarray
        Per-feature empirical standard deviations with epsilon protection.
    is_fitted : bool
        Whether scaler has been fitted.
    """

    feature_names: List[str] = field(default_factory=lambda: list(ACOUSTIC_FEATURE_NAMES))
    means: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    stds: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    is_fitted: bool = False

    def fit(self, X: np.ndarray) -> "AcousticFeatureScaler":
        """Fit scaler parameters to a normal baseline feature matrix.

        Parameters
        ----------
        X : np.ndarray
            2D array of shape (n_samples, n_features).

        Returns
        -------
        AcousticFeatureScaler
            Fitted scaler instance.
        """
        if not isinstance(X, np.ndarray):
            raise TypeError(f"X must be a NumPy ndarray, got {type(X).__name__}.")
        if X.ndim != 2:
            raise ValueError(f"X must be a 2D matrix of shape (n_samples, n_features), got {X.ndim}D.")
        if X.shape[0] == 0:
            raise ValueError("Cannot fit scaler on empty feature matrix (0 samples).")
        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Feature count mismatch: expected {len(self.feature_names)} features, got {X.shape[1]}."
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("Feature matrix contains non-finite values (NaN or Inf).")

        self.means = np.mean(X, axis=0, dtype=np.float64)
        raw_stds = np.std(X, axis=0, dtype=np.float64)
        # Protect against division by zero for constant features
        self.stds = np.where(raw_stds < 1e-8, 1.0, raw_stds)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize feature matrix using fitted parameters: (X - mean) / std.

        Parameters
        ----------
        X : np.ndarray
            2D array of shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Standardized feature matrix.
        """
        if not self.is_fitted:
            raise RuntimeError("AcousticFeatureScaler must be fitted before calling transform().")
        if not isinstance(X, np.ndarray):
            raise TypeError(f"X must be a NumPy ndarray, got {type(X).__name__}.")
        if X.ndim != 2:
            raise ValueError(f"X must be a 2D matrix, got {X.ndim}D.")
        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Feature count mismatch: expected {len(self.feature_names)} features, got {X.shape[1]}."
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("Feature matrix contains non-finite values (NaN or Inf).")

        return (X - self.means) / self.stds

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaler and return standardized matrix in a single step."""
        return self.fit(X).transform(X)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize scaler state to a dictionary for offline persistence."""
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize unfitted scaler.")
        return {
            "feature_names": list(self.feature_names),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
            "is_fitted": self.is_fitted,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AcousticFeatureScaler":
        """Deserialize scaler state from a dictionary."""
        scaler = cls(feature_names=list(data["feature_names"]))
        scaler.means = np.array(data["means"], dtype=np.float64)
        scaler.stds = np.array(data["stds"], dtype=np.float64)
        scaler.is_fitted = bool(data["is_fitted"])
        return scaler

    def save(self, file_path: Union[str, Path]) -> None:
        """Save scaler parameters as JSON to disk."""
        path_obj = Path(file_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        with open(path_obj, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "AcousticFeatureScaler":
        """Load scaler parameters from JSON file."""
        path_obj = Path(file_path)
        if not path_obj.is_file():
            raise FileNotFoundError(f"Scaler config file not found: {path_obj}")
        with open(path_obj, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class AcousticDataset:
    """Container holding acoustic feature dataset split and metadata.

    Attributes
    ----------
    X : np.ndarray
        2D feature matrix of shape (n_samples, n_features).
    y : np.ndarray
        1D label array where 0 = normal baseline, 1 = anomaly.
    feature_names : List[str]
        Ordered feature column names.
    source_ids : List[str]
        Source identifier associated with each sample.
    sample_rate : int
        Sample rate at which features were extracted.
    """

    X: np.ndarray
    y: np.ndarray
    feature_names: List[str] = field(default_factory=lambda: list(ACOUSTIC_FEATURE_NAMES))
    source_ids: List[str] = field(default_factory=list)
    sample_rate: int = 44100

    def __post_init__(self) -> None:
        if len(self.X) != len(self.y):
            raise ValueError(f"X samples ({len(self.X)}) must match y labels ({len(self.y)}).")
        if len(self.source_ids) != len(self.X):
            raise ValueError(
                f"source_ids count ({len(self.source_ids)}) must match X samples ({len(self.X)})."
            )

    def __len__(self) -> int:
        return len(self.X)

    @property
    def normal_count(self) -> int:
        return int(np.sum(self.y == 0))

    @property
    def anomaly_count(self) -> int:
        return int(np.sum(self.y == 1))

    def get_normal_subset(self) -> np.ndarray:
        """Return feature matrix containing only normal baseline samples (y == 0)."""
        return self.X[self.y == 0]

    def get_anomaly_subset(self) -> np.ndarray:
        """Return feature matrix containing only anomaly samples (y == 1)."""
        return self.X[self.y == 1]


class AcousticDatasetGenerator:
    """Prepares structured acoustic feature datasets for Week 3 Autoencoder training.

    Supports generating controlled normal baseline acoustic datasets (multi-harmonic
    cooling fans, air turbulence) and anomaly test sets (FSK frequency shift,
    pulsed bursts, continuous frequency modulation).
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        pipeline: Optional[AcousticPipeline] = None,
    ) -> None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
            raise TypeError(f"sample_rate must be an integer, got {type(sample_rate).__name__}.")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate} Hz.")
        self.sample_rate = int(sample_rate)
        self.pipeline = pipeline or AcousticPipeline(sample_rate=self.sample_rate)

    def extract_from_audio_array(
        self,
        audio: np.ndarray,
        sample_rate: Optional[int] = None,
    ) -> np.ndarray:
        """Extract a single 1D feature vector from an audio buffer."""
        sr = self.sample_rate if sample_rate is None else int(sample_rate)
        features = extract_acoustic_features(audio, sample_rate=sr)
        return np.array([features[name] for name in ACOUSTIC_FEATURE_NAMES], dtype=np.float64)

    def extract_from_audio_stream(
        self,
        audio: np.ndarray,
        window_duration: float = 0.5,
        hop_duration: float = 0.25,
        sample_rate: Optional[int] = None,
    ) -> np.ndarray:
        """Slice continuous audio into overlapping windows and extract a feature matrix.

        Parameters
        ----------
        audio : np.ndarray
            Continuous audio signal array.
        window_duration : float
            Window length in seconds for each feature slice (default 0.5 s).
        hop_duration : float
            Hop length in seconds between consecutive windows (default 0.25 s).
        sample_rate : Optional[int]
            Sampling rate in Hz.

        Returns
        -------
        np.ndarray
            2D feature matrix of shape (n_windows, 6).
        """
        sr = self.sample_rate if sample_rate is None else int(sample_rate)
        window_samples = int(round(window_duration * sr))
        hop_samples = int(round(hop_duration * sr))

        if window_samples <= 0:
            raise ValueError(f"window_duration {window_duration}s yields 0 samples.")
        if hop_samples <= 0:
            raise ValueError(f"hop_duration {hop_duration}s yields 0 samples.")
        if len(audio) < window_samples:
            raise ValueError(
                f"Audio length ({len(audio)}) must be at least window size ({window_samples})."
            )

        vectors: List[np.ndarray] = []
        start = 0
        while start + window_samples <= len(audio):
            chunk = audio[start : start + window_samples]
            vec = self.extract_from_audio_array(chunk, sample_rate=sr)
            vectors.append(vec)
            start += hop_samples

        if len(vectors) == 0:
            raise ValueError("No complete windows could be extracted from audio.")

        return np.vstack(vectors)

    def generate_synthetic_dataset(
        self,
        n_normal: int = 100,
        n_anomalies: int = 20,
        window_duration: float = 0.5,
        base_fan_freq: float = 120.0,
        seed: Optional[int] = 42,
    ) -> AcousticDataset:
        """Generate a controlled synthetic dataset for baseline model training and evaluation.

        Parameters
        ----------
        n_normal : int
            Number of normal baseline audio frames to generate.
        n_anomalies : int
            Number of anomaly audio frames to generate.
        window_duration : float
            Length of each audio window in seconds (default 0.5 s).
        base_fan_freq : float
            Fundamental fan frequency in Hz (default 120.0 Hz).
        seed : Optional[int]
            Random seed for reproducibility.

        Returns
        -------
        AcousticDataset
            Dataset container containing X, y, source_ids, and metadata.
        """
        if n_normal <= 0:
            raise ValueError(f"n_normal must be positive, got {n_normal}.")
        if n_anomalies < 0:
            raise ValueError(f"n_anomalies must be non-negative, got {n_anomalies}.")

        rng = np.random.default_rng(seed)
        X_list: List[np.ndarray] = []
        y_list: List[int] = []
        source_ids: List[str] = []

        # 1. Generate normal server-room cooling fan emissions
        for i in range(n_normal):
            # Introduce realistic physical variance: RPM flutter +/- 5%, noise +/- 20%
            freq_jitter = base_fan_freq * (1.0 + rng.uniform(-0.05, 0.05))
            noise_var = max(0.01, float(rng.normal(0.08, 0.02)))
            amp = float(rng.uniform(0.7, 0.9))

            fan_audio = generate_fan_noise(
                base_frequency=freq_jitter,
                duration=window_duration,
                sample_rate=self.sample_rate,
                harmonics=(1.0, 0.5, 0.25, 0.1),
                amplitude=amp,
                noise_level=noise_var,
                seed=int(rng.integers(0, 1_000_000)),
            )

            vec = self.extract_from_audio_array(fan_audio)
            X_list.append(vec)
            y_list.append(0)
            source_ids.append(f"normal_fan_{i:04d}")

        # 2. Generate covert acoustic anomalies (FSK shift, pulsed burst, FM modulation)
        anomaly_types = ["frequency_shift", "pulsed_burst", "frequency_modulation"]
        for j in range(n_anomalies):
            atype = anomaly_types[j % len(anomaly_types)]
            shift = float(rng.uniform(30.0, 60.0))

            anom_audio = generate_acoustic_anomaly(
                base_frequency=base_fan_freq,
                duration=window_duration,
                sample_rate=self.sample_rate,
                anomaly_type=atype,
                shift_hz=shift,
                pulse_duration=0.25,
                pulse_interval=0.5,
                seed=int(rng.integers(0, 1_000_000)),
            )

            vec = self.extract_from_audio_array(anom_audio)
            X_list.append(vec)
            y_list.append(1)
            source_ids.append(f"anomaly_{atype}_{j:04d}")

        X_matrix = np.vstack(X_list)
        y_array = np.array(y_list, dtype=np.int64)

        return AcousticDataset(
            X=X_matrix,
            y=y_array,
            feature_names=list(ACOUSTIC_FEATURE_NAMES),
            source_ids=source_ids,
            sample_rate=self.sample_rate,
        )
