"""Acoustic-to-ML adapter and DetectionEvent module for AetherHound.

Bridges Member 03's acoustic feature frames with the project architecture
and Member 04's anomaly detection interface.

Responsibilities:
- Standardized `DetectionEvent` dataclass as defined in `docs/module_interfaces.md`.
- Adapter translating Member 03's acoustic descriptors into Member 04's exact expected
  schema: ['signal_power', 'spectral_entropy', 'peak_frequency', 'bandwidth', 'noise_level'].
- Seamless evaluation against Member 04's `detect_anomaly` when available, with
  deterministic fallback threshold scoring for offline/independent acoustic testing.

Owner: Member 03 – DSP & Acoustic Engineer
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from numbers import Real
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from acoustic.features import FeatureFrame

# Member 04 ML expected feature keys
ML_EXPECTED_FEATURES: List[str] = [
    "bandwidth",
    "noise_level",
    "peak_frequency",
    "signal_power",
    "spectral_entropy",
]


@dataclass
class DetectionEvent:
    """Standardized anomaly detection event conforming to `docs/module_interfaces.md`.

    Attributes
    ----------
    timestamp : datetime
        Time associated with the detection (timezone-aware UTC).
    modality : str
        Modality identifier ('acoustic' or 'rf').
    source_id : str
        Originating audio stream or sensor identifier.
    anomaly_score : float
        Reconstruction error or anomaly score from the detector.
    is_anomaly : bool
        Decision flag based on model threshold.
    frequency : Optional[float]
        Relevant carrier/dominant frequency in Hz if available.
    """

    timestamp: datetime
    modality: str = "acoustic"
    source_id: str = "acoustic_default"
    anomaly_score: float = 0.0
    is_anomaly: bool = False
    frequency: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError(
                f"timestamp must be a datetime object, got {type(self.timestamp).__name__}."
            )
        if self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)
        else:
            self.timestamp = self.timestamp.astimezone(timezone.utc)
        if self.modality not in ("acoustic", "rf"):
            raise ValueError(f"modality must be 'acoustic' or 'rf', got '{self.modality}'.")
        if not isinstance(self.source_id, str) or len(self.source_id.strip()) == 0:
            raise ValueError("source_id must be a non-empty string.")
        self.source_id = self.source_id.strip()
        if (
            isinstance(self.anomaly_score, bool)
            or not isinstance(self.anomaly_score, (int, float))
            or not math.isfinite(self.anomaly_score)
        ):
            raise ValueError(f"anomaly_score must be a finite number, got {self.anomaly_score}.")
        if not isinstance(self.is_anomaly, bool):
            raise TypeError(f"is_anomaly must be a bool, got {type(self.is_anomaly).__name__}.")
        if self.frequency is not None:
            if (
                isinstance(self.frequency, bool)
                or not isinstance(self.frequency, (int, float))
                or not math.isfinite(self.frequency)
            ):
                raise ValueError(f"frequency must be numeric and finite, got {self.frequency}.")

    def to_dict(self) -> Dict[str, Any]:
        """Convert DetectionEvent to a dictionary for JSON serialization and CLI transport."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "modality": self.modality,
            "source_id": self.source_id,
            "anomaly_score": float(self.anomaly_score),
            "is_anomaly": self.is_anomaly,
            "frequency": float(self.frequency) if self.frequency is not None else None,
        }


def compute_spectral_entropy(magnitudes: np.ndarray) -> float:
    """Compute normalized Shannon spectral entropy: H = -sum(p * log2(p)) / log2(K).

    Parameters
    ----------
    magnitudes : np.ndarray
        1D array of spectral magnitudes.

    Returns
    -------
    float
        Normalized spectral entropy in range [0.0, 1.0].
        Pure tones yield ~0.0 (concentrated energy); white noise yields ~1.0 (flat energy).
    """
    if not isinstance(magnitudes, np.ndarray) or magnitudes.ndim != 1:
        raise ValueError("magnitudes must be a 1D NumPy array.")
    if len(magnitudes) == 0:
        return 0.0
    if not np.all(np.isfinite(magnitudes)):
        raise ValueError("magnitudes contains non-finite values.")

    # Convert magnitudes to power/probability distribution
    power = magnitudes**2
    sum_power = np.sum(power)
    if sum_power == 0.0:
        return 0.0

    p = power / sum_power
    # Filter out zero probabilities to avoid log2(0)
    nonzero_p = p[p > 1e-12]
    if len(nonzero_p) <= 1:
        return 0.0

    raw_entropy = -np.sum(nonzero_p * np.log2(nonzero_p))
    # Normalize by maximum theoretical entropy log2(K)
    max_entropy = np.log2(len(magnitudes))
    if max_entropy <= 0.0:
        return 0.0

    norm_entropy = float(raw_entropy / max_entropy)
    return float(np.clip(norm_entropy, 0.0, 1.0))


class AcousticMLAdapter:
    """Adapts Member 03's acoustic signal features to Member 04's ML interface.

    Allows the acoustic processing pipeline to seamlessly feed feature vectors
    into Member 04's `detect_anomaly` function or a threshold evaluator, emitting
    standardized `DetectionEvent` objects for Member 01's UI.

    Parameters
    ----------
    detector_fn : Optional[Callable[[Dict[str, float]], Dict[str, Any]]]
        Anomaly detector callback (e.g., `ml.interface.detect_anomaly`).
        If None, a standalone reconstruction threshold evaluator is used.
    anomaly_threshold : float
        Reconstruction error cutoff threshold (default 0.15).
    """

    def __init__(
        self,
        detector_fn: Optional[Callable[[Dict[str, float]], Dict[str, Any]]] = None,
        anomaly_threshold: float = 0.15,
    ) -> None:
        self.detector_fn = detector_fn
        if not isinstance(anomaly_threshold, (int, float)) or not math.isfinite(anomaly_threshold):
            raise ValueError(f"anomaly_threshold must be finite, got {anomaly_threshold}.")
        if anomaly_threshold <= 0.0:
            raise ValueError(f"anomaly_threshold must be positive, got {anomaly_threshold}.")
        self.anomaly_threshold = float(anomaly_threshold)

    def adapt_features(
        self,
        acoustic_features: Dict[str, float],
        spectral_magnitudes: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Convert Member 03's feature dictionary into Member 04's ML schema.

        Mapping Logic:
        - `signal_power` = rms_energy^2 (mean power)
        - `peak_frequency` = dominant_frequency in Hz
        - `bandwidth` = spectral_bandwidth in Hz
        - `noise_level` = zero_crossing_rate (normalized noise proxy)
        - `spectral_entropy` = computed spectral entropy in [0.0, 1.0]

        Parameters
        ----------
        acoustic_features : Dict[str, float]
            Dictionary containing Member 03 features.
        spectral_magnitudes : Optional[np.ndarray]
            FFT magnitudes to compute exact spectral entropy.

        Returns
        -------
        Dict[str, float]
            Dictionary strictly adhering to Member 04's FEATURES list.
        """
        if not isinstance(acoustic_features, dict):
            raise TypeError(
                f"acoustic_features must be a dict, got {type(acoustic_features).__name__}."
            )

        def _get_numeric(key: str, default: float = 0.0) -> float:
            val = acoustic_features.get(key, default)
            if isinstance(val, bool) or not isinstance(val, Real):
                raise TypeError(
                    f"Acoustic feature '{key}' must be numeric, got {type(val).__name__}."
                )
            return float(val)

        rms = _get_numeric("rms_energy", 0.0)
        power = float(rms**2)

        peak_f = _get_numeric("dominant_frequency", 0.0)
        bw = _get_numeric("spectral_bandwidth", 0.0)
        noise = _get_numeric("zero_crossing_rate", 0.0)

        if spectral_magnitudes is not None:
            entropy = compute_spectral_entropy(spectral_magnitudes)
        else:
            # Heuristic proxy if magnitude spectrum is omitted
            entropy = min(1.0, float(bw / max(1.0, peak_f + bw)))

        adapted = {
            "bandwidth": bw,
            "noise_level": noise,
            "peak_frequency": peak_f,
            "signal_power": power,
            "spectral_entropy": entropy,
        }
        for key, val in adapted.items():
            if not math.isfinite(val):
                raise ValueError(f"Adapted ML feature '{key}' must be finite, got {val}.")
        return adapted

    def evaluate_features(
        self,
        features: Dict[str, float],
        source_id: str = "acoustic_stream",
        timestamp: Optional[datetime] = None,
        spectral_magnitudes: Optional[np.ndarray] = None,
    ) -> DetectionEvent:
        """Evaluate acoustic features and emit a standardized DetectionEvent.

        Parameters
        ----------
        features : Dict[str, float]
            Acoustic features dictionary.
        source_id : str
            Source identifier.
        timestamp : Optional[datetime]
            Detection timestamp (defaults to current UTC time).
        spectral_magnitudes : Optional[np.ndarray]
            Optional FFT magnitudes for entropy calculation.

        Returns
        -------
        DetectionEvent
            Normalized anomaly detection event.
        """
        ts = timestamp if timestamp is not None else datetime.now(timezone.utc)
        if not isinstance(ts, datetime):
            raise TypeError(f"timestamp must be a datetime object, got {type(ts).__name__}.")
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)

        ml_dict = self.adapt_features(features, spectral_magnitudes=spectral_magnitudes)
        dominant_f = ml_dict["peak_frequency"]

        if self.detector_fn is not None:
            # Delegate to Member 04's trained model
            ml_res = self.detector_fn(ml_dict)
            if not isinstance(ml_res, dict):
                raise TypeError(
                    f"detector_fn must return a dict, got {type(ml_res).__name__}."
                )
            if "anomaly_score" not in ml_res or "is_anomaly" not in ml_res:
                raise KeyError(
                    "detector_fn result must contain 'anomaly_score' and 'is_anomaly'."
                )
            raw_score = ml_res["anomaly_score"]
            if isinstance(raw_score, bool) or not isinstance(raw_score, Real):
                raise TypeError(
                    f"detector_fn 'anomaly_score' must be numeric, got {type(raw_score).__name__}."
                )
            raw_anom = ml_res["is_anomaly"]
            if not isinstance(raw_anom, bool):
                raise TypeError(
                    f"detector_fn 'is_anomaly' must be a bool, got {type(raw_anom).__name__}."
                )
            score = float(raw_score)
            is_anom = raw_anom
        else:
            # Standalone rule-based scoring proxy when ML model is not loaded:
            # High power + high entropy deviation from 0.7 normal baseline
            score = float(abs(ml_dict["spectral_entropy"] - 0.70) * ml_dict["signal_power"])
            is_anom = bool(score > self.anomaly_threshold)

        return DetectionEvent(
            timestamp=ts,
            modality="acoustic",
            source_id=source_id,
            anomaly_score=score,
            is_anomaly=is_anom,
            frequency=dominant_f if dominant_f > 0 else None,
        )

    def evaluate_feature_frame(
        self,
        frame: FeatureFrame,
        spectral_magnitudes: Optional[np.ndarray] = None,
    ) -> DetectionEvent:
        """Evaluate a validated acoustic `FeatureFrame` instance directly."""
        if not isinstance(frame, FeatureFrame):
            raise TypeError(
                f"frame must be a FeatureFrame instance, got {type(frame).__name__}."
            )
        if frame.modality != "acoustic":
            raise ValueError(
                f"AcousticMLAdapter requires modality='acoustic', got '{frame.modality}'."
            )
        if not isinstance(frame.features, np.ndarray) or frame.features.ndim != 1:
            raise ValueError("FeatureFrame.features must be a 1D NumPy ndarray.")
        if frame.features.size == 0:
            raise ValueError("FeatureFrame.features must not be empty.")
        if len(frame.features) != len(frame.feature_names):
            raise ValueError(
                f"FeatureFrame length mismatch: {len(frame.features)} values vs "
                f"{len(frame.feature_names)} feature names."
            )
        if not np.all(np.isfinite(frame.features)):
            raise ValueError("FeatureFrame.features contains non-finite values (NaN or Inf).")

        fmap = frame.get_feature_map()
        required_keys = {
            "dominant_frequency",
            "rms_energy",
            "spectral_bandwidth",
            "zero_crossing_rate",
        }
        missing = sorted(required_keys - set(fmap.keys()))
        if missing:
            raise ValueError(
                f"FeatureFrame is missing required acoustic features: {missing}."
            )

        return self.evaluate_features(
            features=fmap,
            source_id=frame.source_id,
            timestamp=frame.timestamp,
            spectral_magnitudes=spectral_magnitudes,
        )

    def predict(
        self,
        frame: FeatureFrame,
        spectral_magnitudes: Optional[np.ndarray] = None,
    ) -> DetectionEvent:
        """Predict anomaly status for a `FeatureFrame` per `docs/module_interfaces.md`."""
        return self.evaluate_feature_frame(
            frame,
            spectral_magnitudes=spectral_magnitudes,
        )
