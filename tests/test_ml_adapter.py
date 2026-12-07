"""Unit and integration tests for AcousticMLAdapter and DetectionEvent."""

from datetime import datetime, timedelta, timezone
import unittest
import numpy as np

from acoustic.features import FeatureFrame
from acoustic.generator import generate_sine_wave
from acoustic.ml_adapter import (
    ML_EXPECTED_FEATURES,
    AcousticMLAdapter,
    DetectionEvent,
    compute_spectral_entropy,
)


class TestAcousticMLAdapter(unittest.TestCase):
    """Test suite for AcousticMLAdapter and DetectionEvent."""

    def test_spectral_entropy_pure_tone_vs_noise(self):
        """Verify spectral entropy is near 0 for single tone and high for white noise."""
        # Pure tone: energy at 1 bin
        mags_tone = np.zeros(256, dtype=np.float64)
        mags_tone[10] = 5.0
        entropy_tone = compute_spectral_entropy(mags_tone)
        self.assertAlmostEqual(entropy_tone, 0.0, delta=1e-3)

        # Flat noise: equal energy across all bins
        mags_flat = np.ones(256, dtype=np.float64)
        entropy_flat = compute_spectral_entropy(mags_flat)
        self.assertAlmostEqual(entropy_flat, 1.0, delta=1e-3)

    def test_detection_event_contract(self):
        """Verify DetectionEvent dataclass validation and serialization."""
        now = datetime.now(timezone.utc)
        evt = DetectionEvent(
            timestamp=now,
            modality="acoustic",
            source_id="fan_sensor_01",
            anomaly_score=0.45,
            is_anomaly=True,
            frequency=125.0,
        )

        d = evt.to_dict()
        self.assertEqual(d["modality"], "acoustic")
        self.assertEqual(d["source_id"], "fan_sensor_01")
        self.assertEqual(d["anomaly_score"], 0.45)
        self.assertTrue(d["is_anomaly"])
        self.assertEqual(d["frequency"], 125.0)

        # Invalid modality
        with self.assertRaises(ValueError):
            DetectionEvent(timestamp=now, modality="optical")

        # Non-finite score
        with self.assertRaises(ValueError):
            DetectionEvent(timestamp=now, anomaly_score=float("nan"))

    def test_adapt_features_schema_compliance(self):
        """Verify adapt_features strictly matches Member 04's expected keys."""
        adapter = AcousticMLAdapter()
        m3_features = {
            "dominant_frequency": 440.0,
            "rms_energy": 0.5,
            "spectral_bandwidth": 30.0,
            "spectral_centroid": 450.0,
            "spectral_rolloff": 500.0,
            "zero_crossing_rate": 0.02,
        }

        m4_dict = adapter.adapt_features(m3_features)
        # Must match sorted ML_EXPECTED_FEATURES exactly
        self.assertEqual(sorted(m4_dict.keys()), sorted(ML_EXPECTED_FEATURES))
        self.assertEqual(m4_dict["peak_frequency"], 440.0)
        self.assertAlmostEqual(m4_dict["signal_power"], 0.25, places=5)
        self.assertEqual(m4_dict["bandwidth"], 30.0)
        self.assertEqual(m4_dict["noise_level"], 0.02)
        self.assertTrue(0.0 <= m4_dict["spectral_entropy"] <= 1.0)

    def test_evaluate_features_standalone_and_callback(self):
        """Verify evaluation both with custom ML detector function and standalone rule."""
        # 1. Custom mock detector callback mimicking Member 04
        def mock_ml_detector(sample_dict):
            # Flags anomaly if signal_power > 0.6
            is_anom = sample_dict["signal_power"] > 0.6
            return {
                "anomaly_score": 0.85 if is_anom else 0.05,
                "threshold": 0.20,
                "is_anomaly": is_anom,
            }

        adapter = AcousticMLAdapter(detector_fn=mock_ml_detector)

        # Normal sample
        evt_normal = adapter.evaluate_features(
            {"dominant_frequency": 200.0, "rms_energy": 0.4, "spectral_bandwidth": 10.0, "zero_crossing_rate": 0.01},
            source_id="normal_test",
        )
        self.assertFalse(evt_normal.is_anomaly)
        self.assertEqual(evt_normal.anomaly_score, 0.05)

        # Anomaly sample (high rms -> high power)
        evt_anom = adapter.evaluate_features(
            {"dominant_frequency": 200.0, "rms_energy": 0.9, "spectral_bandwidth": 10.0, "zero_crossing_rate": 0.01},
            source_id="anom_test",
        )
        self.assertTrue(evt_anom.is_anomaly)
        self.assertEqual(evt_anom.anomaly_score, 0.85)

    def test_evaluate_feature_frame(self):
        """Verify evaluate_feature_frame handles FeatureFrame instances."""
        adapter = AcousticMLAdapter(anomaly_threshold=0.1)
        frame = FeatureFrame(
            modality="acoustic",
            source_id="frame_test",
            features=np.array([440.0, 0.8, 50.0, 450.0, 500.0, 0.05], dtype=np.float64),
            feature_names=[
                "dominant_frequency",
                "rms_energy",
                "spectral_bandwidth",
                "spectral_centroid",
                "spectral_rolloff",
                "zero_crossing_rate",
            ],
        )
        evt = adapter.evaluate_feature_frame(frame)
        self.assertIsInstance(evt, DetectionEvent)
        self.assertEqual(evt.source_id, "frame_test")
        self.assertEqual(evt.frequency, 440.0)

    def test_evaluate_feature_frame_rejects_wrong_modality_and_invalid_schema(self):
        """evaluate_feature_frame enforces acoustic modality and valid schema/values."""
        adapter = AcousticMLAdapter()

        with self.assertRaises(TypeError):
            adapter.evaluate_feature_frame("not_a_feature_frame")  # type: ignore[arg-type]

        rf_frame = FeatureFrame(
            modality="rf",
            source_id="rf_src",
            features=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            feature_names=[
                "dominant_frequency",
                "rms_energy",
                "spectral_bandwidth",
                "zero_crossing_rate",
            ],
        )
        with self.assertRaises(ValueError):
            adapter.evaluate_feature_frame(rf_frame)

        mismatched_frame = FeatureFrame(
            modality="acoustic",
            source_id="mismatch",
            features=np.array([100.0, 0.5], dtype=np.float64),
            feature_names=["dominant_frequency"],
        )
        with self.assertRaises(ValueError):
            adapter.evaluate_feature_frame(mismatched_frame)

        nan_frame = FeatureFrame(
            modality="acoustic",
            source_id="nan_src",
            features=np.array([440.0, float("nan"), 50.0, 0.05], dtype=np.float64),
            feature_names=[
                "dominant_frequency",
                "rms_energy",
                "spectral_bandwidth",
                "zero_crossing_rate",
            ],
        )
        with self.assertRaises(ValueError):
            adapter.evaluate_feature_frame(nan_frame)

        incomplete_frame = FeatureFrame(
            modality="acoustic",
            source_id="incomplete",
            features=np.array([440.0, 0.5], dtype=np.float64),
            feature_names=["dominant_frequency", "rms_energy"],
        )
        with self.assertRaises(ValueError):
            adapter.evaluate_feature_frame(incomplete_frame)

    def test_detection_event_timestamp_utc_normalization_and_adapt_guards(self):
        """DetectionEvent normalizes timestamps to UTC; adapt_features guards bad inputs."""
        ist = timezone(timedelta(hours=5, minutes=30))
        evt = DetectionEvent(
            timestamp=datetime(2026, 12, 3, 18, 30, 0, tzinfo=ist),
            modality="acoustic",
            source_id="  tz_test  ",
            anomaly_score=0.2,
            is_anomaly=True,
        )
        self.assertEqual(evt.timestamp.tzinfo, timezone.utc)
        self.assertEqual(evt.timestamp, datetime(2026, 12, 3, 13, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(evt.source_id, "tz_test")

        with self.assertRaises(TypeError):
            DetectionEvent(timestamp="2026-12-03")  # type: ignore[arg-type]

        adapter = AcousticMLAdapter()
        with self.assertRaises(TypeError):
            adapter.adapt_features(["bad"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            adapter.adapt_features({"rms_energy": float("nan"), "dominant_frequency": 100.0})

    def test_predict_matches_evaluate_feature_frame(self):
        """AcousticMLAdapter.predict() matches evaluate_feature_frame() contract."""
        adapter = AcousticMLAdapter(anomaly_threshold=0.1)
        frame = FeatureFrame(
            modality="acoustic",
            timestamp=datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc),
            source_id="predict_test",
            features=np.array([440.0, 0.8, 50.0, 450.0, 500.0, 0.05], dtype=np.float64),
            feature_names=[
                "dominant_frequency",
                "rms_energy",
                "spectral_bandwidth",
                "spectral_centroid",
                "spectral_rolloff",
                "zero_crossing_rate",
            ],
        )
        evt_eval = adapter.evaluate_feature_frame(frame)
        evt_pred = adapter.predict(frame)
        self.assertEqual(evt_pred.to_dict(), evt_eval.to_dict())

        with self.assertRaises(ValueError):
            adapter.predict(
                FeatureFrame(
                    modality="rf",
                    source_id="rf_bad",
                    features=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
                    feature_names=[
                        "dominant_frequency",
                        "rms_energy",
                        "spectral_bandwidth",
                        "zero_crossing_rate",
                    ],
                )
            )

    def test_adapt_features_rejects_bool_and_malformed_detector_callback(self):
        """adapt_features rejects bool values; evaluate_features validates detector_fn output."""
        adapter = AcousticMLAdapter()
        with self.assertRaises(TypeError):
            adapter.adapt_features({"rms_energy": True, "dominant_frequency": 100.0})  # type: ignore[dict-item]

        bad_type_adapter = AcousticMLAdapter(detector_fn=lambda _: "bad")  # type: ignore[arg-type, return-value]
        with self.assertRaises(TypeError):
            bad_type_adapter.evaluate_features({"rms_energy": 0.5, "dominant_frequency": 100.0})

        missing_key_adapter = AcousticMLAdapter(detector_fn=lambda _: {"anomaly_score": 0.1})
        with self.assertRaises(KeyError):
            missing_key_adapter.evaluate_features({"rms_energy": 0.5, "dominant_frequency": 100.0})

        bad_bool_adapter = AcousticMLAdapter(
            detector_fn=lambda _: {"anomaly_score": 0.1, "is_anomaly": "yes"}
        )
        with self.assertRaises(TypeError):
            bad_bool_adapter.evaluate_features({"rms_energy": 0.5, "dominant_frequency": 100.0})

        bad_score_adapter = AcousticMLAdapter(
            detector_fn=lambda _: {"anomaly_score": True, "is_anomaly": False}
        )
        with self.assertRaises(TypeError):
            bad_score_adapter.evaluate_features({"rms_energy": 0.5, "dominant_frequency": 100.0})


if __name__ == "__main__":
    unittest.main()
