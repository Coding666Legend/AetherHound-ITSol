"""Unit and integration tests for acoustic dataset preparation and feature scaling."""

from pathlib import Path
import tempfile
import unittest
import numpy as np

from acoustic.dataset import (
    ACOUSTIC_FEATURE_NAMES,
    AcousticDataset,
    AcousticDatasetGenerator,
    AcousticFeatureScaler,
)
from acoustic.generator import generate_fan_noise


class TestAcousticDataset(unittest.TestCase):
    """Test suite for AcousticDataset and AcousticFeatureScaler."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_scaler_fit_transform_normal(self):
        """Verify feature scaler fits and standardizes normal baseline data."""
        # 100 samples with 6 features
        rng = np.random.default_rng(42)
        X_dummy = rng.normal(loc=[120.0, 0.5, 200.0, 150.0, 800.0, 0.05], scale=[5.0, 0.05, 20.0, 15.0, 50.0, 0.01], size=(100, 6))

        scaler = AcousticFeatureScaler()
        X_scaled = scaler.fit_transform(X_dummy)

        self.assertTrue(scaler.is_fitted)
        self.assertEqual(X_scaled.shape, X_dummy.shape)
        # Scaled mean should be ~0.0, std ~1.0
        np.testing.assert_allclose(np.mean(X_scaled, axis=0), np.zeros(6), atol=1e-7)
        np.testing.assert_allclose(np.std(X_scaled, axis=0), np.ones(6), atol=1e-7)

    def test_scaler_serialization_round_trip(self):
        """Verify saving and loading scaler preserves exact fitted parameters."""
        X_dummy = np.ones((20, 6), dtype=np.float64) * 2.5
        scaler = AcousticFeatureScaler()
        scaler.fit(X_dummy)

        scaler_file = self.temp_path / "acoustic_scaler.json"
        scaler.save(scaler_file)
        self.assertTrue(scaler_file.exists())

        loaded_scaler = AcousticFeatureScaler.load(scaler_file)
        self.assertTrue(loaded_scaler.is_fitted)
        np.testing.assert_array_equal(scaler.means, loaded_scaler.means)
        np.testing.assert_array_equal(scaler.stds, loaded_scaler.stds)

    def test_scaler_validation_errors(self):
        """Verify scaler validation on invalid inputs and un-fitted transforms."""
        scaler = AcousticFeatureScaler()
        with self.assertRaises(RuntimeError):
            scaler.transform(np.ones((10, 6)))

        # Empty matrix
        with self.assertRaises(ValueError):
            scaler.fit(np.zeros((0, 6)))

        # Wrong feature column count
        with self.assertRaises(ValueError):
            scaler.fit(np.ones((10, 5)))

        # Non-finite values
        with self.assertRaises(ValueError):
            scaler.fit(np.array([[1.0, np.nan, 3.0, 4.0, 5.0, 6.0]]))

    def test_dataset_generator_synthetic(self):
        """Verify synthetic dataset generator creates separated normal and anomaly splits."""
        gen = AcousticDatasetGenerator(sample_rate=44100)
        ds = gen.generate_synthetic_dataset(
            n_normal=15,
            n_anomalies=5,
            window_duration=0.2,
            base_fan_freq=120.0,
            seed=123,
        )

        self.assertIsInstance(ds, AcousticDataset)
        self.assertEqual(len(ds), 20)
        self.assertEqual(ds.normal_count, 15)
        self.assertEqual(ds.anomaly_count, 5)
        self.assertEqual(ds.X.shape, (20, 6))
        self.assertEqual(len(ds.y), 20)
        self.assertEqual(len(ds.source_ids), 20)

        # Check subset filtering
        X_norm = ds.get_normal_subset()
        self.assertEqual(X_norm.shape, (15, 6))
        X_anom = ds.get_anomaly_subset()
        self.assertEqual(X_anom.shape, (5, 6))

    def test_stream_slicing(self):
        """Verify continuous stream slicing and feature window extraction."""
        gen = AcousticDatasetGenerator(sample_rate=44100)
        audio = generate_fan_noise(base_frequency=120.0, duration=1.0, sample_rate=44100)

        matrix = gen.extract_from_audio_stream(
            audio,
            window_duration=0.4,
            hop_duration=0.2,
        )
        self.assertIsInstance(matrix, np.ndarray)
        self.assertEqual(matrix.shape[1], 6)
        self.assertGreater(matrix.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
