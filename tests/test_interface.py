"""Unit and integration tests for the acoustic integration interface (`acoustic.interface`).

Tests cover:
- SignalFrame validation (modality, timestamp, source_id, sample_rate, samples) and serialization.
- AcousticSource base interface contract.
- BufferedAcousticSource sequential frame reading, exhaustion, reset, looping, and validation.
- process_acoustic() validation, pipeline reuse, and end-to-end integration with
  AcousticMLAdapter and AcousticAlertHandler.

Owner: Member 03 – DSP & Acoustic Engineer
"""

from datetime import datetime, timedelta, timezone
import math
import unittest
import numpy as np

from acoustic import (
    AcousticAlertHandler,
    AcousticMLAdapter,
    AcousticPipeline,
    AcousticSource,
    BufferedAcousticSource,
    DetectionEvent,
    FeatureFrame,
    FilterConfig,
    SignalFrame,
    SpectrogramConfig,
    UIStatusPayload,
    generate_acoustic_anomaly,
    generate_fan_noise,
    generate_sine_wave,
    process_acoustic,
)


class TestSignalFrame(unittest.TestCase):
    """Test suite for SignalFrame data contract and validation."""

    def setUp(self) -> None:
        self.sr = 44100
        self.samples = generate_sine_wave(
            frequency=440.0, duration=0.1, sample_rate=self.sr
        )
        self.now = datetime.now(timezone.utc)

    def test_valid_acoustic_signal_frame_and_to_dict(self) -> None:
        """Valid acoustic SignalFrame preserves fields and serializes cleanly."""
        frame = SignalFrame(
            modality="acoustic",
            timestamp=self.now,
            source_id="  mic_sim_01  ",
            sample_rate=44100,
            samples=self.samples,
        )
        self.assertEqual(frame.modality, "acoustic")
        self.assertEqual(frame.source_id, "mic_sim_01")
        self.assertEqual(frame.sample_rate, 44100.0)
        self.assertEqual(frame.timestamp, self.now)

        payload = frame.to_dict()
        self.assertEqual(payload["modality"], "acoustic")
        self.assertEqual(payload["source_id"], "mic_sim_01")
        self.assertEqual(payload["sample_rate"], 44100.0)
        self.assertEqual(payload["timestamp"], self.now.isoformat())
        self.assertIsInstance(payload["samples"], list)
        self.assertEqual(len(payload["samples"]), len(self.samples))

    def test_naive_timestamp_normalized_to_utc(self) -> None:
        """Naive datetimes are normalized to timezone-aware UTC."""
        naive = datetime(2026, 12, 2, 10, 30, 0)
        frame = SignalFrame(
            modality="acoustic",
            timestamp=naive,
            source_id="sim_01",
            sample_rate=44100.0,
            samples=self.samples,
        )
        self.assertIsNotNone(frame.timestamp.tzinfo)
        self.assertEqual(frame.timestamp.tzinfo, timezone.utc)

    def test_valid_rf_complex_signal_frame(self) -> None:
        """RF SignalFrame accepts complex IQ arrays and serializes real/imag."""
        iq = np.array([1.0 + 0.5j, -0.5 + 1.0j], dtype=np.complex64)
        frame = SignalFrame(
            modality="rf",
            timestamp=self.now,
            source_id="sdr_sim",
            sample_rate=2_000_000.0,
            samples=iq,
        )
        self.assertEqual(frame.modality, "rf")
        payload = frame.to_dict()
        self.assertIn("real", payload["samples"])
        self.assertIn("imag", payload["samples"])

    def test_invalid_modality_rejected(self) -> None:
        """Unsupported modality values raise ValueError."""
        with self.assertRaises(ValueError):
            SignalFrame(
                modality="optical",  # type: ignore[arg-type]
                timestamp=self.now,
                source_id="sim_01",
                sample_rate=44100.0,
                samples=self.samples,
            )

    def test_invalid_timestamp_rejected(self) -> None:
        """Non-datetime timestamps raise TypeError."""
        with self.assertRaises(TypeError):
            SignalFrame(
                modality="acoustic",
                timestamp="2026-12-02T00:00:00Z",  # type: ignore[arg-type]
                source_id="sim_01",
                sample_rate=44100.0,
                samples=self.samples,
            )

    def test_invalid_source_id_rejected(self) -> None:
        """Empty, whitespace-only, or non-string source_id raises ValueError."""
        for bad_sid in ("", "   ", 123):
            with self.assertRaises(ValueError):
                SignalFrame(
                    modality="acoustic",
                    timestamp=self.now,
                    source_id=bad_sid,  # type: ignore[arg-type]
                    sample_rate=44100.0,
                    samples=self.samples,
                )

    def test_invalid_sample_rate_rejected(self) -> None:
        """Invalid types or non-positive/non-finite sample_rate are rejected."""
        for bad_type in ("44100", True):
            with self.assertRaises(TypeError):
                SignalFrame(
                    modality="acoustic",
                    timestamp=self.now,
                    source_id="sim_01",
                    sample_rate=bad_type,  # type: ignore[arg-type]
                    samples=self.samples,
                )

        for bad_val in (0.0, -44100.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                SignalFrame(
                    modality="acoustic",
                    timestamp=self.now,
                    source_id="sim_01",
                    sample_rate=bad_val,
                    samples=self.samples,
                )

    def test_invalid_samples_rejected(self) -> None:
        """Invalid sample arrays raise TypeError or ValueError."""
        with self.assertRaises(TypeError):
            SignalFrame(
                modality="acoustic",
                timestamp=self.now,
                source_id="sim_01",
                sample_rate=44100.0,
                samples=[0.1, 0.2],  # type: ignore[arg-type]
            )

        bad_arrays = [
            np.array([], dtype=np.float64),
            np.ones((2, 2, 2), dtype=np.float64),
            np.array([0.1, np.nan], dtype=np.float64),
            np.array([0.1, np.inf], dtype=np.float64),
            np.array([100, 200], dtype=np.int16),
            np.array([1.0 + 1.0j, 2.0 + 0.0j], dtype=np.complex128),
        ]
        for arr in bad_arrays:
            with self.assertRaises(ValueError):
                SignalFrame(
                    modality="acoustic",
                    timestamp=self.now,
                    source_id="sim_01",
                    sample_rate=44100.0,
                    samples=arr,
                )


class TestAcousticSource(unittest.TestCase):
    """Test suite for AcousticSource and BufferedAcousticSource."""

    def setUp(self) -> None:
        self.sr = 44100
        self.fan_audio = generate_fan_noise(
            base_frequency=120.0,
            duration=0.3,
            sample_rate=self.sr,
            seed=7,
        )  # 13230 samples

    def test_base_acoustic_source_not_implemented(self) -> None:
        """Base AcousticSource.read_frame() raises NotImplementedError."""
        src = AcousticSource()
        with self.assertRaises(NotImplementedError):
            src.read_frame()

    def test_buffered_source_reads_frames_and_raises_eof(self) -> None:
        """BufferedAcousticSource emits sequential SignalFrames until exhausted."""
        frame_size = 4096
        start_ts = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
        src = BufferedAcousticSource(
            samples=self.fan_audio,
            sample_rate=self.sr,
            frame_size=frame_size,
            source_id="fan_buf",
            start_timestamp=start_ts,
        )

        expected_total = len(self.fan_audio) // frame_size  # 3
        self.assertEqual(src.total_frames, expected_total)
        self.assertEqual(src.remaining_frames, expected_total)

        frames = []
        for idx in range(expected_total):
            f = src.read_frame()
            self.assertIsInstance(f, SignalFrame)
            self.assertEqual(f.modality, "acoustic")
            self.assertEqual(f.source_id, "fan_buf")
            self.assertEqual(f.sample_rate, float(self.sr))
            self.assertEqual(len(f.samples), frame_size)
            expected_ts = start_ts + timedelta(seconds=(idx * frame_size) / self.sr)
            self.assertEqual(f.timestamp, expected_ts)
            frames.append(f)

        self.assertEqual(src.remaining_frames, 0)
        with self.assertRaises(EOFError):
            src.read_frame()

        # Verify copy safety: mutating returned frame does not alter source buffer
        frames[0].samples[:] = 0.0
        src.reset()
        self.assertEqual(src.remaining_frames, expected_total)
        re_read = src.read_frame()
        self.assertGreater(float(np.max(np.abs(re_read.samples))), 0.0)

    def test_buffered_source_loop_and_stereo_downmix(self) -> None:
        """BufferedAcousticSource supports loop=True and 2D stereo downmixing."""
        mono = generate_sine_wave(frequency=200.0, duration=0.2, sample_rate=self.sr)
        stereo = np.stack([mono, mono * 0.5], axis=-1)
        frame_size = 4096  # floor(8820 / 4096) == 2 complete frames

        src = BufferedAcousticSource(
            samples=stereo,
            sample_rate=self.sr,
            frame_size=frame_size,
            source_id="stereo_loop",
            loop=True,
        )
        self.assertEqual(src.total_frames, 2)
        f0 = src.read_frame()
        f1 = src.read_frame()
        f2 = src.read_frame()  # wraps back to start
        self.assertEqual(f0.samples.ndim, 1)
        np.testing.assert_allclose(f2.samples, f0.samples, atol=1e-12)
        self.assertFalse(np.allclose(f1.samples, f0.samples))

    def test_buffered_source_validation(self) -> None:
        """BufferedAcousticSource validates constructor arguments strictly."""
        with self.assertRaises(TypeError):
            BufferedAcousticSource(samples=[0.1, 0.2])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BufferedAcousticSource(samples=np.array([1, 2, 3], dtype=np.int16))
        with self.assertRaises(ValueError):
            BufferedAcousticSource(samples=self.fan_audio, sample_rate=0)
        with self.assertRaises(TypeError):
            BufferedAcousticSource(samples=self.fan_audio, sample_rate=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BufferedAcousticSource(samples=self.fan_audio, frame_size=-1024)
        with self.assertRaises(ValueError):
            BufferedAcousticSource(samples=self.fan_audio, source_id="  ")
        with self.assertRaises(ValueError):
            # Buffer shorter than frame_size when loop=True
            BufferedAcousticSource(
                samples=self.fan_audio[:1000],
                frame_size=4096,
                loop=True,
            )


class TestProcessAcoustic(unittest.TestCase):
    """Test suite for process_acoustic() contract and pipeline integration."""

    def setUp(self) -> None:
        self.sr = 44100
        self.ts = datetime(2026, 12, 2, 14, 0, 0, tzinfo=timezone.utc)
        self.fan_audio = generate_fan_noise(
            base_frequency=150.0, duration=0.2, sample_rate=self.sr, seed=11
        )  # 8820 samples
        self.frame = SignalFrame(
            modality="acoustic",
            timestamp=self.ts,
            source_id="sensor_rack_a",
            sample_rate=float(self.sr),
            samples=self.fan_audio,
        )

    def test_process_acoustic_returns_feature_frame_matching_pipeline(self) -> None:
        """process_acoustic() produces FeatureFrame matching AcousticPipeline.process()."""
        ff = process_acoustic(self.frame)
        self.assertIsInstance(ff, FeatureFrame)
        self.assertEqual(ff.modality, "acoustic")
        self.assertEqual(ff.source_id, "sensor_rack_a")
        self.assertEqual(ff.timestamp, self.ts)
        self.assertEqual(len(ff.features), len(ff.feature_names))
        self.assertTrue(np.all(np.isfinite(ff.features)))

        # Must match direct AcousticPipeline.process() output exactly
        direct = AcousticPipeline(sample_rate=self.sr).process(
            audio=self.fan_audio,
            sample_rate=self.sr,
            source_id="sensor_rack_a",
            timestamp=self.ts,
        )
        np.testing.assert_allclose(ff.features, direct.feature_frame.features, rtol=1e-12)
        self.assertEqual(ff.feature_names, direct.feature_frame.feature_names)

    def test_process_acoustic_with_custom_pipeline_and_stereo_frame(self) -> None:
        """process_acoustic() respects custom FilterConfig, SpectrogramConfig, and 2D frames."""
        stereo = np.stack([self.fan_audio, self.fan_audio], axis=-1)
        stereo_frame = SignalFrame(
            modality="acoustic",
            timestamp=self.ts,
            source_id="stereo_mic",
            sample_rate=self.sr,
            samples=stereo,
        )
        pipeline = AcousticPipeline(
            sample_rate=self.sr,
            filter_config=FilterConfig(
                filter_type="bandpass",
                low_cutoff=80.0,
                high_cutoff=1200.0,
                enabled=True,
            ),
            spectrogram_config=SpectrogramConfig(nperseg=512),
        )
        ff = process_acoustic(stereo_frame, pipeline=pipeline, base_frequency=150.0)
        self.assertEqual(ff.modality, "acoustic")
        self.assertEqual(ff.source_id, "stereo_mic")
        fmap = ff.get_feature_map()
        self.assertAlmostEqual(fmap["dominant_frequency"], 150.0, delta=15.0)

    def test_process_acoustic_rejects_wrong_modality_and_invalid_inputs(self) -> None:
        """process_acoustic() rejects non-SignalFrame, RF frames, and invalid configs."""
        with self.assertRaises(TypeError):
            process_acoustic("not_a_frame")  # type: ignore[arg-type]

        rf_frame = SignalFrame(
            modality="rf",
            timestamp=self.ts,
            source_id="rf_sdr",
            sample_rate=2_000_000.0,
            samples=np.array([1.0 + 0.0j, 0.5 - 0.5j], dtype=np.complex64),
        )
        with self.assertRaises(ValueError):
            process_acoustic(rf_frame)

        fractional_sr_frame = SignalFrame(
            modality="acoustic",
            timestamp=self.ts,
            source_id="frac_sr",
            sample_rate=44100.5,
            samples=self.fan_audio,
        )
        with self.assertRaises(ValueError):
            process_acoustic(fractional_sr_frame)

        short_frame = SignalFrame(
            modality="acoustic",
            timestamp=self.ts,
            source_id="too_short",
            sample_rate=44100.0,
            samples=self.fan_audio[:512],  # < default nperseg=1024
        )
        with self.assertRaises(ValueError):
            process_acoustic(short_frame)

        with self.assertRaises(TypeError):
            process_acoustic(self.frame, pipeline="bad_pipeline")  # type: ignore[arg-type]

    def test_end_to_end_source_to_alert_integration(self) -> None:
        """BufferedAcousticSource -> process_acoustic -> AcousticMLAdapter -> AcousticAlertHandler."""
        anom = generate_acoustic_anomaly(
            base_frequency=120.0,
            duration=0.25,
            sample_rate=self.sr,
            anomaly_type="pulsed_burst",
            shift_hz=60.0,
            amplitude=0.9,
            seed=99,
        )
        source = BufferedAcousticSource(
            samples=anom,
            sample_rate=self.sr,
            frame_size=4096,
            source_id="e2e_sensor",
        )
        pipeline = AcousticPipeline(sample_rate=self.sr)
        adapter = AcousticMLAdapter(
            detector_fn=lambda feat: {
                "anomaly_score": 0.9 if feat["signal_power"] > 0.05 else 0.01,
                "threshold": 0.15,
                "is_anomaly": feat["signal_power"] > 0.05,
            }
        )
        alert_handler = AcousticAlertHandler()

        sig_frame = source.read_frame()
        feat_frame = process_acoustic(sig_frame, pipeline=pipeline)
        event = adapter.evaluate_feature_frame(feat_frame)
        ui_status = alert_handler.process_event(event)

        self.assertIsInstance(event, DetectionEvent)
        self.assertEqual(event.modality, "acoustic")
        self.assertEqual(event.source_id, "e2e_sensor")
        self.assertEqual(event.timestamp, sig_frame.timestamp)
        self.assertTrue(math.isfinite(event.anomaly_score))
        self.assertIsInstance(ui_status, UIStatusPayload)


if __name__ == "__main__":
    unittest.main()
