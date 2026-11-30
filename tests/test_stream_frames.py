"""Unit tests for AcousticPipeline.stream_frames() — sliding-window frame iterator.

Covers:
- Correct number of frames for non-overlapping and overlapping configurations.
- Each yielded result is a valid ProcessingResult with expected source_id tag.
- Trailing partial frame (< frame_size) is silently skipped.
- Harmonic analysis is propagated per frame when base_frequency is provided.
- Filter configuration is applied per frame when configured on the pipeline.
- Empty / too-short buffers yield zero frames without raising.
- Full parameter validation: frame_size, hop_size, source_id, sample_rate, audio type.

Owner: Member 03 – DSP & Acoustic Engineer
"""

import math
import unittest
import numpy as np

from acoustic.generator import generate_fan_noise, generate_sine_wave
from acoustic.pipeline import (
    AcousticPipeline,
    FilterConfig,
    ProcessingResult,
    SpectrogramConfig,
)


class TestStreamFrames(unittest.TestCase):
    """Test suite for AcousticPipeline.stream_frames()."""

    # ------------------------------------------------------------------
    # Shared fixtures
    # ------------------------------------------------------------------

    def setUp(self):
        self.sr = 44100
        # 3-second fan noise — large enough to carve out many frames
        self.audio_3s = generate_fan_noise(
            base_frequency=120.0,
            duration=3.0,
            sample_rate=self.sr,
            seed=42,
        )
        self.pipeline = AcousticPipeline(sample_rate=self.sr)

    # ------------------------------------------------------------------
    # Frame-count correctness
    # ------------------------------------------------------------------

    def test_non_overlapping_frame_count(self):
        """Non-overlapping frames (hop == frame_size) produce floor(N / frame_size) results."""
        frame_size = 4096
        hop_size = 4096
        total = len(self.audio_3s)
        expected_count = total // frame_size

        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=frame_size,
                hop_size=hop_size,
                source_id="fantest",
            )
        )
        self.assertEqual(len(results), expected_count)

    def test_overlapping_frame_count(self):
        """50 % overlap (hop = frame_size // 2) produces the expected frame count."""
        frame_size = 4096
        hop_size = 2048
        total = len(self.audio_3s)
        # floor((total - frame_size) / hop_size) + 1
        expected_count = (total - frame_size) // hop_size + 1

        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=frame_size,
                hop_size=hop_size,
                source_id="fan_overlap",
            )
        )
        self.assertEqual(len(results), expected_count)

    def test_hop_size_one_produces_maximum_frames(self):
        """hop_size=1 produces (total - frame_size + 1) frames — maximum possible."""
        # Use a small synthetic buffer to keep runtime short
        audio_short = generate_sine_wave(
            frequency=440.0, duration=0.05, sample_rate=self.sr
        )
        frame_size = 1024
        hop_size = 1
        total = len(audio_short)
        expected_count = max(0, total - frame_size + 1)

        results = list(
            self.pipeline.stream_frames(
                audio_short,
                frame_size=frame_size,
                hop_size=hop_size,
                source_id="dense",
            )
        )
        self.assertEqual(len(results), expected_count)

    # ------------------------------------------------------------------
    # Result structure and source_id tagging
    # ------------------------------------------------------------------

    def test_results_are_processing_results(self):
        """Every yielded item is a ProcessingResult instance."""
        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=4096,
                hop_size=4096,
                source_id="typecheck",
            )
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertIsInstance(r, ProcessingResult)

    def test_source_id_tagging(self):
        """Each frame result has source_id formatted as '<base>_frame<N>'."""
        base_id = "sensor_alpha"
        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=4096,
                hop_size=4096,
                source_id=base_id,
            )
        )
        for idx, r in enumerate(results):
            expected_sid = f"{base_id}_frame{idx}"
            self.assertEqual(r.source_id, expected_sid)

    def test_frame_signal_length(self):
        """processed_signal in each result has exactly frame_size samples."""
        frame_size = 2048
        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=frame_size,
                hop_size=frame_size,
                source_id="lencheck",
            )
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertEqual(len(r.processed_signal), frame_size)

    def test_feature_frame_contract(self):
        """Every frame's feature_frame carries modality='acoustic'."""
        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=4096,
                hop_size=4096,
                source_id="ffcheck",
            )
        )
        for r in results:
            self.assertEqual(r.feature_frame.modality, "acoustic")

    def test_features_are_finite(self):
        """All scalar acoustic features in each frame are finite numbers."""
        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=4096,
                hop_size=4096,
                source_id="finite",
            )
        )
        self.assertGreater(len(results), 0)
        for r in results:
            for key, val in r.features.items():
                self.assertTrue(
                    math.isfinite(val),
                    f"Feature '{key}' is not finite in frame {r.source_id}: {val}",
                )

    # ------------------------------------------------------------------
    # Partial trailing frame handling
    # ------------------------------------------------------------------

    def test_partial_trailing_frame_is_skipped(self):
        """A trailing partial frame (< frame_size) is silently dropped."""
        # Craft an audio buffer that is not an exact multiple of frame_size
        frame_size = 4096
        hop_size = 4096
        # 2 full frames + 500 extra samples — the tail must be discarded
        n_samples = frame_size * 2 + 500
        audio = generate_sine_wave(
            frequency=440.0,
            duration=n_samples / self.sr,
            sample_rate=self.sr,
        )
        results = list(
            self.pipeline.stream_frames(
                audio,
                frame_size=frame_size,
                hop_size=hop_size,
                source_id="partial",
            )
        )
        self.assertEqual(len(results), 2)

    # ------------------------------------------------------------------
    # Short / empty buffer edge cases
    # ------------------------------------------------------------------

    def test_buffer_shorter_than_frame_size_yields_nothing(self):
        """If the entire buffer is shorter than frame_size, the generator yields nothing."""
        frame_size = 8192  # larger than a short buffer
        audio_tiny = generate_sine_wave(
            frequency=440.0, duration=0.1, sample_rate=self.sr
        )  # 4410 samples < 8192
        results = list(
            self.pipeline.stream_frames(
                audio_tiny,
                frame_size=frame_size,
                hop_size=frame_size,
                source_id="tiny",
            )
        )
        self.assertEqual(len(results), 0)

    def test_buffer_exactly_one_frame_yields_one_result(self):
        """A buffer of exactly frame_size samples yields exactly one result."""
        frame_size = 4096
        audio_exact = generate_sine_wave(
            frequency=440.0,
            duration=frame_size / self.sr,
            sample_rate=self.sr,
        )
        results = list(
            self.pipeline.stream_frames(
                audio_exact,
                frame_size=frame_size,
                hop_size=frame_size,
                source_id="exact",
            )
        )
        self.assertEqual(len(results), 1)

    # ------------------------------------------------------------------
    # Optional base_frequency harmonic analysis
    # ------------------------------------------------------------------

    def test_harmonics_present_when_base_frequency_given(self):
        """When base_frequency is provided, harmonics dict is non-None on each frame."""
        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=4096,
                hop_size=4096,
                source_id="harm",
                base_frequency=120.0,
            )
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertIsNotNone(r.harmonics)
            self.assertIsInstance(r.harmonics, dict)

    def test_harmonics_absent_when_base_frequency_omitted(self):
        """When base_frequency is omitted, harmonics is None on each frame."""
        results = list(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=4096,
                hop_size=4096,
                source_id="noharm",
            )
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertIsNone(r.harmonics)

    # ------------------------------------------------------------------
    # Filter propagation
    # ------------------------------------------------------------------

    def test_filter_applied_per_frame(self):
        """With a FilterConfig, each frame result reports filtered=True."""
        fcfg = FilterConfig(
            filter_type="bandpass",
            low_cutoff=100.0,
            high_cutoff=1000.0,
            order=4,
            enabled=True,
        )
        pipeline_filtered = AcousticPipeline(
            sample_rate=self.sr,
            filter_config=fcfg,
        )
        results = list(
            pipeline_filtered.stream_frames(
                self.audio_3s,
                frame_size=4096,
                hop_size=4096,
                source_id="filt",
            )
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertTrue(r.filtered, "Expected filtered=True with active FilterConfig.")

    def test_no_filter_applied_when_disabled(self):
        """With FilterConfig disabled, each frame result reports filtered=False."""
        fcfg = FilterConfig(
            filter_type="bandpass",
            low_cutoff=100.0,
            high_cutoff=1000.0,
            order=4,
            enabled=False,
        )
        pipeline_disabled = AcousticPipeline(
            sample_rate=self.sr,
            filter_config=fcfg,
        )
        results = list(
            pipeline_disabled.stream_frames(
                self.audio_3s,
                frame_size=4096,
                hop_size=4096,
                source_id="nofilt",
            )
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertFalse(r.filtered, "Expected filtered=False with disabled FilterConfig.")

    # ------------------------------------------------------------------
    # Multi-channel (2D) input auto-converted to mono
    # ------------------------------------------------------------------

    def test_stereo_input_is_accepted(self):
        """A 2D stereo array is automatically downmixed and stream_frames works normally."""
        mono = self.audio_3s
        stereo = np.stack([mono, mono * 0.5], axis=-1)  # shape (N, 2)
        results = list(
            self.pipeline.stream_frames(
                stereo,
                frame_size=4096,
                hop_size=4096,
                source_id="stereo",
            )
        )
        self.assertGreater(len(results), 0)

    # ------------------------------------------------------------------
    # Custom sample_rate override
    # ------------------------------------------------------------------

    def test_sample_rate_override(self):
        """Passing sample_rate to stream_frames overrides the pipeline default."""
        alt_sr = 22050
        audio_22k = generate_sine_wave(
            frequency=440.0, duration=1.0, sample_rate=alt_sr
        )
        pipeline_44k = AcousticPipeline(sample_rate=44100)  # default is 44.1 kHz
        results = list(
            pipeline_44k.stream_frames(
                audio_22k,
                frame_size=1024,
                hop_size=1024,
                source_id="altsr",
                sample_rate=alt_sr,
            )
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertEqual(r.sample_rate, alt_sr)

    # ------------------------------------------------------------------
    # Parameter validation — TypeError / ValueError
    # ------------------------------------------------------------------

    def test_raises_type_error_for_non_array_audio(self):
        """Non-ndarray audio raises TypeError."""
        with self.assertRaises(TypeError):
            list(
                self.pipeline.stream_frames(
                    [0.1, 0.2, 0.3],  # list, not ndarray
                    frame_size=1024,
                    hop_size=1024,
                    source_id="bad",
                )
            )

    def test_raises_value_error_for_integer_dtype_audio(self):
        """Integer-dtype audio raises ValueError (must be floating-point)."""
        int_audio = np.ones(44100, dtype=np.int16)
        with self.assertRaises(ValueError):
            list(
                self.pipeline.stream_frames(
                    int_audio,
                    frame_size=1024,
                    hop_size=1024,
                    source_id="intbad",
                )
            )

    def test_raises_type_error_for_non_integer_frame_size(self):
        """Float frame_size raises TypeError."""
        with self.assertRaises(TypeError):
            list(
                self.pipeline.stream_frames(
                    self.audio_3s,
                    frame_size=4096.0,
                    hop_size=4096,
                    source_id="bad",
                )
            )

    def test_raises_value_error_for_zero_frame_size(self):
        """frame_size=0 raises ValueError."""
        with self.assertRaises(ValueError):
            list(
                self.pipeline.stream_frames(
                    self.audio_3s,
                    frame_size=0,
                    hop_size=1,
                    source_id="bad",
                )
            )

    def test_raises_value_error_for_frame_size_below_nperseg(self):
        """frame_size below spectrogram nperseg (default 1024) raises ValueError."""
        with self.assertRaises(ValueError):
            list(
                self.pipeline.stream_frames(
                    self.audio_3s,
                    frame_size=512,  # < default nperseg=1024
                    hop_size=512,
                    source_id="bad",
                )
            )

    def test_raises_type_error_for_non_integer_hop_size(self):
        """Float hop_size raises TypeError."""
        with self.assertRaises(TypeError):
            list(
                self.pipeline.stream_frames(
                    self.audio_3s,
                    frame_size=4096,
                    hop_size=2048.5,
                    source_id="bad",
                )
            )

    def test_raises_value_error_for_zero_hop_size(self):
        """hop_size=0 raises ValueError (must be >= 1)."""
        with self.assertRaises(ValueError):
            list(
                self.pipeline.stream_frames(
                    self.audio_3s,
                    frame_size=4096,
                    hop_size=0,
                    source_id="bad",
                )
            )

    def test_raises_value_error_for_hop_exceeding_frame_size(self):
        """hop_size > frame_size raises ValueError."""
        with self.assertRaises(ValueError):
            list(
                self.pipeline.stream_frames(
                    self.audio_3s,
                    frame_size=2048,
                    hop_size=4096,  # hop > frame
                    source_id="bad",
                )
            )

    def test_raises_value_error_for_empty_source_id(self):
        """Empty source_id raises ValueError."""
        with self.assertRaises(ValueError):
            list(
                self.pipeline.stream_frames(
                    self.audio_3s,
                    frame_size=4096,
                    hop_size=4096,
                    source_id="   ",  # whitespace-only
                )
            )

    def test_raises_value_error_for_negative_sample_rate(self):
        """Negative sample_rate raises ValueError."""
        with self.assertRaises(ValueError):
            list(
                self.pipeline.stream_frames(
                    self.audio_3s,
                    frame_size=4096,
                    hop_size=4096,
                    source_id="bad",
                    sample_rate=-1,
                )
            )

    def test_raises_value_error_for_non_finite_audio(self):
        """Audio containing NaN raises ValueError."""
        bad_audio = self.audio_3s.copy()
        bad_audio[1000] = float("nan")
        with self.assertRaises(ValueError):
            list(
                self.pipeline.stream_frames(
                    bad_audio,
                    frame_size=4096,
                    hop_size=4096,
                    source_id="nan",
                )
            )

    # ------------------------------------------------------------------
    # Consistency with single-call process()
    # ------------------------------------------------------------------

    def test_single_frame_matches_process_output(self):
        """A single non-overlapping frame of exactly frame_size samples must
        yield the same features as calling process() directly on that slice."""
        frame_size = 4096
        frame_slice = self.audio_3s[:frame_size]

        # Direct pipeline call
        direct_result = self.pipeline.process(
            audio=frame_slice,
            sample_rate=self.sr,
            source_id="direct_frame0",
        )

        # Via stream_frames — take only the first frame
        stream_result = next(
            self.pipeline.stream_frames(
                self.audio_3s,
                frame_size=frame_size,
                hop_size=frame_size,
                source_id="direct",
            )
        )

        for feat_name in direct_result.features:
            self.assertAlmostEqual(
                direct_result.features[feat_name],
                stream_result.features[feat_name],
                places=10,
                msg=f"Feature '{feat_name}' mismatch between process() and stream_frames().",
            )


if __name__ == "__main__":
    unittest.main()
