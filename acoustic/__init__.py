"""AetherHound Acoustic Digital Signal Processing (DSP) Module.

This package provides audio signal generation, digital filtering,
frequency-domain analysis (FFT), spectrogram generation, and acoustic feature
extraction for detecting covert channels in air-gapped environments.

Ownership: Member 03 – DSP & Acoustic Engineer
"""

from acoustic.audio_io import read_wav, write_wav
from acoustic.features import (
    FeatureFrame,
    compute_dominant_frequency,
    compute_rms_energy,
    compute_spectral_bandwidth,
    compute_spectral_centroid,
    compute_spectral_rolloff,
    compute_zero_crossing_rate,
    create_feature_frame,
    extract_acoustic_features,
)
from acoustic.fft_analysis import (
    analyze_harmonics,
    compute_fft,
    detect_spectral_peaks,
)
from acoustic.filters import (
    butter_bandpass_filter,
    butter_highpass_filter,
    butter_lowpass_filter,
)
from acoustic.generator import (
    generate_acoustic_anomaly,
    generate_fan_noise,
    generate_sine_wave,
)
from acoustic.interface import (
    AcousticSource,
    BufferedAcousticSource,
    Modality,
    SignalFrame,
    SimulatedAcousticSource,
    process_acoustic,
    process_acoustic_stream,
)
from acoustic.alert import (
    AcousticAlertHandler,
    AlertConfig,
    AlertState,
    UIStatusPayload,
)
from acoustic.dataset import (
    ACOUSTIC_FEATURE_NAMES,
    AcousticDataset,
    AcousticDatasetGenerator,
    AcousticFeatureScaler,
)
from acoustic.ml_adapter import (
    ML_EXPECTED_FEATURES,
    AcousticMLAdapter,
    DetectionEvent,
    compute_spectral_entropy,
)
from acoustic.pipeline import (
    AcousticPipeline,
    FilterConfig,
    ProcessingResult,
    SpectrogramConfig,
)
from acoustic.spectrogram import compute_spectrogram, export_spectrogram_plot

__version__ = "1.0.0"
__author__ = "Member 03 – DSP & Acoustic Engineer"

__all__ = [
    "ACOUSTIC_FEATURE_NAMES",
    "AcousticAlertHandler",
    "AcousticDataset",
    "AcousticDatasetGenerator",
    "AcousticFeatureScaler",
    "AcousticMLAdapter",
    "AcousticPipeline",
    "AcousticSource",
    "AlertConfig",
    "AlertState",
    "BufferedAcousticSource",
    "DetectionEvent",
    "FeatureFrame",
    "FilterConfig",
    "ML_EXPECTED_FEATURES",
    "Modality",
    "ProcessingResult",
    "SignalFrame",
    "SimulatedAcousticSource",
    "SpectrogramConfig",
    "UIStatusPayload",
    "analyze_harmonics",
    "butter_bandpass_filter",
    "butter_highpass_filter",
    "butter_lowpass_filter",
    "compute_dominant_frequency",
    "compute_fft",
    "compute_rms_energy",
    "compute_spectral_bandwidth",
    "compute_spectral_centroid",
    "compute_spectral_rolloff",
    "compute_spectrogram",
    "compute_zero_crossing_rate",
    "create_feature_frame",
    "detect_spectral_peaks",
    "export_spectrogram_plot",
    "extract_acoustic_features",
    "generate_acoustic_anomaly",
    "generate_fan_noise",
    "generate_sine_wave",
    "process_acoustic",
    "process_acoustic_stream",
    "read_wav",
    "write_wav",
]
