# AetherHound Acoustic DSP Module

## 1. Module Overview

- **Module Name:** AetherHound Acoustic DSP Module
- **Owner:** Member 03 — DSP & Acoustic Engineer
- **Domain:** Hardware Security / Signals Intelligence (SIGINT)
- **Purpose:** Analyze acoustic emissions from computer hardware and server-room environments to detect suspicious periodic, modulated, or structured acoustic patterns that may indicate covert acoustic communication originating from air-gapped computers.

Air-gapped computers isolated from external networks may be manipulated by targeted malware to modulate physical components—such as CPU cooling fans, hard drive actuators, or internal power circuitry—to emit structured acoustic signals. The AetherHound Acoustic DSP Module provides the signal processing foundation to capture, filter, analyze, and extract features from these acoustic emissions.

---

## 2. Module Responsibilities

As defined in the team responsibility matrix, Member 03 owns:

- **Synthetic Acoustic Signal Generation:** Generating simulated server-room ambient noise, baseline fan noise, and covert structured acoustic transmissions for hardware-free development and testing.
- **Audio Acquisition & Validation:** Loading, validating, and saving standard WAV audio files, along with live microphone capture.
- **Signal Filtering & Noise Reduction:** Isolating target frequency bands and attenuating background acoustic noise.
- **Frequency-Domain Analysis:** Performing Fast Fourier Transform (FFT) computations to identify dominant tones, harmonics, and anomalous periodicities.
- **Time-Frequency Spectrogram Generation:** Generating 2D time-frequency representations (STFT spectrograms) to visualize transient signals and structured frequency shifts over time.
- **Acoustic Feature Extraction:** Computing numerical acoustic descriptors to feed into anomaly detection algorithms.

---

## 3. Module Architecture & Status

The acoustic package is structured into modular Python components:

1. **`generator.py`** *(Implemented in Commit 03)*
   Responsible for synthetic audio generation, baseline fan acoustic profiles, and controlled synthetic acoustic anomalies (e.g., frequency-shift or amplitude-modulated covert patterns) to enable testing without physical hardware. Currently implements `generate_sine_wave()`.

2. **`audio_io.py`** *(Implemented in Commit 06)*
   Responsible for loading, validating, and saving standard uncompressed WAV audio files with strict sample rate and bit-depth validation. Provides `read_wav()` and `write_wav()`.

3. **`recorder.py`** *(Planned)*
   Responsible for real-time microphone recording and audio stream acquisition using PyAudio when physical microphone hardware is attached.

4. **`filters.py`** *(Implemented in Commit 07)*
   Responsible for digital signal filtering using SciPy, including zero-phase Butterworth bandpass, lowpass, highpass filtering, and noise suppression techniques. Provides `butter_lowpass_filter()`, `butter_highpass_filter()`, and `butter_bandpass_filter()`.

5. **`fft_analysis.py`** *(Implemented in Commit 08)*
   Responsible for frequency-domain analysis using FFT, calculating magnitude spectra, power spectral density (PSD), and detecting dominant spectral peaks. Provides `compute_fft()`, `detect_spectral_peaks()`, and `analyze_harmonics()`.

6. **`spectrogram.py`** *(Implemented in Commit 09)*
   Responsible for time-frequency analysis and Short-Time Fourier Transform (STFT) spectrogram computation, supporting both numerical matrix output and visualization. Provides `compute_spectrogram()` and `export_spectrogram_plot()`.

7. **`features.py`** *(Implemented in Commit 10)*
   Responsible for extracting numerical acoustic features (such as RMS energy, spectral centroid, spectral bandwidth, zero-crossing rate, dominant frequency, and spectral rolloff) and bundling them into normalized `FeatureFrame` instances for downstream machine learning analysis. Provides `extract_acoustic_features()` and `create_feature_frame()`.

8. **`pipeline.py`** *(Implemented in Week 2 Closure; `stream_frames` added in Week 4)*
   Responsible for end-to-end DSP pipeline orchestration. Integrates audio loading/validation, configurable digital filtering (low-pass, high-pass, band-pass), FFT frequency analysis, STFT spectrogram generation, and feature extraction into a unified workflow. Provides `AcousticPipeline`, `FilterConfig`, `SpectrogramConfig`, and `ProcessingResult`. Week 4 adds `stream_frames()`: a sliding-window generator that segments long audio buffers into overlapping frames and yields a `ProcessingResult` per frame.

9. **`dataset.py`** *(Implemented in Week 3)*
   Responsible for acoustic feature dataset preparation and deterministic z-score scaling. Extracts feature matrices from baseline cooling fan noise and WAV recordings, strictly separates normal training data from anomaly evaluation splits, and prevents data leakage. Provides `AcousticDataset`, `AcousticDatasetGenerator`, and `AcousticFeatureScaler`.

10. **`ml_adapter.py`** *(Implemented in Week 3)*
    Responsible for bridging Member 03's acoustic descriptors to Member 04's exact ML feature schema (`bandwidth`, `noise_level`, `peak_frequency`, `signal_power`, `spectral_entropy`). Implements `compute_spectral_entropy` and emits normalized `DetectionEvent` objects adhering to `docs/module_interfaces.md`. Provides `AcousticMLAdapter` and `DetectionEvent`.

11. **`alert.py`** *(Implemented in Week 3)*
    Responsible for acoustic anomaly alert state management (`NORMAL`, `ALERT`, `MUTED`), visual status formatting for Member 01's UI (`UIStatusPayload`), and rate-limited buzzer triggering with debounce/cooldown to prevent buzzer flooding on continuous anomaly streams. Provides `AcousticAlertHandler`, `AlertConfig`, `AlertState`, and `UIStatusPayload`.

12. **`interface.py`** *(Implemented in Week 4 — Days 2–4)*
    Provides the software-only acoustic integration interface aligned with the proposed module contracts (`SignalFrame`, `AcousticSource`, `BufferedAcousticSource`, `SimulatedAcousticSource`, `process_acoustic()`, and `process_acoustic_stream()`), enabling uniform frame acquisition (buffer/WAV/simulator), overlapping frame iteration, strict sample-rate/UTC validation, and pipeline feature extraction without hardware or PyAudio dependencies.

---

## 4. Synthetic Audio Generator (`generator.py`)

The `acoustic.generator` module provides offline synthetic audio generation using NumPy without hardware or network requirements.

### 4.1 `generate_sine_wave()`

Generates a continuous sinusoidal audio waveform:
$$y(t) = A \cdot \sin(2\pi f t + \phi)$$

#### Parameters

| Parameter | Type | Default | Description | Constraints |
|---|---|---|---|---|
| `frequency` | `float` | *Required* | Tone frequency in Hertz (Hz) | Must be positive ($f > 0$) and strictly below Nyquist limit ($f < f_s / 2$) |
| `duration` | `float` | *Required* | Signal length in seconds | Must be positive ($\text{duration} > 0$) |
| `sample_rate` | `int` | `44100` | Sampling frequency in Hz | Must be a positive integer ($f_s > 0$) |
| `amplitude` | `float` | `1.0` | Peak normalized amplitude | Must be within range $[0.0, 1.0]$ |
| `phase` | `float` | `0.0` | Initial phase angle in radians | Numeric value |
| `dtype` | `np.dtype` | `np.float64` | Output NumPy data type | e.g. `np.float64`, `np.float32` |

#### Return Value
Returns a 1D `numpy.ndarray` containing the computed discrete time-domain audio samples with length $N = \text{round}(\text{duration} \times \text{sample\_rate})$.

#### Validation and Error Handling
- **`TypeError`**: Raised if non-numeric inputs are provided for frequency, duration, sample rate, amplitude, or phase.
- **`ValueError`**:
  - `frequency <= 0`: Non-positive frequencies are rejected.
  - `frequency >= sample_rate / 2`: Frequencies violating the Nyquist-Shannon sampling theorem are rejected.
  - `duration <= 0` or `sample_rate <= 0`: Non-positive duration or sampling rates are rejected.
  - `amplitude < 0.0` or `amplitude > 1.0`: Out-of-bounds normalized amplitudes are rejected.

### 4.2 `generate_fan_noise()`

Synthesizes multi-harmonic rotational cooling fan tones accompanied by broadband aerodynamic turbulence noise:
$$y(t) = \sum_{k=1}^{M} w_k \cdot \sin(2\pi \cdot k f_0 \cdot t) + \alpha \cdot \mathcal{N}(0, 1)$$

#### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `base_frequency` | `float` | *Required* | Fundamental Blade Pass Frequency in Hz ($f_0 > 0$) |
| `duration` | `float` | *Required* | Signal length in seconds ($> 0$) |
| `sample_rate` | `int` | `44100` | Sampling rate in Hz |
| `harmonics` | `Sequence[float]` | `(1.0, 0.5, 0.25, 0.125)` | Relative amplitude weights of harmonic overtones |
| `amplitude` | `float` | `0.8` | Peak normalized output amplitude in range $[0.0, 1.0]$ |
| `noise_level` | `float` | `0.1` | Broadband airflow turbulence noise level $[0.0, 1.0]$ |
| `seed` | `Optional[int]` | `None` | Random seed for deterministic reproducibility |
| `dtype` | `Any` | `np.float64` | Output floating-point NumPy data type |

### 4.3 `generate_acoustic_anomaly()`

Simulates covert acoustic communication channels originating from compromised computers (e.g., Fansmitter-style malware modulating fan speeds to exfiltrate data).

#### Supported Anomaly Types
- **`frequency_shift`**: Frequency Shift Keying (FSK) where fan rotational frequency shifts by $\Delta f$ during active pulses.
- **`pulsed_burst`**: Periodic burst bursts of anomalous acoustic energy (OOK / amplitude bursts).
- **`frequency_modulation`**: Continuous sinusoidal RPM frequency modulation.

#### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `base_frequency` | `float` | *Required* | Normal baseline fan frequency in Hz ($f_0 > 0$) |
| `duration` | `float` | *Required* | Total signal length in seconds |
| `sample_rate` | `int` | `44100` | Sampling rate in Hz |
| `anomaly_type` | `str` | `"frequency_shift"` | Type of covert anomaly (`frequency_shift`, `pulsed_burst`, `frequency_modulation`) |
| `shift_hz` | `float` | `40.0` | Frequency deviation during anomaly pulse |
| `pulse_duration` | `float` | `0.5` | Duration of each pulse in seconds |
| `pulse_interval` | `float` | `1.0` | Repetition period between pulses |
| `harmonics` | `Sequence[float]` | `(1.0, 0.5, 0.25)` | Harmonic overtone amplitude weights |
| `amplitude` | `float` | `0.8` | Peak normalized output amplitude |
| `noise_level` | `float` | `0.05` | Background turbulence noise level |
| `seed` | `Optional[int]` | `None` | Deterministic random seed |

### 4.4 Usage Example

```python
from acoustic import generate_fan_noise, generate_sine_wave
import numpy as np

# 1. Generate a 1-second 440 Hz test tone at 44.1 kHz
audio = generate_sine_wave(
    frequency=440.0,
    duration=1.0,
    sample_rate=44100,
    amplitude=0.8
)

# 2. Generate a 150 Hz synthetic server cooling fan hum with 4 harmonics
fan_audio = generate_fan_noise(
    base_frequency=150.0,
    duration=2.0,
    sample_rate=44100,
    harmonics=(1.0, 0.6, 0.3, 0.15),
    amplitude=0.75,
    noise_level=0.15,
    seed=42
)
```

---

## 5. Audio Input and Output (`audio_io.py`)

The `acoustic.audio_io` module handles loading, saving, and verifying uncompressed WAV audio files:

- **`write_wav(file_path, audio, sample_rate=44100, subtype='PCM_16')`**: Saves 1D or 2D audio arrays into standard 16-bit PCM or 32-bit float WAV files with automatic directory creation and range normalization.
- **`read_wav(file_path, target_dtype=np.float64, mono=True)`**: Ingests WAV files, automatically normalizes integer PCM formats (`uint8`, `int16`, `int32`) to normalized floating-point range $[-1.0, 1.0]$, and optionally downmixes multi-channel files to mono.

### 5.1 Usage Example

```python
from acoustic import read_wav, write_wav, generate_fan_noise

# Generate and save a synthetic fan recording
audio = generate_fan_noise(base_frequency=120.0, duration=2.0, sample_rate=44100)
write_wav("data/synthetic/fan_test.wav", audio, sample_rate=44100)

# Load the WAV back into normalized numpy float array
loaded_audio, sr = read_wav("data/synthetic/fan_test.wav")
print(f"Loaded {len(loaded_audio)} samples at {sr} Hz")
```

---

## 6. Digital Audio Filtering (`filters.py`)

The `acoustic.filters` module provides zero-phase digital filtering using SciPy (`scipy.signal.butter` and `scipy.signal.filtfilt`):

- **`butter_lowpass_filter(data, cutoff_freq, sample_rate=44100, order=4)`**: Attenuates high-frequency hiss and transient spikes above `cutoff_freq`.
- **`butter_highpass_filter(data, cutoff_freq, sample_rate=44100, order=4)`**: Removes DC offsets, sub-audible mechanical rumble, and low-frequency drift below `cutoff_freq`.
- **`butter_bandpass_filter(data, low_cutoff, high_cutoff, sample_rate=44100, order=4)`**: Isolates specific acoustic frequency bands of interest (such as fan blade-pass harmonics or ultrasonic communication channels).

---

## 7. FFT Frequency Analysis (`fft_analysis.py`)

The `acoustic.fft_analysis` module performs frequency-domain characterization:

- **`compute_fft(data, sample_rate=44100, window='hann')`**: Computes single-sided discrete Fourier magnitude spectra with windowing correction factors.
- **`detect_spectral_peaks(frequencies, magnitudes, threshold_rel=0.05, min_distance_hz=10.0, max_peaks=10)`**: Identifies prominent spectral peaks sorted by magnitude.
- **`analyze_harmonics(base_frequency, peak_frequencies, tolerance_hz=5.0, max_harmonics=5)`**: Matches detected peaks to expected integer harmonic orders ($f_0, 2f_0, 3f_0, \dots$) to characterize fan rotation rates.

---

## 8. Spectrogram Generation (`spectrogram.py`)

The `acoustic.spectrogram` module performs time-frequency STFT decomposition and headless visualization:

- **`compute_spectrogram(data, sample_rate=44100, nperseg=1024, noverlap=None, window='hann')`**: Generates discrete 2D time-frequency magnitude matrices using SciPy STFT.
- **`export_spectrogram_plot(frequencies, times, Sxx, output_path, title='Acoustic Spectrogram', cmap='viridis', db_scale=True)`**: Generates publication-ready static PNG spectrogram plots in headless environments using the Matplotlib `Agg` backend.

---

## 9. Feature Extraction & ML Data Contracts (`features.py`)

The `acoustic.features` module computes standard numerical descriptors and interfaces with Member 04's anomaly detection pipeline:

- **Features Extracted:**
  - `rms_energy`: Root Mean Square of time-domain signal power.
  - `zero_crossing_rate`: Rate of sign-changes measuring signal noisiness / frequency center.
  - `spectral_centroid`: Center of spectral mass in Hz.
  - `spectral_bandwidth`: Spectral spread / variance around the centroid in Hz.
  - `dominant_frequency`: Frequency bin exhibiting maximum spectral amplitude in Hz.
  - `spectral_rolloff`: Frequency cutoff below which 85% of cumulative spectral energy is concentrated.
- **`create_feature_frame(data, sample_rate=44100, source_id='acoustic_default', timestamp=None)`**: Creates a validated `FeatureFrame` complying with the project integration contract in `docs/module_interfaces.md`.

---

## 10. Acoustic Processing Pipeline (`pipeline.py`)

The `acoustic.pipeline` module unifies the entire acoustic DSP workflow:

- **`AcousticPipeline(sample_rate=44100, filter_config=None, spectrogram_config=None, ...)`**: High-level DSP pipeline runner.
- **`FilterConfig(filter_type='bandpass', cutoff_freq=None, low_cutoff=None, high_cutoff=None, order=4, enabled=True)`**: Configures zero-phase digital filtering stages.
- **`SpectrogramConfig(nperseg=1024, noverlap=None, window='hann')`**: Configures STFT spectrogram matrix calculations.
- **`ProcessingResult`**: Dataclass packaging raw signal, filtered signal, FFT spectrum, detected peaks, harmonic overtones, spectrogram time-frequency matrix, scalar acoustic features, and `FeatureFrame`. Provides `.to_summary_dict()`.
- **`stream_frames(audio, frame_size, hop_size, source_id, base_frequency, sample_rate)`** *(Implemented in Week 4)*: Sliding-window frame iterator. Segments a long audio buffer into overlapping or non-overlapping frames of `frame_size` samples, advancing by `hop_size` samples each step, and yields a fully processed `ProcessingResult` per frame. Partial trailing frames are silently skipped. See §10.2 below.

### 10.1 Pipeline Usage Example

```python
from acoustic import AcousticPipeline, FilterConfig, generate_fan_noise

# 1. Initialize pipeline with optional bandpass filter (100 Hz - 1000 Hz)
filter_cfg = FilterConfig(
    filter_type="bandpass",
    low_cutoff=100.0,
    high_cutoff=1000.0,
    order=4,
    enabled=True
)
pipeline = AcousticPipeline(sample_rate=44100, filter_config=filter_cfg)

# 2. Ingest synthetic or real audio
audio = generate_fan_noise(base_frequency=120.0, duration=1.0, sample_rate=44100)

# 3. Process signal through full pipeline
result = pipeline.process(audio, source_id="fan_sensor_alpha", base_frequency=120.0)

# 4. Access structured outputs
print(f"Dominant frequency: {result.features['dominant_frequency']:.1f} Hz")
print(f"Spectrogram shape: {result.spectrogram_matrix.shape}")
print(f"Top spectral peak: {result.spectral_peaks[0]}")
print(f"Feature frame contract: {result.feature_frame.modality}")
```

### 10.2 Sliding-Window Frame Streaming (`stream_frames()`) *(Week 4)*

`stream_frames()` provides a **frame-buffered streaming analysis primitive** for processing long audio recordings (or simulated continuous capture sessions) without loading the entire signal into a single pipeline call. It is the foundational building block for:

- Rolling acoustic surveillance over multi-second recordings.
- Batch feature extraction across time (feeding `AcousticDataset`).
- Future integration with `recorder.py` once real-time microphone capture is added.

#### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `audio` | `np.ndarray` | *Required* | 1D or 2D float audio buffer. 2D inputs are downmixed to mono. |
| `frame_size` | `int` | *Required* | Samples per frame. Must be ≥ `spectrogram_config.nperseg` (default 1024). |
| `hop_size` | `int` | *Required* | Samples to advance between frames. Range: `[1, frame_size]`. |
| `source_id` | `str` | `"acoustic_stream"` | Base source label. Each frame is tagged `"<source_id>_frame<N>"`. |
| `base_frequency` | `Optional[float]` | `None` | Fundamental Hz for harmonic analysis per frame. |
| `sample_rate` | `Optional[int]` | `None` | Override sampling rate (defaults to `self.sample_rate`). |

#### Overlap Configurations

| Mode | Setting | Description |
|---|---|---|
| Non-overlapping | `hop_size == frame_size` | Frames are contiguous, no sample reuse. |
| 50 % overlap | `hop_size = frame_size // 2` | Standard STFT-style overlap for time continuity. |
| Maximum density | `hop_size = 1` | Every possible aligned window; maximum time resolution. |

#### Usage Example

```python
from acoustic import AcousticPipeline, FilterConfig, generate_fan_noise

pipeline = AcousticPipeline(sample_rate=44100)

# Simulate a 10-second fan noise recording
audio = generate_fan_noise(base_frequency=120.0, duration=10.0, sample_rate=44100, seed=42)

# Analyze with 4096-sample frames at 50 % overlap
for result in pipeline.stream_frames(
    audio,
    frame_size=4096,
    hop_size=2048,
    source_id="fan_sensor_alpha",
    base_frequency=120.0,
):
    dom_freq = result.features["dominant_frequency"]
    rms = result.features["rms_energy"]
    print(f"{result.source_id}: dom_freq={dom_freq:.1f} Hz, rms={rms:.4f}")
```

---

## 11. Week 3 ML Dataset Preparation & Feature Scaling (`dataset.py`)

To support Member 04's Autoencoder baseline training, `acoustic.dataset` extracts and scales normalized acoustic feature matrices:

```python
from acoustic import AcousticDatasetGenerator, AcousticFeatureScaler

# 1. Generate controlled baseline normal training split and anomaly test split
generator = AcousticDatasetGenerator(sample_rate=44100)
dataset = generator.generate_synthetic_dataset(n_normal=100, n_anomalies=20)

X_normal_train = dataset.get_normal_subset()
X_anomaly_test = dataset.get_anomaly_subset()

# 2. Fit scaler strictly on normal baseline data (zero data leakage)
scaler = AcousticFeatureScaler()
X_train_scaled = scaler.fit_transform(X_normal_train)

# 3. Transform test evaluation data with normal fitted parameters
X_test_scaled = scaler.transform(X_anomaly_test)
```

---

## 12. Week 3 Acoustic-to-ML Adapter (`ml_adapter.py`)

Translates Member 03's acoustic descriptors to Member 04's exact feature contract:

- **Mapped Features:**
  - `signal_power` = $\text{RMS}^2$
  - `peak_frequency` = dominant frequency (Hz)
  - `bandwidth` = spectral bandwidth (Hz)
  - `noise_level` = zero crossing rate
  - `spectral_entropy` = normalized Shannon spectral entropy in $[0.0, 1.0]$ via `compute_spectral_entropy()`
- **Output:** Standardized `DetectionEvent` (`timestamp`, `modality="acoustic"`, `source_id`, `anomaly_score`, `is_anomaly`, `frequency`) with UTC timestamp normalization.
- **Schema & Modality Validation:** `AcousticMLAdapter.evaluate_feature_frame()` (and its `docs/module_interfaces.md` alias `AcousticMLAdapter.predict()`) enforces `modality == "acoustic"`, finite 1D feature arrays matching `feature_names`, and presence of required acoustic descriptors (`rms_energy`, `dominant_frequency`, `spectral_bandwidth`, `zero_crossing_rate`).

---

## 13. Week 3 Anomaly Alerting & Buzzer Rate Limiting (`alert.py`)

Handles anomaly states and coordinates with Member 01's terminal UI:

- **State Machine:** `NORMAL`, `ALERT`, `MUTED`
- **UI Contract:** `UIStatusPayload` exposing `is_red_alert`, `current_score`, `threshold`, and `buzzer_active` for Member 01's Curses/Rich interface.
- **Buzzer Protection:** Configurable cooldown timer (`buzzer_cooldown_s`, default 2.0 s) prevents buzzer flooding/continuous buzzing on streaming audio frames.
- **Headless Fallback:** Uses console bell (`\a`), custom callbacks, or graceful silent degradation on headless Linux servers.

---

## 14. Week 4 Signal Frame Integration Interface (`interface.py`)

Provides a minimal, software-only acquisition and processing integration boundary matching the `SignalFrame`, `AcousticSource`, and `process_acoustic()` contracts:

- **`SignalFrame(modality, timestamp, source_id, sample_rate, samples)`**: Validated raw signal block dataclass (`modality` in `{"acoustic", "rf"}`, UTC-normalized timezone-aware `timestamp`, non-empty `source_id`, positive finite `sample_rate`, finite `samples` array). Acoustic frames expect real floating-point normalized audio arrays; exposes `num_samples`, `num_channels`, and `duration_seconds`.
- **`AcousticSource`**: Acquisition base interface defining `read_frame() -> SignalFrame`, `iter_frames(max_frames=None)`, and `__iter__()` for bounded or full stream iteration until `EOFError`.
- **`BufferedAcousticSource(samples, sample_rate=44100, frame_size=4096, source_id='acoustic_buffer', start_timestamp=None, loop=False, hop_size=None)`**: Software-only `AcousticSource` reading sequential (overlapping or non-overlapping) frames from an in-memory NumPy audio buffer or WAV file via `BufferedAcousticSource.from_wav()`, supporting 2D stereo downmix, deterministic `hop_size`-aligned timestamps, optional looping, `reset()`, and `EOFError` on end-of-buffer.
- **`SimulatedAcousticSource(sample_rate=44100, frame_size=4096, base_frequency=120.0, source_id='acoustic_sim', anomaly_frames=None, anomaly_type='frequency_shift', shift_hz=50.0, noise_level=0.08, seed=42, max_frames=None, start_timestamp=None)`**: Deterministic software-only synthetic `AcousticSource` generating repeatable cooling-fan `SignalFrame` blocks (with optional anomaly frame injection) without hardware or PyAudio.
- **`process_acoustic(frame, pipeline=None, base_frequency=None, strict_sample_rate=False) -> FeatureFrame`**: Rejects non-`"acoustic"` frames, validates integer sample rate (optionally enforcing exact match against `pipeline.sample_rate` and validating enabled filter cutoffs against `frame.sample_rate`), and runs `frame.samples` through `AcousticPipeline.process()` to return a standardized `FeatureFrame`.
- **`process_acoustic_stream(source, pipeline=None, base_frequency=None, strict_sample_rate=False, max_frames=None) -> Iterator[FeatureFrame]`**: Streams `SignalFrame` blocks from any `AcousticSource` through `process_acoustic()`.

```python
from acoustic import (
    AcousticAlertHandler,
    AcousticMLAdapter,
    AcousticPipeline,
    SimulatedAcousticSource,
    process_acoustic_stream,
)

source = SimulatedAcousticSource(
    sample_rate=44100,
    frame_size=4096,
    base_frequency=120.0,
    source_id="fan_sim",
    anomaly_frames=[2],
    seed=42,
    max_frames=4,
)
pipeline = AcousticPipeline(sample_rate=44100)
adapter = AcousticMLAdapter()
alert_handler = AcousticAlertHandler()

for feature_frame in process_acoustic_stream(source, pipeline=pipeline, strict_sample_rate=True):
    event = adapter.predict(feature_frame)
    ui_status = alert_handler.process_event(event)
    print(feature_frame.source_id, event.is_anomaly, ui_status.state)
```

---

## 15. Technology Stack

The module relies strictly on standard local scientific Python libraries:

- **Python 3:** Core programming language ensuring cross-platform, local standalone execution.
- **NumPy:** High-performance vectorized numerical operations, multidimensional array manipulations, and buffer management.
- **SciPy:** Digital signal processing algorithms (`scipy.signal`), digital filter design, window functions, and frequency transforms.
- **PyAudio:** Optional hardware microphone audio capture via PortAudio bindings (not required for software-only operation).
- **SoundFile:** Uncompressed WAV file I/O ensuring precise sample-rate control and lossless floating-point representations.
- **Matplotlib:** Static rendering and generation of spectrogram plots and spectral diagnostic figures.

---

## 16. Offline-First Architecture

AetherHound is designed for high-security, air-gapped environments. Consequently, the acoustic DSP module adheres strictly to an offline-first architecture:

- **Zero Cloud Dependencies:** No remote servers, external APIs, telemetry, or network-bound services are used.
- **Standalone Local Execution:** All signal generation, filtering, transformations, feature extractions, and simulated frame streaming execute entirely in local memory on the host system without physical microphone hardware.
- **No Web Frameworks:** The module is a pure Python library designed to be invoked via CLI or local background services without web servers, browsers, HTML, or CSS.

---

## 17. Integration Contracts & Team Boundaries

The acoustic DSP package exposes explicit, validated data contracts for cross-module integration:

- **Acquisition → Processing (`SignalFrame`, `AcousticSource`, `process_acoustic`):** Produces UTC-timestamped, finite floating-point `SignalFrame` blocks (`modality="acoustic"`) and transforms them into `FeatureFrame` objects via `AcousticPipeline`.
- **Processing → ML Detection (`FeatureFrame`, `AcousticMLAdapter.predict`, `DetectionEvent`):** Maps acoustic descriptors to Member 04's schema (`bandwidth`, `noise_level`, `peak_frequency`, `signal_power`, `spectral_entropy`), rejects non-`"acoustic"` frames, and emits UTC-normalized `DetectionEvent` payloads.
- **Detection → CLI / Alerting (`AcousticAlertHandler`, `UIStatusPayload`):** Translates `DetectionEvent` objects into `NORMAL` / `ALERT` / `MUTED` states with rate-limited buzzer triggering for Member 01's terminal interface.

### 17.1 End-to-End Acoustic Data Flow

```text
SimulatedAcousticSource / BufferedAcousticSource (or WAV via from_wav)
  └── SignalFrame(modality="acoustic", timestamp=UTC, sample_rate, samples)
        └── process_acoustic() / process_acoustic_stream() -> AcousticPipeline.process()
              └── FeatureFrame(modality="acoustic", timestamp=UTC, features, feature_names)
                    └── AcousticMLAdapter.predict() -> DetectionEvent(modality="acoustic", timestamp=UTC)
                          └── AcousticAlertHandler.process_event() -> UIStatusPayload
```

### 17.2 Reproducibility

All synthetic generation, streaming simulation, dataset preparation, and feature scaling support explicit random seeds (`seed=...`) and optional deterministic `start_timestamp` progression so repeated offline runs yield identical `SignalFrame` arrays, `FeatureFrame` descriptors, `DetectionEvent` scores, and scaled dataset matrices.

### 17.3 Known Integration Dependencies

- **Member 04 ML Inference (`ml.interface.detect_anomaly`):** Resides on `member/karthik` (not yet merged into `member/piyush`); `AcousticMLAdapter` accepts `detector_fn` for live delegation and provides deterministic threshold-based fallback scoring when running standalone.
- **Member 01 System CLI & Event Routing:** Interface contracts (`SignalFrame`, `FeatureFrame`, `DetectionEvent`) follow `docs/module_interfaces.md` (`member/aditya`, not yet merged into `member/piyush`).
- **Live Microphone Hardware (`recorder.py` / `pyaudio`):** Optional hardware-only capture is not implemented; `BufferedAcousticSource` (array/WAV) and `SimulatedAcousticSource` provide full software-only operation.

---

## 18. Dependencies & Linux Installation

### 18.1 Dependency Classification

To maintain a clean offline-first footprint, dependencies are divided into **Required** (core DSP, synthetic signal generation, analysis, visualization) and **Optional** (hardware-dependent real-time microphone capture):

| Package | Status | Purpose | Cross-Project Usage |
|---|---|---|---|
| **`numpy`** | **Required** | High-performance array buffers, signal vectors, math | Shared with Member 01 & Member 02 |
| **`scipy`** | **Required** | Digital filter design (`scipy.signal`), windowing, STFT | Shared with Member 02 (RF) |
| **`soundfile`** | **Required** | Lossless uncompressed WAV file I/O & validation | Acoustic module specific |
| **`matplotlib`** | **Required** | Spectrogram generation, frequency spectrum plotting | Shared across project |
| **`pyaudio`** | **Optional** | Real-time live microphone stream acquisition | Optional (hardware capture only) |

> **Note on Hardware Independence:** Synthetic audio generation, digital filtering, FFT, spectrogram calculation, feature extraction, `BufferedAcousticSource`, and `SimulatedAcousticSource` operate completely without `pyaudio` or physical microphone hardware.

### 18.2 Repository Dependency Strategy

To avoid duplicate configuration files and conflicting version constraints across team members, all project dependencies are managed centrally in the root [`requirements.txt`](../requirements.txt).

### 18.3 Linux Installation Guide

#### Option A: Python Virtual Environment (Recommended)
Modern Linux distributions (Debian 12+, Ubuntu 24.04+, Arch Linux) enforce [PEP 668](https://peps.python.org/pep-0668/) externally managed environments. A virtual environment is the recommended installation path:

```bash
# 1. Create and activate a local virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Upgrade pip
pip install --upgrade pip

# 3. Install core dependencies (offline synthetic testing & DSP)
pip install -r requirements.txt
```

If physical microphone recording is not required or PortAudio system libraries are unavailable, core dependencies can be installed standalone:
```bash
pip install numpy scipy soundfile matplotlib
```

#### Option B: Linux System Prerequisites (for PyAudio & SoundFile)
If compiling `pyaudio` from source or linking against native audio libraries, install the PortAudio and libsndfile development headers:

- **Debian / Ubuntu:**
  ```bash
  sudo apt update
  sudo apt install libsndfile1 portaudio19-dev python3-pyaudio
  ```

- **Arch Linux:**
  ```bash
  sudo pacman -S libsndfile portaudio
  # Or via pacman system Python packages:
  sudo pacman -S python-numpy python-scipy python-matplotlib python-soundfile python-pyaudio
  ```

- **Fedora / RHEL:**
  ```bash
  sudo dnf install libsndfile portaudio-devel
  ```

### 18.4 Offline / Air-Gapped Deployment
For air-gapped computers with no internet access:
1. On an internet-connected staging machine, download pre-built wheels:
   ```bash
   pip download -r requirements.txt -d ./vendor/
   ```
2. Transfer `./vendor/` to the air-gapped target machine via secure physical media.
3. Install wheels entirely offline:
   ```bash
   pip install --no-index --find-links=./vendor/ -r requirements.txt
   ```

---

## 19. Running the Test Suite

All acoustic unit, integration, and regression tests run offline using Python's built-in `unittest` runner:

```bash
# Run the complete acoustic test suite
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests

# Run specific integration and regression test modules
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest tests.test_interface tests.test_ml_adapter tests.test_stream_frames -v
```



