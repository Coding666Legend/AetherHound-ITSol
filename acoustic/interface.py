"""Acoustic integration interface for AetherHound.

Implements the software-only acoustic acquisition and processing integration
contracts aligned with `docs/module_interfaces.md`:
- `SignalFrame`: Standardized raw signal block container.
- `AcousticSource`: Acquisition interface supplying `SignalFrame` blocks.
- `BufferedAcousticSource`: Software-only `AcousticSource` backed by an
  in-memory audio buffer (e.g., synthetic signals or loaded WAV files).
- `process_acoustic`: Validates an acoustic `SignalFrame` and processes it
  through `AcousticPipeline` into a standardized `FeatureFrame`.

Owner: Member 03 – DSP & Acoustic Engineer
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from typing import Any, Dict, Iterator, Literal, Optional, Union
import numpy as np

from acoustic.audio_io import read_wav
from acoustic.features import FeatureFrame
from acoustic.pipeline import AcousticPipeline

Modality = Literal["rf", "acoustic"]


def _normalize_utc_timestamp(ts: datetime, field_name: str = "timestamp") -> datetime:
    """Validate that a value is a datetime and normalize it to timezone-aware UTC."""
    if not isinstance(ts, datetime):
        raise TypeError(
            f"{field_name} must be a datetime object, got {type(ts).__name__}."
        )
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _validate_positive_finite_rate(sample_rate: Any) -> float:
    """Validate and convert a sample rate value to a positive finite float."""
    if isinstance(sample_rate, bool) or not isinstance(
        sample_rate, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"sample_rate must be numeric, got {type(sample_rate).__name__}."
        )
    rate = float(sample_rate)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"sample_rate must be positive and finite, got {sample_rate}.")
    return rate


@dataclass
class SignalFrame:
    """Standardized raw signal frame container per `docs/module_interfaces.md`.

    Attributes
    ----------
    modality : Literal["rf", "acoustic"]
        Signal modality identifier (`"acoustic"` for audio or `"rf"` for RF).
    timestamp : datetime
        Timezone-aware UTC timestamp associated with the captured block.
        Naive datetimes are normalized to UTC.
    source_id : str
        Stable non-empty identifier for the simulator or acquisition source.
    sample_rate : float
        Sampling rate in samples per second (Hz). Must be positive and finite.
    samples : np.ndarray
        Raw signal samples. For `"acoustic"`, must be a 1D or 2D finite
        floating-point NumPy array (normalized amplitude convention).
        For `"rf"`, may be a finite real or complex floating-point NumPy array.
    """

    modality: Modality
    timestamp: datetime
    source_id: str
    sample_rate: float
    samples: np.ndarray

    def __post_init__(self) -> None:
        if self.modality not in ("acoustic", "rf"):
            raise ValueError(
                f"modality must be 'acoustic' or 'rf', got '{self.modality}'."
            )

        self.timestamp = _normalize_utc_timestamp(self.timestamp, field_name="timestamp")

        if not isinstance(self.source_id, str) or len(self.source_id.strip()) == 0:
            raise ValueError(
                f"source_id must be a non-empty string, got '{self.source_id}'."
            )
        self.source_id = self.source_id.strip()

        self.sample_rate = _validate_positive_finite_rate(self.sample_rate)

        if not isinstance(self.samples, np.ndarray):
            raise TypeError(
                f"samples must be a NumPy ndarray, got {type(self.samples).__name__}."
            )
        if self.samples.ndim not in (1, 2):
            raise ValueError(
                f"samples must be a 1D or 2D array, got {self.samples.ndim}D with shape {self.samples.shape}."
            )
        if self.samples.size == 0:
            raise ValueError("samples array must not be empty.")

        if self.modality == "acoustic":
            if not np.issubdtype(self.samples.dtype, np.floating):
                raise ValueError(
                    f"Acoustic samples must have a real floating-point dtype, got {self.samples.dtype}."
                )
        else:
            if not (
                np.issubdtype(self.samples.dtype, np.floating)
                or np.issubdtype(self.samples.dtype, np.complexfloating)
            ):
                raise ValueError(
                    f"RF samples must have a floating or complex dtype, got {self.samples.dtype}."
                )

        if not np.all(np.isfinite(self.samples)):
            raise ValueError("samples array contains non-finite values (NaN or Inf).")

    @property
    def num_samples(self) -> int:
        """Number of discrete time samples along the primary axis."""
        return int(self.samples.shape[0])

    @property
    def num_channels(self) -> int:
        """Number of signal channels (1 for 1D arrays, shape[1] for 2D arrays)."""
        return 1 if self.samples.ndim == 1 else int(self.samples.shape[1])

    @property
    def duration_seconds(self) -> float:
        """Frame duration in seconds computed from num_samples and sample_rate."""
        return float(self.num_samples / self.sample_rate)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize SignalFrame metadata and samples to a JSON-friendly dictionary."""
        if np.iscomplexobj(self.samples):
            serialized_samples: Any = {
                "real": self.samples.real.tolist(),
                "imag": self.samples.imag.tolist(),
            }
        else:
            serialized_samples = self.samples.tolist()

        return {
            "modality": self.modality,
            "timestamp": self.timestamp.isoformat(),
            "source_id": self.source_id,
            "sample_rate": float(self.sample_rate),
            "samples": serialized_samples,
        }


class AcousticSource:
    """Acquisition interface for supplying acoustic `SignalFrame` blocks."""

    def read_frame(self) -> SignalFrame:
        """Return the next audio frame from a simulator or acquisition adapter."""
        raise NotImplementedError

    def iter_frames(self, max_frames: Optional[int] = None) -> Iterator[SignalFrame]:
        """Yield sequential `SignalFrame` blocks until exhausted or `max_frames` reached.

        Parameters
        ----------
        max_frames : Optional[int], optional
            Optional maximum number of frames to yield. If None, yields until
            `read_frame()` raises `EOFError`.
        """
        if max_frames is not None:
            if isinstance(max_frames, bool) or not isinstance(
                max_frames, (int, np.integer)
            ):
                raise TypeError(
                    f"max_frames must be a positive integer, got {type(max_frames).__name__}."
                )
            if int(max_frames) <= 0:
                raise ValueError(f"max_frames must be positive, got {max_frames}.")
            limit = int(max_frames)
        else:
            limit = None

        count = 0
        while limit is None or count < limit:
            try:
                yield self.read_frame()
            except EOFError:
                break
            count += 1


class BufferedAcousticSource(AcousticSource):
    """Software-only `AcousticSource` reading sequential frames from an audio array.

    Slices an in-memory NumPy audio buffer (for example, synthetic fan noise
    from `acoustic.generator` or audio loaded via `acoustic.audio_io.read_wav`)
    into fixed-size `SignalFrame` blocks without requiring microphone hardware
    or PyAudio.

    Parameters
    ----------
    samples : np.ndarray
        1D or 2D floating-point audio buffer. 2D arrays are averaged to mono.
    sample_rate : int, optional
        Sampling rate in Hz (default 44100).
    frame_size : int, optional
        Number of samples per emitted `SignalFrame` (default 4096).
    hop_size : Optional[int], optional
        Number of samples to advance between consecutive frame starts.
        If None, defaults to `frame_size` (non-overlapping frames).
    source_id : str, optional
        Stable source identifier assigned to emitted frames (default `'acoustic_buffer'`).
    start_timestamp : Optional[datetime], optional
        Optional initial UTC timestamp. If provided, each frame timestamp advances
        deterministically by `hop_size / sample_rate` seconds. If None, current
        UTC time is recorded on each `read_frame()` call.
    loop : bool, optional
        If True, wrap around to the beginning after the last complete frame
        instead of raising `EOFError` (default False).
    """

    def __init__(
        self,
        samples: np.ndarray,
        sample_rate: int = 44100,
        frame_size: int = 4096,
        source_id: str = "acoustic_buffer",
        start_timestamp: Optional[datetime] = None,
        loop: bool = False,
        hop_size: Optional[int] = None,
    ) -> None:
        if not isinstance(samples, np.ndarray):
            raise TypeError(
                f"samples must be a NumPy ndarray, got {type(samples).__name__}."
            )
        if not np.issubdtype(samples.dtype, np.floating):
            raise ValueError(
                f"samples must have a floating-point dtype, got {samples.dtype}."
            )
        if samples.ndim == 2:
            clean_samples = np.mean(samples, axis=-1, dtype=np.float64)
        elif samples.ndim == 1:
            clean_samples = samples.astype(np.float64, copy=True)
        else:
            raise ValueError(
                f"samples must be a 1D or 2D array, got {samples.ndim}D."
            )
        if clean_samples.size == 0:
            raise ValueError("samples array must not be empty.")
        if not np.all(np.isfinite(clean_samples)):
            raise ValueError("samples array contains non-finite values (NaN or Inf).")

        if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
            raise TypeError(
                f"sample_rate must be an integer, got {type(sample_rate).__name__}."
            )
        if int(sample_rate) <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate} Hz.")

        if isinstance(frame_size, bool) or not isinstance(frame_size, (int, np.integer)):
            raise TypeError(
                f"frame_size must be an integer, got {type(frame_size).__name__}."
            )
        if int(frame_size) <= 0:
            raise ValueError(f"frame_size must be positive, got {frame_size}.")

        if hop_size is None:
            resolved_hop = int(frame_size)
        else:
            if isinstance(hop_size, bool) or not isinstance(hop_size, (int, np.integer)):
                raise TypeError(
                    f"hop_size must be an integer, got {type(hop_size).__name__}."
                )
            if int(hop_size) <= 0:
                raise ValueError(f"hop_size must be positive, got {hop_size}.")
            resolved_hop = int(hop_size)

        if not isinstance(source_id, str) or len(source_id.strip()) == 0:
            raise ValueError(
                f"source_id must be a non-empty string, got '{source_id}'."
            )

        if start_timestamp is not None:
            start_timestamp = _normalize_utc_timestamp(
                start_timestamp, field_name="start_timestamp"
            )

        if not isinstance(loop, bool):
            raise TypeError(f"loop must be a bool, got {type(loop).__name__}.")

        self._samples = clean_samples
        self.sample_rate = int(sample_rate)
        self.frame_size = int(frame_size)
        self.hop_size = resolved_hop
        self.source_id = source_id.strip()
        self.start_timestamp = start_timestamp
        self.loop = loop

        if self.loop and len(self._samples) < self.frame_size:
            raise ValueError(
                f"Buffer length ({len(self._samples)}) must be at least frame_size "
                f"({self.frame_size}) when loop=True."
            )

        self._offset = 0
        self._frames_emitted = 0

    @classmethod
    def from_wav(
        cls,
        file_path: Union[str, Path],
        frame_size: int = 4096,
        hop_size: Optional[int] = None,
        source_id: Optional[str] = None,
        start_timestamp: Optional[datetime] = None,
        loop: bool = False,
    ) -> "BufferedAcousticSource":
        """Create a `BufferedAcousticSource` by loading an uncompressed WAV file."""
        path_obj = Path(file_path)
        audio_data, file_sr = read_wav(path_obj, mono=True)
        resolved_sid = path_obj.stem if source_id is None else source_id
        return cls(
            samples=audio_data,
            sample_rate=file_sr,
            frame_size=frame_size,
            hop_size=hop_size,
            source_id=resolved_sid,
            start_timestamp=start_timestamp,
            loop=loop,
        )

    @property
    def total_frames(self) -> int:
        """Total number of complete frames available in the buffer."""
        if len(self._samples) < self.frame_size:
            return 0
        return (len(self._samples) - self.frame_size) // self.hop_size + 1

    @property
    def remaining_frames(self) -> int:
        """Number of complete frames remaining before end-of-buffer."""
        remaining_samples = len(self._samples) - self._offset
        if remaining_samples < self.frame_size:
            return 0
        return (remaining_samples - self.frame_size) // self.hop_size + 1

    def reset(self) -> None:
        """Rewind the buffer cursor back to the beginning."""
        self._offset = 0
        self._frames_emitted = 0

    def read_frame(self) -> SignalFrame:
        """Return the next complete acoustic `SignalFrame` from the buffer."""
        if self._offset + self.frame_size > len(self._samples):
            if self.loop:
                self._offset = 0
            else:
                raise EOFError(
                    f"BufferedAcousticSource '{self.source_id}' has reached end of buffer."
                )

        chunk = self._samples[self._offset : self._offset + self.frame_size].copy()

        if self.start_timestamp is not None:
            elapsed_s = (self._frames_emitted * self.hop_size) / float(self.sample_rate)
            ts = self.start_timestamp + timedelta(seconds=elapsed_s)
        else:
            ts = datetime.now(timezone.utc)

        self._offset += self.hop_size
        self._frames_emitted += 1

        return SignalFrame(
            modality="acoustic",
            timestamp=ts,
            source_id=self.source_id,
            sample_rate=float(self.sample_rate),
            samples=chunk,
        )


def process_acoustic(
    frame: SignalFrame,
    pipeline: Optional[AcousticPipeline] = None,
    base_frequency: Optional[float] = None,
    strict_sample_rate: bool = False,
) -> FeatureFrame:
    """Validate and process an acoustic `SignalFrame` into a `FeatureFrame`.

    Reuses `AcousticPipeline.process()` for input sanitization, optional
    digital filtering, spectral analysis, and acoustic feature extraction.

    Parameters
    ----------
    frame : SignalFrame
        Raw signal block with `modality == "acoustic"`.
    pipeline : Optional[AcousticPipeline], optional
        Pre-configured DSP pipeline instance. If None, a default
        `AcousticPipeline(sample_rate=int(frame.sample_rate))` is used.
    base_frequency : Optional[float], optional
        Optional fundamental frequency in Hz forwarded to `pipeline.process()`.
    strict_sample_rate : bool, optional
        If True and `pipeline` is supplied, require `int(frame.sample_rate)`
        to match `pipeline.sample_rate` exactly (default False).

    Returns
    -------
    FeatureFrame
        Standardized acoustic feature frame preserving `timestamp` and `source_id`.

    Raises
    ------
    TypeError
        If `frame` is not a `SignalFrame`, `pipeline` is not an
        `AcousticPipeline`, or `strict_sample_rate` is not a bool.
    ValueError
        If `frame.modality` is not `"acoustic"`, `frame.sample_rate` is not a
        positive integer value, `strict_sample_rate=True` detects a mismatch,
        an enabled filter is invalid for `frame.sample_rate`, or
        `frame.samples` is shorter than the pipeline spectrogram window.
    """
    if not isinstance(frame, SignalFrame):
        raise TypeError(
            f"frame must be a SignalFrame instance, got {type(frame).__name__}."
        )
    if frame.modality != "acoustic":
        raise ValueError(
            f"process_acoustic requires modality='acoustic', got '{frame.modality}'."
        )
    if not isinstance(strict_sample_rate, bool):
        raise TypeError(
            f"strict_sample_rate must be a bool, got {type(strict_sample_rate).__name__}."
        )

    if not float(frame.sample_rate).is_integer():
        raise ValueError(
            f"Acoustic DSP requires an integer sample_rate, got {frame.sample_rate}."
        )
    sr = int(frame.sample_rate)

    if pipeline is None:
        active_pipeline = AcousticPipeline(sample_rate=sr)
    else:
        if not isinstance(pipeline, AcousticPipeline):
            raise TypeError(
                f"pipeline must be an AcousticPipeline instance, got {type(pipeline).__name__}."
            )
        if strict_sample_rate and sr != pipeline.sample_rate:
            raise ValueError(
                f"Frame sample_rate ({sr} Hz) does not match pipeline sample_rate "
                f"({pipeline.sample_rate} Hz)."
            )
        if pipeline.filter_config is not None and pipeline.filter_config.enabled:
            pipeline.filter_config.validate(sr)
        active_pipeline = pipeline

    result = active_pipeline.process(
        audio=frame.samples,
        sample_rate=sr,
        source_id=frame.source_id,
        timestamp=frame.timestamp,
        base_frequency=base_frequency,
    )
    return result.feature_frame
