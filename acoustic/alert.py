"""Modular anomaly alert integration and buzzer controller for AetherHound.

Supports Week 3 alerting logic requirements:
- Receive anomaly decision and reconstruction error from the ML subsystem.
- Configurable anomaly threshold and alert state transitions (NORMAL, ALERT, MUTED).
- Visual alert state payload for Member 01's terminal UI (red alert trigger).
- Rate-limited audio/buzzer alert support with cooldown/debounce to prevent buzzer flooding.
- Safe headless operation with graceful degradation when audio/buzzer hardware is absent.
- Full reset and clear lifecycle.

Owner: Member 03 – DSP & Acoustic Engineer
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Union

from acoustic.ml_adapter import DetectionEvent


class AlertState(str, Enum):
    """Lifecycle states of the acoustic anomaly alert subsystem."""

    NORMAL = "NORMAL"
    ALERT = "ALERT"
    MUTED = "MUTED"


@dataclass
class AlertConfig:
    """Configuration parameters for the anomaly alert handler.

    Attributes
    ----------
    threshold : float
        Anomaly score threshold triggering an alert (default 0.15).
    buzzer_cooldown_s : float
        Minimum seconds between consecutive buzzer sound activations (default 2.0 s).
        Prevents buzzer flooding and terminal lockup on high-rate anomaly streams.
    enable_buzzer : bool
        Whether audio/buzzer hardware output is enabled (default True).
    auto_reset_s : Optional[float]
        Seconds of continuous normal frames before alert state clears automatically (default 5.0 s).
    """

    threshold: float = 0.15
    buzzer_cooldown_s: float = 2.0
    enable_buzzer: bool = True
    auto_reset_s: Optional[float] = 5.0

    def __post_init__(self) -> None:
        if not isinstance(self.threshold, (int, float)) or not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError(f"threshold must be positive and finite, got {self.threshold}.")
        if not isinstance(self.buzzer_cooldown_s, (int, float)) or self.buzzer_cooldown_s < 0:
            raise ValueError("buzzer_cooldown_s must be non-negative.")
        if not isinstance(self.enable_buzzer, bool):
            raise TypeError("enable_buzzer must be a bool.")
        if self.auto_reset_s is not None:
            if not isinstance(self.auto_reset_s, (int, float)) or self.auto_reset_s <= 0:
                raise ValueError("auto_reset_s must be positive.")


@dataclass
class UIStatusPayload:
    """Clean visual alert contract consumable by Member 01's Curses/Rich UI."""

    state: str
    is_red_alert: bool
    current_score: float
    threshold: float
    source_id: str
    frequency_hz: Optional[float]
    timestamp: str
    alert_count: int
    buzzer_active: bool

    def to_dict(self) -> Dict[str, Any]:
        """Convert payload to a serializable dictionary."""
        return {
            "state": self.state,
            "is_red_alert": self.is_red_alert,
            "current_score": float(self.current_score),
            "threshold": float(self.threshold),
            "source_id": self.source_id,
            "frequency_hz": self.frequency_hz,
            "timestamp": self.timestamp,
            "alert_count": self.alert_count,
            "buzzer_active": self.buzzer_active,
        }


class AcousticAlertHandler:
    """Modular alert handler and rate-limited buzzer trigger for acoustic anomalies.

    Parameters
    ----------
    config : Optional[AlertConfig]
        Alert configuration. Defaults to AlertConfig().
    buzzer_callback : Optional[Callable[[], None]]
        Custom buzzer activation callback (e.g., GPIO pin or tone player).
        If None, falls back to terminal bell ASCII `\\a` or silent headless operation.
    """

    def __init__(
        self,
        config: Optional[AlertConfig] = None,
        buzzer_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config or AlertConfig()
        self.buzzer_callback = buzzer_callback

        self.state = AlertState.NORMAL
        self.total_alerts: int = 0
        self.last_alert_time: Optional[float] = None
        self.last_normal_time: Optional[float] = None
        self.last_buzzer_trigger: Optional[float] = None
        self.last_event: Optional[DetectionEvent] = None
        self._buzzer_triggered_on_last_step: bool = False

    def trigger_buzzer(self) -> bool:
        """Trigger local buzzer if enabled and cooldown has elapsed.

        Returns
        -------
        bool
            True if buzzer sounded, False if throttled by cooldown or disabled.
        """
        if not self.config.enable_buzzer or self.state == AlertState.MUTED:
            return False

        now = time.monotonic()
        if self.last_buzzer_trigger is not None:
            elapsed = now - self.last_buzzer_trigger
            if elapsed < self.config.buzzer_cooldown_s:
                # Cooldown active: debounce repeated trigger to prevent audio flooding
                return False

        # Execute buzzer activation
        self.last_buzzer_trigger = now
        try:
            if self.buzzer_callback is not None:
                self.buzzer_callback()
            else:
                # Safe headless Linux fallback: emit console bell character
                if sys.stdout.isatty():
                    sys.stdout.write("\a")
                    sys.stdout.flush()
        except Exception:
            # Graceful degradation if audio/terminal output fails on headless system
            pass

        return True

    def process_event(self, event: DetectionEvent) -> UIStatusPayload:
        """Process a DetectionEvent, update alert state, and evaluate buzzer trigger.

        Parameters
        ----------
        event : DetectionEvent
            Incoming anomaly detection event from ML adapter.

        Returns
        -------
        UIStatusPayload
            Clean state descriptor ready for Member 01's UI rendering.
        """
        if not isinstance(event, DetectionEvent):
            raise TypeError(f"event must be a DetectionEvent, got {type(event).__name__}.")

        self.last_event = event
        now_mono = time.monotonic()
        self._buzzer_triggered_on_last_step = False

        # Evaluation against threshold or model decision flag
        is_anomalous = event.is_anomaly or (event.anomaly_score >= self.config.threshold)

        if is_anomalous:
            self.total_alerts += 1
            self.last_alert_time = now_mono

            if self.state != AlertState.MUTED:
                self.state = AlertState.ALERT

            # Attempt rate-limited buzzer activation
            self._buzzer_triggered_on_last_step = self.trigger_buzzer()

        else:
            self.last_normal_time = now_mono
            # Check auto-reset condition
            if self.state == AlertState.ALERT and self.config.auto_reset_s is not None:
                if self.last_alert_time is not None:
                    silence_duration = now_mono - self.last_alert_time
                    if silence_duration >= self.config.auto_reset_s:
                        self.state = AlertState.NORMAL

        return self.get_ui_status()

    def get_ui_status(self) -> UIStatusPayload:
        """Generate current UI status payload."""
        is_red = (self.state == AlertState.ALERT)
        score = self.last_event.anomaly_score if self.last_event is not None else 0.0
        sid = self.last_event.source_id if self.last_event is not None else "unknown"
        freq = self.last_event.frequency if self.last_event is not None else None
        ts = (
            self.last_event.timestamp.isoformat()
            if self.last_event is not None
            else datetime.now(timezone.utc).isoformat()
        )

        return UIStatusPayload(
            state=self.state.value,
            is_red_alert=is_red,
            current_score=float(score),
            threshold=float(self.config.threshold),
            source_id=sid,
            frequency_hz=freq,
            timestamp=ts,
            alert_count=self.total_alerts,
            buzzer_active=self._buzzer_triggered_on_last_step,
        )

    def mute(self) -> None:
        """Mute alert and silence buzzer until unmuted."""
        self.state = AlertState.MUTED

    def reset(self) -> None:
        """Manually clear alert state back to NORMAL and reset cooldown timer."""
        self.state = AlertState.NORMAL
        self.last_buzzer_trigger = None
        self._buzzer_triggered_on_last_step = False
