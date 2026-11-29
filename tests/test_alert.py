"""Unit and integration tests for AcousticAlertHandler and buzzer debouncing."""

from datetime import datetime, timezone
import unittest

from acoustic.alert import (
    AcousticAlertHandler,
    AlertConfig,
    AlertState,
    UIStatusPayload,
)
from acoustic.ml_adapter import DetectionEvent


class TestAcousticAlert(unittest.TestCase):
    """Test suite for AcousticAlertHandler and buzzer rate limiting."""

    def test_alert_state_transition(self):
        """Verify normal -> alert state transition upon anomaly detection."""
        handler = AcousticAlertHandler(config=AlertConfig(threshold=0.20))
        self.assertEqual(handler.state, AlertState.NORMAL)

        # 1. Normal event
        evt_norm = DetectionEvent(
            timestamp=datetime.now(timezone.utc),
            modality="acoustic",
            source_id="fan_01",
            anomaly_score=0.08,
            is_anomaly=False,
        )
        status1 = handler.process_event(evt_norm)
        self.assertFalse(status1.is_red_alert)
        self.assertEqual(status1.state, "NORMAL")
        self.assertEqual(handler.state, AlertState.NORMAL)

        # 2. Anomaly event
        evt_anom = DetectionEvent(
            timestamp=datetime.now(timezone.utc),
            modality="acoustic",
            source_id="fan_01",
            anomaly_score=0.85,
            is_anomaly=True,
            frequency=150.0,
        )
        status2 = handler.process_event(evt_anom)
        self.assertTrue(status2.is_red_alert)
        self.assertEqual(status2.state, "ALERT")
        self.assertEqual(handler.state, AlertState.ALERT)
        self.assertEqual(status2.frequency_hz, 150.0)

    def test_buzzer_debouncing_and_rate_limiting(self):
        """Verify buzzer activates on first trigger and throttles on repeated triggers during cooldown."""
        sound_count = [0]

        def mock_buzzer():
            sound_count[0] += 1

        cfg = AlertConfig(threshold=0.20, buzzer_cooldown_s=10.0, enable_buzzer=True)
        handler = AcousticAlertHandler(config=cfg, buzzer_callback=mock_buzzer)

        evt_anom = DetectionEvent(
            timestamp=datetime.now(timezone.utc),
            modality="acoustic",
            source_id="fan_01",
            anomaly_score=0.90,
            is_anomaly=True,
        )

        # First trigger -> buzzer sounds
        p1 = handler.process_event(evt_anom)
        self.assertTrue(p1.buzzer_active)
        self.assertEqual(sound_count[0], 1)

        # Immediate second trigger -> throttled by cooldown, buzzer does NOT sound
        p2 = handler.process_event(evt_anom)
        self.assertFalse(p2.buzzer_active)
        self.assertEqual(sound_count[0], 1)

    def test_mute_and_reset_lifecycle(self):
        """Verify muting silences alerts and reset restores NORMAL state."""
        handler = AcousticAlertHandler(config=AlertConfig(threshold=0.20))

        # Trigger alert
        evt_anom = DetectionEvent(
            timestamp=datetime.now(timezone.utc),
            modality="acoustic",
            source_id="fan_01",
            anomaly_score=0.75,
            is_anomaly=True,
        )
        handler.process_event(evt_anom)
        self.assertEqual(handler.state, AlertState.ALERT)

        # Mute
        handler.mute()
        self.assertEqual(handler.state, AlertState.MUTED)
        status_muted = handler.get_ui_status()
        self.assertEqual(status_muted.state, "MUTED")
        self.assertFalse(status_muted.is_red_alert)

        # Reset
        handler.reset()
        self.assertEqual(handler.state, AlertState.NORMAL)
        status_reset = handler.get_ui_status()
        self.assertEqual(status_reset.state, "NORMAL")
        self.assertFalse(status_reset.is_red_alert)

    def test_ui_status_payload_serialization(self):
        """Verify UIStatusPayload serializes cleanly to dict."""
        payload = UIStatusPayload(
            state="ALERT",
            is_red_alert=True,
            current_score=0.88,
            threshold=0.20,
            source_id="sensor_99",
            frequency_hz=440.0,
            timestamp="2026-11-29T18:00:00Z",
            alert_count=3,
            buzzer_active=True,
        )
        d = payload.to_dict()
        self.assertEqual(d["state"], "ALERT")
        self.assertTrue(d["is_red_alert"])
        self.assertEqual(d["current_score"], 0.88)
        self.assertEqual(d["frequency_hz"], 440.0)


if __name__ == "__main__":
    unittest.main()
