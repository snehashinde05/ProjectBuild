from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any
import time

@dataclass
class AlertState:
    violation_frames: int = 0
    last_alert_ts: float = 0.0

class AlertEngine:
    def __init__(self, min_violation_frames: int = 10, cooldown_seconds: int = 10):
        self.min_violation_frames = min_violation_frames
        self.cooldown_seconds = cooldown_seconds
        self.state = AlertState()

    def step(self, any_violation: bool) -> Dict[str, Any]:
        now = time.time()
        if any_violation:
            self.state.violation_frames += 1
        else:
            self.state.violation_frames = 0

        should_alert = (
            any_violation
            and self.state.violation_frames >= self.min_violation_frames
            and (now - self.state.last_alert_ts) >= self.cooldown_seconds
        )

        if should_alert:
            self.state.last_alert_ts = now
            return {"alert": True, "reason": "Violation persisted", "violation_frames": self.state.violation_frames}

        return {"alert": False, "violation_frames": self.state.violation_frames}
