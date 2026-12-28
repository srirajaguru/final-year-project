"""Lightweight, CPU-friendly surveillance behavior rules."""
from __future__ import annotations

import math

DEFAULT_RESTRICTED_ZONE = (
    (0.60, 0.30),
    (0.95, 0.30),
    (0.95, 0.90),
    (0.60, 0.90),
)


def validate_zone_coordinates(value):
    """Validate a polygon with normalized coordinates in the 0..1 image space."""
    if value is None:
        return [list(point) for point in DEFAULT_RESTRICTED_ZONE]
    if not isinstance(value, (list, tuple)) or not 3 <= len(value) <= 20:
        raise ValueError("A restricted zone must contain between 3 and 20 points.")

    normalized = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Each restricted-zone point must be an [x, y] pair.")
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError) as exc:
            raise ValueError("Restricted-zone coordinates must be numbers.") from exc
        if not math.isfinite(x) or not math.isfinite(y) or not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Restricted-zone coordinates must be finite values between 0 and 1.")
        normalized.append([x, y])
    return normalized


class LoiteringDetector:
    """Emit one candidate if a track remains nearly stationary for a configured dwell time."""

    def __init__(self, dwell_seconds=20.0, stationary_speed_threshold=0.015):
        self.dwell_seconds = max(1.0, float(dwell_seconds))
        self.stationary_speed_threshold = max(0.0, float(stationary_speed_threshold))
        self._state = {}
        self.events = []

    def update(self, track_id, timestamp, normalized_speed):
        track_id = int(track_id)
        timestamp = float(timestamp)
        speed = float(normalized_speed)
        if speed > self.stationary_speed_threshold:
            self._state.pop(track_id, None)
            return None

        state = self._state.get(track_id)
        if state is None:
            self._state[track_id] = {"stationary_since": timestamp, "reported": False}
            return None

        duration = max(0.0, timestamp - state["stationary_since"])
        if duration < self.dwell_seconds or state["reported"]:
            return None

        state["reported"] = True
        event = {
            "track_id": track_id,
            "timestamp": round(timestamp, 3),
            "dwell_seconds": round(duration, 3),
            "event": "LOITERING",
        }
        self.events.append(event)
        return event


class CrowdDensityDetector:
    """Emit one candidate per crowd episode after sustained tracked-person density."""

    def __init__(self, min_people=6, confirmation_seconds=5.0):
        self.min_people = max(2, int(min_people))
        self.confirmation_seconds = max(1.0, float(confirmation_seconds))
        self._active_since = None
        self._reported = False
        self.events = []
        self.peak_people = 0

    def update(self, track_ids, timestamp, frame_number=None):
        people_count = len({int(track_id) for track_id in track_ids})
        timestamp = float(timestamp)

        if people_count < self.min_people:
            self._active_since = None
            self._reported = False
            self.peak_people = 0
            return None

        self.peak_people = max(self.peak_people, people_count)
        if self._active_since is None:
            self._active_since = timestamp
            return None

        duration = max(0.0, timestamp - self._active_since)
        if duration < self.confirmation_seconds or self._reported:
            return None

        self._reported = True
        event = {
            "track_id": None,
            "timestamp": round(timestamp, 3),
            "frame": None if frame_number is None else int(frame_number),
            "people_count": people_count,
            "peak_people": self.peak_people,
            "duration_seconds": round(duration, 3),
            "event": "CROWD_ANOMALY",
        }
        self.events.append(event)
        return event
